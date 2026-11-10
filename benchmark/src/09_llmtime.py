# ============================================================================
# 9. Route C: LLMTime (Gruver et al. 2023). The context is written as integers separated by commas and a
#    base LLM continues the string; 10 samples at temperature 0.7 give the median and the deciles.
# ============================================================================
LLM_SAMPLES = 10
LLM_TEMPERATURE = 0.7
LLM_BATCH_ORIGINS = 4                     # origins decoded together (x 10 samples)
LLM_SCALE = {"T1": 1000.0, "T3": 10.0}    # solar in thousandths of P_ref, wind in tenths of m/s
LLM_MAX_DIGITS = {"T1": 4, "T3": 3}       # longest number allowed before a comma is forced
LLM_CLIP = {"T1": 1.5, "T3": 40.0}        # parsed values are kept within [0, clip] (task units)
SYMBOLS = "0123456789,"


def load_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    tok = AutoTokenizer.from_pretrained(MODELS["llm"])
    newer = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56)
    kw = {("dtype" if newer else "torch_dtype"): torch.float16 if torch.cuda.is_available() else torch.float32}
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
        kw["max_memory"] = {i: "13GiB" for i in range(torch.cuda.device_count())}
    model = AutoModelForCausalLM.from_pretrained(MODELS["llm"], **kw).eval()
    ids = [tok.convert_tokens_to_ids(s) for s in SYMBOLS]
    if any(i is None or i == tok.unk_token_id for i in ids):
        raise RuntimeError(f"the tokenizer has no single-character tokens for digits and comma: {ids}")
    probe = tok("12,3,", add_special_tokens=False)["input_ids"]
    if probe != [ids[1], ids[2], ids[10], ids[3], ids[10]]:
        log(f"warning: the tokenizer does not split '12,3,' into single digits: {probe}")
    return tok, model, ids


def llm_encode(values, scale, sym_ids):
    """Context values -> token ids of '0,0,31,118,240,' (each digit and comma is one token in Qwen2.5)."""
    s = ",".join(str(int(v)) for v in np.round(np.maximum(values, 0) * scale)) + ","
    return [sym_ids[SYMBOLS.index(ch)] for ch in s]


@torch.no_grad()
def llm_sample(model, sym_ids, prompts, H, max_digits, n_samples, temperature, seed):
    """Prefill each prompt once, copy its cache for the samples, then sample digits and commas until every
    sample holds H numbers. Returns (n_prompts, n_samples, H) integers (NaN where a value is missing)."""
    dev_in = model.get_input_embeddings().weight.device
    B, T = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((B, T), sym_ids[10], dtype=torch.long)
    am = torch.zeros((B, T), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, T - len(p):] = torch.tensor(p)
        am[i, T - len(p):] = 1
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    ids, am, pos = ids.to(dev_in), am.to(dev_in), pos.to(dev_in)
    try:
        out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True, logits_to_keep=1)
    except TypeError:
        out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True, num_logits_to_keep=1)
    cache = out.past_key_values
    cache.batch_repeat_interleave(n_samples)
    logits = out.logits[:, -1].float().repeat_interleave(n_samples, 0)
    dev = logits.device
    N = B * n_samples
    am = am.repeat_interleave(n_samples, 0)
    last = pos[:, -1:].repeat_interleave(n_samples, 0)
    allowed = torch.tensor(sym_ids, device=dev)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    ndig = torch.zeros(N, dtype=torch.long, device=dev)
    commas = torch.zeros(N, dtype=torch.long, device=dev)
    chars = []
    for _ in range(H * (max_digits + 1) + 2):
        lg = logits[:, allowed] / temperature
        lg[ndig >= max_digits, :10] = -float("inf")        # a number has at most max_digits digits
        lg[ndig == 0, 10] = -float("inf")                  # and at least one
        k = torch.multinomial(torch.softmax(lg, -1), 1, generator=gen).squeeze(1)
        k = torch.where(commas >= H, torch.full_like(k, 10), k)
        chars.append(k)
        is_comma = k == 10
        commas += is_comma.long()
        ndig = torch.where(is_comma, torch.zeros_like(ndig), ndig + 1)
        if bool((commas >= H).all()):
            break
        am = torch.cat([am, torch.ones((N, 1), dtype=am.dtype, device=am.device)], 1)
        last = last + 1
        o = model(input_ids=allowed[k].unsqueeze(1).to(dev_in), attention_mask=am, position_ids=last,
                  past_key_values=cache, use_cache=True)
        logits = o.logits[:, -1].float()
    C = torch.stack(chars, 1).cpu().numpy()
    res = np.full((N, H), np.nan, np.float32)
    for r in range(N):
        parts = "".join(SYMBOLS[c] for c in C[r]).split(",")[:H]
        for j, v in enumerate(parts):
            if v:
                res[r, j] = int(v)
    del cache
    return res.reshape(B, n_samples, H)


def llm_forecast(model, sym_ids, td, pos, name):
    scale, md, clip = LLM_SCALE[name], LLM_MAX_DIGITS[name], LLM_CLIP[name]
    ctx = td.ctx(pos)
    n = len(pos)
    samples = np.full((n, LLM_SAMPLES, td.H), np.nan, np.float32)
    bsz = LLM_BATCH_ORIGINS
    i = 0
    while i < n:
        j = min(n, i + bsz)
        prompts = [llm_encode(ctx[k], scale, sym_ids) for k in range(i, j)]
        try:
            s = llm_sample(model, sym_ids, prompts, td.H, md, LLM_SAMPLES, LLM_TEMPERATURE, SUBSET_SEED + i)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bsz == 1:
                raise
            bsz = max(1, bsz // 2)
            log(f"  out of GPU memory, LLMTime batch -> {bsz} origins")
            continue
        samples[i:j] = s / scale
        i = j
        if (i // bsz) % 10 == 0 or i == n:
            log(f"  LLMTime {name}: {i}/{n} origins")
    # a sample that stopped short repeats its last value; values outside [0, clip] are clipped
    for a in range(n):
        for b in range(LLM_SAMPLES):
            v = pd.Series(samples[a, b]).ffill().fillna(ctx[a, -1]).values
            samples[a, b] = np.clip(v, 0, clip)
    q = np.quantile(samples, QUANTILES, axis=1).transpose(1, 2, 0).astype(np.float32)
    return np.median(samples, axis=1).astype(np.float32), q


def run_llmtime(tasks):
    todo = [n for n in ["T1", "T3"] if n in TASKS and not have_pred(n, "llmtime", "subset")]
    if not todo:
        return
    if time_left_h() < 1.0:
        log("time budget: LLMTime needs about 1 h per task; not started")
        return
    gpu_reset()
    t0 = time.time()
    tok, model, sym_ids = load_llm()
    log(f"LLM {MODELS['llm']} loaded in {(time.time() - t0) / 60:.1f} min")
    npar = int(sum(p.numel() for p in model.parameters()))
    for name in todo:
        if time_left_h() < 0.5:
            log("time budget: LLMTime stopped")
            break
        td = tasks[name]
        pos = td.origins["subset"]

        def one():
            gpu_reset()
            t1 = time.time()
            point, q = llm_forecast(model, sym_ids, td, pos, name)
            sync()
            dt = (time.time() - t1) * 1000 / len(pos)
            save_pred(name, "llmtime", "subset", pos, point, q)
            save_timing(name, "llmtime", params=npar, train_min=0.0, peak_gpu_gb=gpu_peak_gb(),
                        **({"infer_gpu_s_per_1000": dt} if AMP else {"infer_cpu_s_per_1000": dt}),
                        n_forecasts=len(pos), samples=LLM_SAMPLES)
            log(f"LLMTime {name}: {len(pos)} forecasts, {dt:.0f} s per 1000")

        guard(f"LLMTime {name}", one)
    del model
    gpu_reset()

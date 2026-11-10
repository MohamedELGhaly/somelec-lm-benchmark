# ============================================================================
# 8. Route A: Chronos-T5, Chronos-Bolt and Chronos-2, zero-shot and fine-tuned
# ============================================================================
from chronos import BaseChronosPipeline

CHRONOS = ["chronos_t5", "chronos_bolt", "chronos2"]
T5_SAMPLES = 20
# Chronos-T5 keeps 20 sample paths per series in memory (cross-attention caches): 16 series take about 4.5 GB
PRED_BATCH = {"chronos_t5": int(os.environ.get("SOMELEC_T5_BATCH", "16")), "chronos_bolt": 256, "chronos2": 256}
# Fine-tuning with the settings recommended by AutoGluon-TimeSeries: 1,000 steps, batch 32, AdamW with linear
# decay and no warm-up, gradient clipping at 1; all weights for Chronos-T5 and Chronos-Bolt, LoRA for Chronos-2.
FT_STEPS, FT_BATCH = 1000, int(os.environ.get("SOMELEC_FT_BATCH", "32"))
FT_LR = {"chronos_t5": 1e-4, "chronos_bolt": 1e-5, "chronos2": 1e-5}
if QUICK:
    FT_STEPS = 10
ZS_SPLITS = {"T1": ["test", "zs_curtail"], "T2": ["test"], "T3": ["test"]}


def load_chronos(key, device=None):
    return BaseChronosPipeline.from_pretrained(MODELS[key], device_map=str(device or DEVICE), dtype=torch.float32)


def chronos2_covs(td, pos):
    """Known covariates over the context (past) and over the horizon (future), as used by LightGBM."""
    cp = np.asarray(pos)[:, None] - np.arange(td.L - 1, -1, -1)[None, :]
    return td.covariates(cp, pos), td.covariates(td.tpos(pos), pos)


def chronos_predict(pipe, key, ctx, H, covs=None, bs=None):
    """Median (n, H) and deciles (n, H, 9) for contexts ctx (n, L)."""
    n = len(ctx)
    Q = np.zeros((n, H, len(QUANTILES)), np.float32)
    bs = bs or (PRED_BATCH[key] if covs is None else 128)
    i = 0
    while i < n:
        j = min(n, i + bs)
        try:
            with torch.no_grad():
                if key == "chronos2":
                    if covs is None:
                        inp, size = torch.from_numpy(ctx[i:j]).unsqueeze(1), bs
                    else:
                        past, fut = covs
                        inp = [{"target": ctx[k], "past_covariates": {c: past[c][k] for c in past},
                                "future_covariates": {c: fut[c][k] for c in fut}} for k in range(i, j)]
                        size = bs * (1 + len(past))
                    q, _ = pipe.predict_quantiles(inp, prediction_length=H, quantile_levels=QUANTILES,
                                                  batch_size=size, cross_learning=False)
                    q = torch.stack([t[0] for t in q]).float().numpy()
                elif key == "chronos_t5":
                    q, _ = pipe.predict_quantiles(torch.from_numpy(ctx[i:j]), prediction_length=H,
                                                  quantile_levels=QUANTILES, num_samples=T5_SAMPLES)
                    q = q.float().numpy()
                else:
                    q, _ = pipe.predict_quantiles(torch.from_numpy(ctx[i:j]), prediction_length=H,
                                                  quantile_levels=QUANTILES)
                    q = q.float().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(f"  out of GPU memory, batch size -> {bs}")
            continue
        Q[i:j] = q
        i = j
    return Q[..., QUANTILES.index(0.5)].copy(), Q


def run_chronos_zs(tasks):
    for key in CHRONOS:
        variants = [(f"{key}_zs", False)] + ([("chronos2_cov_zs", True)] if key == "chronos2" else [])
        todo = [(name, m, cov, split) for name in TASKS for m, cov in variants for split in ZS_SPLITS[name]
                if not have_pred(name, m, split)]
        if not todo:
            continue
        if time_left_h() < 0.3:
            log("time budget: zero-shot Chronos stopped")
            return
        gpu_reset()
        pipe = guard(f"load {key}", load_chronos, key)
        if pipe is None:
            continue
        npar = n_params(pipe.model)
        for name, m, cov, split in todo:
            if time_left_h() < 0.2:
                log("time budget: zero-shot Chronos stopped")
                return
            td = tasks[name]

            def one():
                pos = td.origins[split]
                ctx = td.ctx(pos)
                covs = chronos2_covs(td, pos) if cov else None
                torch.manual_seed(0)
                gpu_reset()
                t0 = time.time()
                point, q = chronos_predict(pipe, key, ctx, td.H, covs)
                sync()
                dt = (time.time() - t0) * 1000 / len(pos)
                save_pred(name, m, split, pos, point, q)
                if split == "test":
                    save_timing(name, m, params=npar, train_min=0.0, peak_gpu_gb=gpu_peak_gb(),
                                **({"infer_gpu_s_per_1000": dt} if AMP else {"infer_cpu_s_per_1000": dt}))
                log(f"{name} {m} {split}: {len(pos)} forecasts, {dt:.2f} s per 1000")

            guard(f"{name} {m} {split}", one)
        del pipe
        gpu_reset()


def finetune_own(pipe, key, td, seed):
    """Fine-tuning loop for Chronos-T5 and Chronos-Bolt on random windows of the training period."""
    rng = np.random.default_rng(seed)
    pool = td.origins["train_all"]
    if key == "chronos_t5":
        pipe.model.config.prediction_length = td.H      # as AutoGluon does for the original Chronos models
        net = pipe.model.model
    else:
        net = pipe.model
    net.train()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=FT_LR[key], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / FT_STEPS))
    for step in range(FT_STEPS):
        pos = rng.choice(pool, size=FT_BATCH)
        ctx, fut = torch.from_numpy(td.ctx(pos)), torch.from_numpy(td.tgt(pos))   # unobserved targets are NaN
        if key == "chronos_t5":
            ids, am, scale = pipe.tokenizer.context_input_transform(ctx)
            lab, lm = pipe.tokenizer.label_input_transform(fut, scale)
            lab[lm == 0] = -100
            loss = net(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE), labels=lab.to(DEVICE)).loss
        else:
            loss = net(context=ctx.to(DEVICE), target=fut.to(DEVICE)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == FT_STEPS - 1:
            log(f"  {key} FT {td.name} seed {seed} step {step}: loss {loss.item():.4f}")
    net.eval()
    return pipe, n_params(net, True)


def _disable_torchao_check():
    """peft raises ImportError when an old torchao is installed (Kaggle ships 0.10). LoRA here does not use it,
    so the check is switched off in every peft module that imported it."""
    import importlib
    for name in ("peft.import_utils", "peft.tuners.lora.torchao", "peft.utils.quantization_utils"):
        try:
            mod = importlib.import_module(name)
            if hasattr(mod, "is_torchao_available"):
                mod.is_torchao_available = lambda: False
        except Exception as e:
            print("torchao check not patched in", name, e)


def finetune_chronos2(pipe, td, seed):
    """Chronos2Pipeline.fit with LoRA on the same kind of windows (context L, horizon H)."""
    _disable_torchao_check()
    rng = np.random.default_rng(seed)
    pool = td.origins["train_all"]
    n = min(len(pool), FT_STEPS * FT_BATCH)
    pos = np.sort(rng.choice(pool, size=n, replace=False))
    c, f = td.ctx(pos), td.tgt(pos)
    series = [np.concatenate([c[i], f[i]]).astype(np.float32) for i in range(n)]
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir = TMP / f"chronos2_ft_{td.name}_s{seed}"
    ft = pipe.fit(series, prediction_length=td.H, finetune_mode="lora", learning_rate=FT_LR["chronos2"],
                  num_steps=FT_STEPS, batch_size=FT_BATCH, context_length=td.L, min_past=td.L,
                  output_dir=str(out_dir), remove_printer_callback=True, seed=seed, disable_tqdm=True)
    n_tr = None
    if hasattr(ft.model, "get_nb_trainable_parameters"):
        n_tr = int(ft.model.get_nb_trainable_parameters()[0])
        ft = type(ft)(model=ft.model.merge_and_unload())     # LoRA weights merged: same speed as zero-shot
    ft.model.eval()
    shutil.rmtree(out_dir, ignore_errors=True)
    return ft, n_tr


def run_chronos_ft(tasks):
    for key in CHRONOS:
        for name in TASKS:
            td = tasks[name]
            for seed in FT_SEEDS:
                m = f"{key}_ft_s{seed}"
                if have_pred(name, m, "test"):
                    continue
                if time_left_h() < 0.5:
                    log("time budget: Chronos fine-tuning stopped")
                    return

                def one():
                    gpu_reset()
                    set_seed(seed)
                    pipe = load_chronos(key)
                    t0 = time.time()
                    if key == "chronos2":
                        pipe, n_tr = finetune_chronos2(pipe, td, seed)
                    else:
                        pipe, n_tr = finetune_own(pipe, key, td, seed)
                    sync()
                    ft_min = (time.time() - t0) / 60
                    pos = td.origins["test"]
                    ctx = td.ctx(pos)
                    torch.manual_seed(0)
                    t1 = time.time()
                    point, q = chronos_predict(pipe, key, ctx, td.H)
                    sync()
                    dt = (time.time() - t1) * 1000 / len(pos)
                    save_pred(name, m, "test", pos, point, q)
                    save_timing(name, m, params=n_params(pipe.model), trainable=n_tr, train_min=ft_min,
                                peak_gpu_gb=gpu_peak_gb(),
                                **({"infer_gpu_s_per_1000": dt} if AMP else {"infer_cpu_s_per_1000": dt}))
                    log(f"{name} {m}: fine-tuned in {ft_min:.1f} min, {dt:.2f} s per 1000 forecasts")
                    del pipe
                    gpu_reset()

                guard(f"{name} {m}", one)


def run_cpu_timing(tasks):
    """CPU time of 1,000 T1 forecasts for the zero-shot Chronos models (the same for the fine-tuned ones)."""
    td = tasks["T1"]
    pos = td.origins["test"][:1000]
    ctx = td.ctx(pos)
    torch.set_num_threads(os.cpu_count())
    for key in CHRONOS:
        m = f"{key}_zs"
        f = OUT / "timing" / f"T1__{m}.json"
        if f.exists() and json.loads(f.read_text()).get("infer_cpu_s_per_1000") is not None and not FORCE:
            continue
        if time_left_h() < 0.3:
            log("time budget: CPU timing stopped")
            return

        def one():
            pipe = load_chronos(key, "cpu")
            n_try = min(100, len(ctx))
            t0 = time.time()
            bs = min(PRED_BATCH[key], 32)
            chronos_predict(pipe, key, ctx[:n_try], td.H, bs=bs)
            dt, n_done = time.time() - t0, n_try
            if dt * len(ctx) / n_try < 15 * 60:        # measure on all 1,000 unless that takes over 15 min
                t0 = time.time()
                chronos_predict(pipe, key, ctx, td.H, bs=bs)
                dt, n_done = time.time() - t0, len(ctx)
            save_timing("T1", m, infer_cpu_s_per_1000=dt * 1000 / n_done, cpu_n_measured=n_done,
                        cpu_threads=torch.get_num_threads())
            log(f"CPU timing {m}: {dt * 1000 / n_done:.1f} s per 1000 forecasts (measured on {n_done})")

        guard(f"CPU timing {m}", one)

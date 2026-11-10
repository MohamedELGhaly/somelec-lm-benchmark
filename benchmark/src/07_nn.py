# ============================================================================
# 7. Neural models trained on SOMELEC data: LSTM, and route B (frozen GPT-2 backbone, One Fits All)
#    with its two ablations (random frozen blocks; no GPT-2 blocks)
# ============================================================================
import torch
import torch.nn as nn

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
torch.backends.cudnn.benchmark = True

NN_CFG = {
    "lstm": dict(lr=1e-3, batch=256, max_epochs=40, patience=5),
    "ofa": dict(lr=1e-4, batch=64, max_epochs=10, patience=3),
}
# T2 has one training sample per day (451 days): small batches and more epochs, so that the models get
# thousands of gradient steps instead of a few dozen
NN_CFG_T2 = {
    "lstm": dict(lr=1e-3, batch=16, max_epochs=200, patience=20),
    "ofa": dict(lr=1e-4, batch=16, max_epochs=60, patience=10),
}
if QUICK:
    NN_CFG = {"lstm": dict(lr=1e-3, batch=256, max_epochs=2, patience=1),
              "ofa": dict(lr=1e-4, batch=64, max_epochs=1, patience=1)}
    NN_CFG_T2 = {"lstm": dict(lr=1e-3, batch=16, max_epochs=2, patience=1),
                 "ofa": dict(lr=1e-4, batch=16, max_epochs=1, patience=1)}
LSTM_STEPS = {"T1": 144, "T2": 336, "T3": 144}


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def gpu_reset():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def gpu_peak_gb():
    if not torch.cuda.is_available():
        return None
    return sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def n_params(model, trainable=False):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable))


class Windows:
    """Contexts (last n_in steps of the interpolated context), targets and scored masks of one origin set.
    LSTM windows (with_cov) also carry the covariates of each context step and the capacity scale s of each
    forecast: PV power and P_cs enter divided by s, and the model multiplies its forecast back by s."""

    def __init__(self, td, split, n_in, with_cov):
        self.pos = td.origins[split]
        x = td.ctx(self.pos)[:, -n_in:].copy()
        y, m = td.tgt(self.pos), td.scored(self.pos)
        self.y = torch.from_numpy(np.nan_to_num(y).astype(np.float32))
        self.m = torch.from_numpy(m)
        self.c = self.s = None
        if with_cov:
            s = td.scale(self.pos).astype(np.float32)
            x = x / s[:, None]
            cp = self.pos[:, None] - np.arange(n_in - 1, -1, -1)[None, :]
            cov = td.covariates(cp, self.pos)
            if "pcs" in cov:
                cov["pcs"] = cov["pcs"] / s[:, None]
            self.c = torch.from_numpy(np.stack(list(cov.values()), -1).astype(np.float32))
            self.s = torch.from_numpy(s)
        self.x = torch.from_numpy(x.astype(np.float32))

    def __len__(self):
        return len(self.pos)

    def batch(self, idx):
        b = [self.x[idx].to(DEVICE, non_blocking=True)]
        if self.c is not None:
            b += [self.c[idx].to(DEVICE, non_blocking=True), self.s[idx].to(DEVICE, non_blocking=True)]
        return b


class LSTMNet(nn.Module):
    """Two LSTM layers and a linear head that forecasts the change from the last observed value for each of the
    H steps (the head starts at zero, so training starts from persistence). Inputs are standardised with the
    training mean and standard deviation; the forecast is multiplied back by the capacity scale s."""

    def __init__(self, n_cov, H, mu, sd, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1 + n_cov, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, H)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.mu, self.sd = float(mu), float(sd)

    def forward(self, x, c, s):
        z = torch.cat([((x - self.mu) / self.sd).unsqueeze(-1), c], -1)
        h, _ = self.lstm(z)
        return (x[:, -1:] + self.head(h[:, -1]) * self.sd) * s[:, None]


def load_gpt2_blocks(pretrained, n_layer=6):
    from transformers import GPT2Config, GPT2Model
    if pretrained:
        try:
            g = GPT2Model.from_pretrained(MODELS["gpt2"], n_layer=n_layer)
        except Exception as e:
            if os.environ.get("ALLOW_RANDOM_GPT2") != "1":
                raise
            log(f"GPT-2 weights not available ({e!r}); random weights, for a code test only")
            g = GPT2Model(GPT2Config(n_layer=n_layer))
    else:
        g = GPT2Model(GPT2Config(n_layer=n_layer))
    g.wte = nn.Embedding(1, g.config.n_embd)     # token embeddings are not used: the inputs are patch embeddings
    for n, p in g.named_parameters():            # attention and feed-forward weights frozen
        p.requires_grad = ("ln" in n) or ("wpe" in n)
    return g


class OFA(nn.Module):
    """One Fits All (Zhou et al. 2023): RevIN, patches of 16 with stride 8, linear patch embedding,
    the first six GPT-2 blocks (frozen except layer norms and positional embeddings), linear head."""

    def __init__(self, L, H, variant):
        super().__init__()
        self.patch, self.stride = 16, 8
        self.n_patch = (L - self.patch) // self.stride + 2
        self.pad = nn.ReplicationPad1d((0, self.stride))
        self.inp = nn.Linear(self.patch, 768)
        self.variant = variant
        self.gpt = None if variant == "noblocks" else load_gpt2_blocks(pretrained=(variant == "gpt2"))
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(768 * self.n_patch, H)
        self.rev_w = nn.Parameter(torch.ones(1))
        self.rev_b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        z = (x - mu) / sd * self.rev_w + self.rev_b
        p = self.pad(z.unsqueeze(1)).unfold(-1, self.patch, self.stride).squeeze(1)   # (B, n_patch, 16)
        e = self.inp(p)
        if self.gpt is not None:
            e = self.gpt(inputs_embeds=e).last_hidden_state
        out = self.head(self.drop(e.reshape(len(e), -1)))
        return ((out - self.rev_b) / (self.rev_w + 1e-10)) * sd + mu


def _masked_mse(pred, y, m):
    m = m.float()
    return (((pred - y) ** 2) * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def nn_predict(model, W, bs=512, idx=None):
    model.eval()
    idx = torch.arange(len(W)) if idx is None else idx
    out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP and next(model.parameters()).is_cuda):
            out.append(model(*W.batch(b)).float().cpu())
    return torch.cat(out).numpy()


def nn_train(model, tr, va, cfg, loss_scale, tag):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    best, best_state, bad, ep = np.inf, None, 0, 0
    vy, vm = va.y, va.m
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(tr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                pred = model(*tr.batch(idx))
            loss = _masked_mse(pred.float(), tr.y[idx].to(DEVICE), tr.m[idx].to(DEVICE)) / loss_scale
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot, nb = tot + loss.item(), nb + 1
        vp = torch.from_numpy(nn_predict(model, va))
        vl = float(_masked_mse(vp, vy, vm)) / loss_scale
        log(f"  {tag} epoch {ep}: train {tot / max(nb, 1):.5f}  val {vl:.5f}")
        if vl < best - 1e-7:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return best, ep


@torch.no_grad()
def cpu_time_per_1000(model, W, n=1000, bs=250):
    """Seconds to produce 1,000 forecasts on the CPU (all threads), measured on n test origins."""
    dev = next(model.parameters()).device
    model.to("cpu").eval()
    torch.set_num_threads(os.cpu_count())
    idx = torch.arange(min(n, len(W)))
    t0 = time.time()
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        xs = [W.x[b]] + ([W.c[b], W.s[b]] if W.c is not None else [])
        model(*xs)
    s = (time.time() - t0) * 1000 / len(idx)
    model.to(dev)
    return s


def run_nn(tasks, family):
    """family 'lstm' -> model 'lstm'; family 'gpt2' -> models 'gpt2', 'gpt2rand', 'noblocks'."""
    variants = ["lstm"] if family == "lstm" else ["gpt2", "gpt2rand", "noblocks"]
    for name in TASKS:
        td = tasks[name]
        cfg = (NN_CFG_T2 if name == "T2" else NN_CFG)["lstm" if family == "lstm" else "ofa"]
        n_in = LSTM_STEPS[name] if family == "lstm" else td.L
        data = None
        for variant in variants:
            for seed in SEEDS:
                mname = f"{variant}_s{seed}"
                if have_pred(name, mname, "test"):
                    continue
                if time_left_h() < 0.3:
                    log(f"time budget: {family} stopped")
                    return
                if data is None:
                    data = {s: Windows(td, s, n_in, family == "lstm") for s in ["train_all", "val_all", "test"]}
                tr, va, te = data["train_all"], data["val_all"], data["test"]

                def one():
                    set_seed(seed)
                    gpu_reset()
                    if family == "lstm":
                        mu, sd = float(tr.x.mean()), float(tr.x.std())     # training windows (capacity-scaled for PV)
                        model = LSTMNet(tr.c.shape[-1], td.H, mu, sd).to(DEVICE)
                        loss_scale = float(tr.y[tr.m].var())                 # variance of the training targets
                    else:
                        model = OFA(td.L, td.H, variant).to(DEVICE)
                        loss_scale = 1.0 if td.solar else float(np.nanvar(td.y))
                    t0 = time.time()
                    best, ep = nn_train(model, tr, va, cfg, loss_scale, f"{name} {mname}")
                    sync()
                    train_min = (time.time() - t0) / 60
                    t1 = time.time()
                    pred = nn_predict(model, te)
                    sync()
                    gpu_s = (time.time() - t1) * 1000 / len(te)
                    save_pred(name, mname, "test", te.pos, pred)
                    rec = dict(params=n_params(model), trainable=n_params(model, True), train_min=train_min,
                               epochs=ep, val_loss=best, infer_gpu_s_per_1000=gpu_s if AMP else None,
                               infer_cpu_s_per_1000=None if AMP else gpu_s, peak_gpu_gb=gpu_peak_gb())
                    if RUN.get("cpu_timing") and AMP and name == "T1" and seed == SEEDS[0]:
                        rec["infer_cpu_s_per_1000"] = cpu_time_per_1000(model, te)
                    save_timing(name, mname, **rec)
                    log(f"{name} {mname}: {train_min:.1f} min, {ep} epochs, val loss {best:.5f}")
                    del model
                    gpu_reset()

                guard(f"{name} {mname}", one)

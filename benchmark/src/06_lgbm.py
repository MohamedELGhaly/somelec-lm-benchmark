# ============================================================================
# 6. LightGBM (Section 4.2): one model per scored horizon (T1, T3) or one model for the 24 hours (T2),
#    point forecasts (squared error) and deciles (quantile loss). For PV, power (inputs, P_cs and target) is
#    divided by the capacity scale of the forecast day and the forecasts are multiplied back, so the models
#    follow the September 2022 capacity loss instead of the output level of 2019-21.
# ============================================================================
import lightgbm as lgb

LGB_GRID = [(nl, lr) for nl in (15, 31, 63) for lr in (0.03, 0.1)]     # tuned on the validation period
LGB_BASE = dict(n_estimators=4000, min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.9, reg_lambda=1.0, verbose=-1, n_jobs=os.cpu_count())
if QUICK:
    LGB_GRID = [(15, 0.1), (31, 0.1)]
    LGB_BASE["n_estimators"] = 300


def lgb_design(td, pos, c, h, s):
    """Features for the target h steps after each origin, from the interpolated contexts c (n, L), already
    divided by the capacity scales s (n,): the last 12 values, the value one day before the target, the means
    over the last 1, 6 and 24 h, and the covariates known at the target time (P_cs also divided by s; plus the
    hour of the target for T2)."""
    spd = td.steps_per_day
    sph = spd // 24
    L = c.shape[1]
    feats = [c[:, -12:], c[:, [L - 1 - spd + h]],
             c[:, -sph:].mean(1, keepdims=True), c[:, -6 * sph:].mean(1, keepdims=True),
             c[:, -24 * sph:].mean(1, keepdims=True)]
    tp = (np.asarray(pos) + h)[:, None]
    cov = td.covariates(tp, pos)
    if "pcs" in cov:
        cov["pcs"] = cov["pcs"] / s[:, None]
    feats += list(cov.values())
    if td.name == "T2":
        feats.append(np.full((len(pos), 1), h - 1, np.float32))
    return np.concatenate(feats, 1).astype(np.float32)


def lgb_rows(td, pos, c, hs, s):
    S, Y = td.scored(pos), td.tgt(pos) / s[:, None]
    X, y = [], []
    for h in hs:
        m = S[:, h - 1]
        X.append(lgb_design(td, pos[m], c[m], h, s[m]))
        y.append(Y[m, h - 1])
    return np.concatenate(X), np.concatenate(y)


def run_lightgbm(tasks):
    for name in TASKS:
        if have_pred(name, "lightgbm", "test"):
            continue
        if time_left_h() < 0.3:
            log("time budget: LightGBM stopped")
            return
        td = tasks[name]
        t0 = time.time()
        tr, va, te = td.origins["train_all"], td.origins["val_all"], td.origins["test"]
        s_tr, s_va, s_te = td.scale(tr), td.scale(va), td.scale(te)
        ctr, cva = td.ctx(tr) / s_tr[:, None], td.ctx(va) / s_va[:, None]
        groups = [[h] for h in HORIZONS_10MIN] if name != "T2" else [list(range(1, td.H + 1))]
        fitted, info = [], []
        for hs in groups:
            Xtr, ytr = lgb_rows(td, tr, ctr, hs, s_tr)
            Xva, yva = lgb_rows(td, va, cva, hs, s_va)
            best = None
            for nl, lr in LGB_GRID:
                m = lgb.LGBMRegressor(num_leaves=nl, learning_rate=lr, **LGB_BASE)
                m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l2",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
                rmse = float(np.sqrt(np.mean((m.predict(Xva) - yva) ** 2)))
                if best is None or rmse < best[0]:
                    best = (rmse, nl, lr, m)
            rmse, nl, lr, m = best
            qm = []
            for tau in QUANTILES:
                mq = lgb.LGBMRegressor(objective="quantile", alpha=tau, num_leaves=nl, learning_rate=lr, **LGB_BASE)
                mq.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="quantile",
                       callbacks=[lgb.early_stopping(100, verbose=False)])
                qm.append(mq)
            fitted.append((hs, m, qm))
            info.append(dict(horizon=hs[0] if len(hs) == 1 else "all", num_leaves=nl, learning_rate=lr,
                             trees=int(m.best_iteration_ or m.n_estimators), val_rmse=rmse, n_train=len(ytr)))
            log(f"LightGBM {name} h={info[-1]['horizon']}: leaves={nl} lr={lr} trees={info[-1]['trees']} "
                f"val RMSE={rmse:.4f}")
        train_min = (time.time() - t0) / 60
        del ctr, cva
        cte = td.ctx(te) / s_te[:, None]
        point = np.full((len(te), td.H), np.nan, np.float32)
        q = np.full((len(te), td.H, len(QUANTILES)), np.nan, np.float32)
        for hs, m, qm in fitted:
            for h in hs:
                X = lgb_design(td, te, cte, h, s_te)
                point[:, h - 1] = m.predict(X) * s_te
                q[:, h - 1] = np.stack([mq.predict(X) for mq in qm], 1) * s_te[:, None]
        save_pred(name, "lightgbm", "test", te, point, q)
        # CPU time for 1,000 forecasts once the models are loaded (contexts, features, point models)
        n1 = min(1000, len(te))
        t1 = time.time()
        s1 = td.scale(te[:n1])
        c1 = td.ctx(te[:n1]) / s1[:, None]
        for hs, m, qm in fitted:
            for h in hs:
                m.predict(lgb_design(td, te[:n1], c1, h, s1)) * s1
        cpu_s = (time.time() - t1) * 1000 / n1
        pd.DataFrame(info).to_csv(OUT / "metrics" / f"lightgbm_hyperparameters_{name}.csv", index=False)
        save_timing(name, "lightgbm", params=None, train_min=train_min, infer_cpu_s_per_1000=cpu_s,
                    note="six horizon models (T1, T3) or one model (T2); time covers the point models")
        log(f"LightGBM {name} done: {train_min:.1f} min training, {cpu_s:.2f} s per 1000 forecasts on CPU")

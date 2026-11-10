# ============================================================================
# 10. Run the stages (each model is skipped if its forecasts already exist)
# ============================================================================
def stage(key, fn, *a):
    if not RUN.get(key, False):
        log(f"stage {key}: off")
        return
    if key != "report" and time_left_h() < 0.25:      # the report always runs: it only reads what is saved
        log(f"stage {key}: not started (time budget)")
        return
    t0 = time.time()
    log(f"===== stage {key}")
    guard(f"stage {key}", fn, *a)
    log(f"===== stage {key} finished in {(time.time() - t0) / 60:.1f} min")


tasks, P_REF = build_tasks()
print(describe(tasks).to_string(index=False))
stage("references", run_references, tasks)
stage("lightgbm", run_lightgbm, tasks)
stage("lstm", run_nn, tasks, "lstm")
stage("gpt2", run_nn, tasks, "gpt2")
stage("chronos_zs", run_chronos_zs, tasks)
stage("chronos_ft", run_chronos_ft, tasks)
stage("llmtime", run_llmtime, tasks)
stage("cpu_timing", run_cpu_timing, tasks)

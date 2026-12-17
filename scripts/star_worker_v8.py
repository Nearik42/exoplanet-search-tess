#!/usr/bin/env python3
"""Single-star worker v6: Subprocess TLS timeout + env-configurable limits.
Changes from v5:
  1. TLS runs in a multiprocessing subprocess — proc.kill() reliably stops
     C-level hangs that signal.alarm cannot interrupt.
  2. N_MAX configurable via GOOPER_N_MAX env var (default 5000, was 10000).
  3. TLS_TIMEOUT_SEC configurable via GOOPER_TLS_TIMEOUT env var (default 90).
  4. signal.alarm / SIGALRM removed entirely.
  All other logic unchanged from v5."""
import sys, json, pickle, time, os, warnings, numpy as np
import multiprocessing as mp
warnings.filterwarnings("ignore")

PERIOD_MIN, PERIOD_MAX = 0.5, 20.0
BLS_SDE_THRESHOLD = 5.0
TLS_SDE_THRESHOLD = 7.0
ALIAS_PERIODS_HARD = [1.0, 13.7]
ALIAS_PERIODS_SOFT = [0.5, 2.0]
ALIAS_TOL = 0.03
N_MAX = int(os.environ.get('GOOPER_N_MAX', '2800'))
N_FREQS_MAX = 50000
TLS_TIMEOUT_SEC = int(os.environ.get('GOOPER_TLS_TIMEOUT', '90'))
DURATION_GRID_STEP = float(os.environ.get("GOOPER_DURATION_GRID_STEP", "1.05"))
BLS_GATE_THRESHOLD = float(os.environ.get("GOOPER_BLS_GATE", "0"))
OVERSAMPLING_FACTOR = float(os.environ.get("GOOPER_OVERSAMPLING", "0.3"))
MAX_PERIODS = int(os.environ.get("GOOPER_MAX_PERIODS", "5000"))
GAP_THRESHOLD = 0.5  # days
BASELINE_CAP_DAYS = float(os.environ.get("GOOPER_BASELINE_CAP", "81"))
FALLBACK_ENABLED = os.environ.get("GOOPER_FALLBACK", "1") == "1"
FALLBACK_BASELINE = 54  # days
FALLBACK_N_MAX = 2200
FALLBACK_OS = 0.25
FALLBACK_TIMEOUT = 60
FALLBACK_DURATION_STEP = 1.12 


def gap_aware_downsample(t, f, n_target):
    """Downsample by splitting at gaps > GAP_THRESHOLD, then time-bin
    downsampling within each contiguous segment proportionally.
    Each segment gets at least min(500, segment_length) output points."""
    # Find gap indices
    dt = np.diff(t)
    gap_indices = np.where(dt > GAP_THRESHOLD)[0]

    # Build segment boundaries
    starts = np.concatenate([[0], gap_indices + 1])
    ends = np.concatenate([gap_indices + 1, [len(t)]])

    seg_lengths = ends - starts
    total_points = int(np.sum(seg_lengths))

    # Allocate points per segment: proportional to length, enforce N_MAX hard ceiling
    # (Codex review: min-500 per segment can blow N_MAX with many fragments)
    seg_targets = np.zeros(len(starts), dtype=int)
    HARD_FLOOR = 50  # absolute minimum per segment
    SOFT_FLOOR = 200  # preferred minimum per segment

    # First pass: proportional with soft floor
    for i, slen in enumerate(seg_lengths):
        proportional = int(round(n_target * slen / total_points))
        seg_targets[i] = max(min(SOFT_FLOOR, slen), proportional)

    # Hard enforce N_MAX: scale down if over budget
    total_alloc = int(np.sum(seg_targets))
    if total_alloc > n_target:
        scale = n_target / total_alloc
        for i in range(len(seg_targets)):
            seg_targets[i] = max(HARD_FLOOR, int(seg_targets[i] * scale))
        # Final trim if still over (rounding artifacts)
        while int(np.sum(seg_targets)) > n_target and np.max(seg_targets) > HARD_FLOOR:
            seg_targets[np.argmax(seg_targets)] -= 1

    t_out_all, f_out_all = [], []
    for i in range(len(starts)):
        s, e = starts[i], ends[i]
        t_seg, f_seg = t[s:e], f[s:e]
        n_seg = seg_targets[i]

        if len(t_seg) <= n_seg:
            # Keep all points in this segment
            t_out_all.append(t_seg)
            f_out_all.append(f_seg)
        else:
            # Time-bin downsample within segment
            n_bins = n_seg
            bin_edges = np.linspace(t_seg.min(), t_seg.max() + 1e-10, n_bins + 1)
            bin_idx = np.clip(np.digitize(t_seg, bin_edges) - 1, 0, n_bins - 1)
            t_binned, f_binned = [], []
            for b in range(n_bins):
                mask = bin_idx == b
                if np.any(mask):
                    t_binned.append(np.median(t_seg[mask]))
                    f_binned.append(np.median(f_seg[mask]))
            t_out_all.append(np.array(t_binned))
            f_out_all.append(np.array(f_binned))

    return np.concatenate(t_out_all), np.concatenate(f_out_all)


def _run_tls_subprocess(t_list, f_list, period_min, period_max, oversampling, duration_step, max_periods, queue):
    """Run TLS inside a spawned subprocess. Imports transitleastsquares here
    so the parent never loads its C extensions."""
    import warnings as _w
    _w.filterwarnings("ignore")
    try:
        import numpy as _np
        from transitleastsquares import transitleastsquares
        tc = _np.array(t_list, dtype=float)
        fc = _np.array(f_list, dtype=float)

        # Use oversampling_factor directly — TLS generates its own period grid
        # Lower oversampling = fewer trial periods = faster
        model = transitleastsquares(tc, fc, verbose=False)
        tls = model.power(period_min=period_min, period_max=period_max,
                          oversampling_factor=oversampling, duration_grid_step=duration_step,
                          use_threads=1, show_progress_bar=False)
        queue.put({
            "SDE": float(tls.SDE),
            "period": float(tls.period),
            "depth": float(tls.depth) if hasattr(tls, "depth") else 1.0,
            "duration": float(tls.duration),
            "T0": float(tls.T0),
            "distinct_transit_count": int(getattr(tls, 'distinct_transit_count', 0)),
        })
    except Exception as e:
        queue.put({"error": str(e)})


def process_star(pkl_path, tic_id):
    start = time.time()
    timings = {}

    with open(pkl_path, "rb") as fh:
        d = pickle.load(fh)
    t, f = np.array(d["time"], dtype=float), np.array(d["flux"], dtype=float)
    g = np.isfinite(t) & np.isfinite(f)
    t, f = t[g], f[g]
    if len(t) < 100:
        return {"tic_id": tic_id, "status": "too_few_points",
                "n_points": len(t), "n_points_ds": len(t),
                **timings, "elapsed": time.time()-start}

    f = f / np.nanmedian(f)

    # Detrend: ~12h window (Codex: 6.7h too aggressive for long transits)
    from scipy.ndimage import median_filter
    detrend_window = min(361, len(f)//3*2+1)
    if detrend_window % 2 == 0: detrend_window += 1
    if len(f) > 200:
        trend = median_filter(f, size=detrend_window)
        trend[~np.isfinite(trend)] = 1.0
        trend[np.abs(trend) < 1e-8] = 1.0
        f_det = f / trend
    else:
        f_det = f

    # Asymmetric clipping: -8σ / +5σ (Codex: symmetric kills real transits)
    med, std = np.nanmedian(f_det), np.nanstd(f_det)
    good = (f_det > med - 8 * std) & (f_det < med + 5 * std)
    tc, fc = t[good], f_det[good]

    # F4: Flare REMOVAL pre-BLS (Codex: don't replace with median)
    f_med, f_std = np.nanmedian(fc), np.nanstd(fc)
    flare_mask = fc > f_med + 3 * f_std
    if np.any(flare_mask):
        expanded = np.convolve(flare_mask.astype(int), [1,1,1], mode='same') > 0
        n_flares = int(np.sum(expanded))
        keep = ~expanded
        tc_clean, fc_clean = tc[keep], fc[keep]
    else:
        tc_clean, fc_clean = tc, fc
        n_flares = 0

    timings["elapsed_clean"] = round(time.time()-start, 2)

    n_original = len(tc_clean)
    if n_original < 100:
        return {"tic_id": tic_id, "status": "too_few_after_clean",
                "n_flares_masked": n_flares,
                "n_points": n_original, "n_points_ds": n_original,
                **timings, "elapsed": round(time.time()-start,1)}

    # ===== Baseline Cap (v8: limit to first N days) =====
    baseline = tc_clean[-1] - tc_clean[0]
    if BASELINE_CAP_DAYS > 0 and baseline > BASELINE_CAP_DAYS:
        cutoff = tc_clean[0] + BASELINE_CAP_DAYS
        cap_mask = tc_clean <= cutoff
        tc_clean = tc_clean[cap_mask]
        fc_clean = fc_clean[cap_mask]
        n_original = len(tc_clean)  # update after cap

    # ===== Gap-aware downsample BEFORE BLS (v5: split at sector gaps) =====
    if n_original > N_MAX:
        tc_ds, fc_ds = gap_aware_downsample(tc_clean, fc_clean, N_MAX)
    else:
        tc_ds, fc_ds = tc_clean, fc_clean
    n_ds = len(tc_ds)

    # ===== BLS =====
    t_bls_start = time.time()
    from astropy.timeseries import BoxLeastSquares
    bls = BoxLeastSquares(tc_ds, fc_ds)
    baseline = tc_ds.max() - tc_ds.min()
    n_freqs = min(N_FREQS_MAX, max(5000, int(baseline * 50)))
    freqs = np.linspace(1/PERIOD_MAX, 1/PERIOD_MIN, n_freqs)
    periods = 1.0 / freqs
    durations = np.array([0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25])

    result = bls.power(periods, durations, objective="snr")
    best_idx = np.argmax(result.power)
    bls_sde = float((result.power[best_idx] - np.nanmedian(result.power)) / max(np.nanstd(result.power), 1e-10))
    bls_period = float(result.period[best_idx])
    bls_duration = float(result.duration[best_idx])
    timings["elapsed_bls"] = round(time.time()-t_bls_start, 2)

    if bls_sde < BLS_SDE_THRESHOLD:
        return {"tic_id": tic_id, "status": "no_signal", "bls_sde": round(bls_sde,2),
                "bls_period": round(bls_period,4), "bls_duration_h": round(bls_duration*24,2),
                "n_flares_masked": n_flares, "n_points": n_original,
                "n_points_ds": n_ds, **timings,
                "elapsed": round(time.time()-start,1)}

    
    # BLS Gate: if enabled, skip TLS for stars below gate threshold
    if BLS_GATE_THRESHOLD > 0 and bls_sde < BLS_GATE_THRESHOLD:
        return {"tic_id": tic_id, "status": "below_bls_gate",
                "bls_sde": round(bls_sde,2), "bls_period": round(bls_period,4),
                "bls_duration_h": round(bls_duration*24,2),
                "bls_gate_threshold": BLS_GATE_THRESHOLD,
                "n_flares_masked": n_flares, "n_points": n_original,
                "n_points_ds": n_ds, **timings,
                "elapsed": round(time.time()-start,1)}

# ===== TLS via subprocess with hard kill timeout =====
    t_tls_start = time.time()

    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_run_tls_subprocess,
        args=(tc_ds.tolist(), fc_ds.tolist(), PERIOD_MIN, PERIOD_MAX, OVERSAMPLING_FACTOR, DURATION_GRID_STEP, MAX_PERIODS, queue),
    )
    proc.start()
    proc.join(timeout=TLS_TIMEOUT_SEC)

    tls_timed_out = False
    tls_result = None

    if proc.is_alive():
        proc.kill()
        proc.join()
        tls_timed_out = True
    elif not queue.empty():
        tls_result = queue.get_nowait()
        if "error" in tls_result:
            tls_result = None
            tls_timed_out = True  # treat subprocess crash like timeout

    timings["elapsed_tls"] = round(time.time()-t_tls_start, 2)

    if tls_timed_out or tls_result is None:
        return {"tic_id": tic_id, "status": "tls_timeout",
                "bls_sde": round(bls_sde,2), "bls_period": round(bls_period,4),
                "bls_duration_h": round(bls_duration*24,2),
                "n_flares_masked": n_flares, "n_points": n_original,
                "n_points_ds": n_ds, **timings,
                "elapsed": round(time.time()-start,1)}

    tls_sde = tls_result["SDE"]
    tls_period = tls_result["period"]
    transit_depth = float(1 - tls_result["depth"]) * 1e6

    if tls_sde < TLS_SDE_THRESHOLD:
        return {"tic_id": tic_id, "status": "below_tls",
                "bls_sde": round(bls_sde,2), "tls_sde": round(tls_sde,2),
                "bls_period": round(bls_period,4), "tls_period": round(tls_period,4),
                "bls_duration_h": round(bls_duration*24,2),
                "transit_depth_ppm": round(transit_depth,1),
                "n_points": n_original, "n_points_ds": n_ds,
                "n_flares_masked": n_flares, **timings,
                "elapsed": round(time.time()-start,1)}

    flags = []
    for ap in ALIAS_PERIODS_HARD:
        if abs(tls_period - ap) / ap < ALIAS_TOL:
            flags.append(f"alias_hard_{ap}d")


    for ap in ALIAS_PERIODS_SOFT:
        if abs(tls_period - ap) / ap < ALIAS_TOL:
            flags.append(f"possible_alias_{ap}d")

    # F3: Lomb-Scargle rotation flag — on CAPPED data (v4: not raw)
    t_ls_start = time.time()
    ls_period_val, ls_fap_val = 0.0, 1.0
    try:
        from astropy.timeseries import LombScargle
        ls = LombScargle(tc_ds, fc_ds)
        freq, power = ls.autopower(minimum_frequency=1/20, maximum_frequency=1/0.1, samples_per_peak=5)
        best_ls_idx = np.argmax(power)
        ls_period_val = float(1.0 / freq[best_ls_idx])
        ls_fap_val = float(ls.false_alarm_probability(power[best_ls_idx]))
        if ls_fap_val < 1e-4:
            # Harmonic check: P/3, P/2, P, 2P, 3P
            for harmonic in [1/3, 0.5, 1.0, 2.0, 3.0]:
                test_p = ls_period_val * harmonic
                if test_p > 0 and abs(tls_period - test_p) / test_p < 0.05:
                    flags.append(f"rotation_match_x{harmonic}")
                    break
    except Exception:
        pass
    timings["elapsed_ls"] = round(time.time()-t_ls_start, 2)

    return {
        "tic_id": tic_id, "status": "CANDIDATE",
        "bls_sde": round(bls_sde,2), "tls_sde": round(tls_sde,2),
        "bls_period": round(bls_period,4), "tls_period": round(tls_period,4),
        "bls_duration_h": round(bls_duration*24,2),
        "transit_depth_ppm": round(transit_depth,1),
        "tls_duration": round(tls_result["duration"],4),
        "tls_t0": round(tls_result["T0"],4),
        "n_transits": tls_result["distinct_transit_count"],
        "flags": flags, "n_flares_masked": n_flares,
        "n_points": n_original, "n_points_ds": n_ds,
        "ls_period": round(ls_period_val,4), "ls_fap": ls_fap_val,
        **timings, "elapsed": round(time.time()-start,1)
    }

if __name__ == "__main__":
    pkl_path = sys.argv[1]
    tic_id = sys.argv[2]
    result = process_star(pkl_path, tic_id)
    print(json.dumps(result))

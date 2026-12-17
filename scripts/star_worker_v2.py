#!/usr/bin/env python3
"""Single-star worker v2: process ONE star with Phase 3a FP filters.
Filters: F1 (alias reject), F4 (flare mask pre-BLS), F3 (LS rotation flag)."""
import sys, json, pickle, time, warnings, numpy as np
warnings.filterwarnings("ignore")

PERIOD_MIN, PERIOD_MAX = 0.5, 20.0
BLS_SDE_THRESHOLD = 5.0
TLS_SDE_THRESHOLD = 7.0
ALIAS_PERIODS_HARD = [1.0, 13.7]  # Hard reject
ALIAS_PERIODS_SOFT = [0.5, 2.0]  # Soft flag only
ALIAS_TOL = 0.03

def process_star(pkl_path, tic_id):
    start = time.time()
    d = pickle.load(open(pkl_path, "rb"))
    t, f = np.array(d["time"], dtype=float), np.array(d["flux"], dtype=float)
    g = np.isfinite(t) & np.isfinite(f)
    t, f = t[g], f[g]
    if len(t) < 100:
        return {"tic_id": tic_id, "status": "too_few_points", "elapsed": time.time()-start}

    # Normalize
    f_raw = f.copy()  # Keep raw for LS later
    t_raw = t.copy()
    f = f / np.nanmedian(f)

    # Simple detrend (median filter)
    from scipy.ndimage import median_filter
    if len(f) > 200:
        trend = median_filter(f, size=min(201, len(f)//3*2+1))
        f_det = f / trend
    else:
        f_det = f

    # 5-sigma clip
    med, std = np.nanmedian(f_det), np.nanstd(f_det)
    good = np.abs(f_det - med) < 5 * std
    tc, fc = t[good], f_det[good]

    # F4: Flare masking pre-BLS (3-sigma POSITIVE outlier clipping)
    f_med = np.nanmedian(fc)
    f_std = np.nanstd(fc)
    flare_mask = fc > f_med + 3 * f_std
    if np.any(flare_mask):
        expanded = np.convolve(flare_mask.astype(int), [1,1,1], mode='same') > 0
        n_flares = int(np.sum(expanded))
        fc_clean = fc.copy()
        fc_clean[expanded] = f_med
    else:
        fc_clean = fc
        n_flares = 0

    # BLS (on flare-masked LC)
    from astropy.timeseries import BoxLeastSquares
    bls = BoxLeastSquares(tc, fc_clean)
    periods = np.linspace(PERIOD_MIN, PERIOD_MAX, max(1000, int((tc.max()-tc.min())*10)))
    result = bls.power(periods, 0.01, objective="snr")
    best_idx = np.argmax(result.power)
    bls_sde = float((result.power[best_idx] - np.nanmedian(result.power)) / max(np.nanstd(result.power), 1e-10))
    bls_period = float(result.period[best_idx])

    if bls_sde < BLS_SDE_THRESHOLD:
        return {"tic_id": tic_id, "status": "no_signal", "bls_sde": round(bls_sde,2),
                "n_flares_masked": n_flares, "elapsed": round(time.time()-start,1)}

    # TLS with use_threads=1 (star-level parallelism handles multi-core)
    from transitleastsquares import transitleastsquares
    model = transitleastsquares(tc, fc_clean, verbose=False)
    tls = model.power(period_min=PERIOD_MIN, period_max=PERIOD_MAX,
                      oversampling_factor=1, duration_grid_step=1.1,
                      use_threads=1, show_progress_bar=False)
    tls_sde = float(tls.SDE)
    tls_period = float(tls.period)
    transit_depth = float(1 - tls.depth) * 1e6 if hasattr(tls, "depth") else 0

    if tls_sde < TLS_SDE_THRESHOLD:
        return {"tic_id": tic_id, "status": "below_tls",
                "bls_sde": round(bls_sde,2), "tls_sde": round(tls_sde,2),
                "bls_period": round(bls_period,4), "tls_period": round(tls_period,4),
                "transit_depth_ppm": round(transit_depth,1),
                "n_flares_masked": n_flares, "elapsed": round(time.time()-start,1)}

    # --- Phase 3a FP Filters ---
    flags = []

    # F1: Period alias rejection (HARD REJECT)
    for ap in ALIAS_PERIODS_HARD:
        if abs(tls_period - ap) / ap < ALIAS_TOL:
            return {"tic_id": tic_id, "status": "alias_reject",
                    "bls_sde": round(bls_sde,2), "tls_sde": round(tls_sde,2),
                    "bls_period": round(bls_period,4), "tls_period": round(tls_period,4),
                    "alias_match": ap, "n_flares_masked": n_flares,
                    "elapsed": round(time.time()-start,1)}


    # F1b: Soft alias flags (not rejected, just flagged)
    for ap in ALIAS_PERIODS_SOFT:
        if abs(tls_period - ap) / ap < ALIAS_TOL:
            flags.append(f"possible_alias_{ap}d")
    # F3: Lomb-Scargle rotation period check (FLAG only)
    ls_period_val, ls_fap_val = 0.0, 1.0
    try:
        from astropy.timeseries import LombScargle
        f_norm = f_raw / np.nanmedian(f_raw)
        ls = LombScargle(t_raw, f_norm)
        freq, power = ls.autopower(minimum_frequency=1/20, maximum_frequency=1/0.1, samples_per_peak=5)
        best_ls_idx = np.argmax(power)
        ls_period_val = float(1.0 / freq[best_ls_idx])
        ls_fap_val = float(ls.false_alarm_probability(power[best_ls_idx]))
        if ls_fap_val < 1e-4:
            for harmonic in [0.5, 1.0, 2.0, 3.0]:
                test_p = ls_period_val * harmonic
                if test_p > 0 and abs(tls_period - test_p) / test_p < 0.05:
                    flags.append(f"rotation_match_x{harmonic}")
                    break
    except Exception:
        pass

    status = "CANDIDATE"
    return {
        "tic_id": tic_id, "status": status,
        "bls_sde": round(bls_sde,2), "tls_sde": round(tls_sde,2),
        "bls_period": round(bls_period,4), "tls_period": round(tls_period,4),
        "transit_depth_ppm": round(transit_depth,1),
        "tls_duration": round(float(tls.duration),4),
        "tls_t0": round(float(tls.T0),4),
        "n_transits": int(getattr(tls, 'distinct_transit_count', 0)),
        "flags": flags, "n_flares_masked": n_flares,
        "ls_period": round(ls_period_val,4), "ls_fap": ls_fap_val,
        "elapsed": round(time.time()-start,1)
    }

if __name__ == "__main__":
    pkl_path = sys.argv[1]
    tic_id = sys.argv[2]
    result = process_star(pkl_path, tic_id)
    print(json.dumps(result))

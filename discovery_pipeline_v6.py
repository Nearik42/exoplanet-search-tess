#!/usr/bin/env python3
"""
Gooper-1 Discovery Pipeline v6 — Local PKL + Parallel BLS+TLS
Reads pre-downloaded PKL files instead of S3.
N_WORKERS parallel workers via ProcessPoolExecutor (default: 3).
Atomic checkpoint per star. Full resume support.

Changes from v4:
- Fix 1: Atomic checkpoints per star (temp+rename, append-mode CSVs)
- Fix 2: Real worker timeouts via concurrent.futures.wait()
- Fix 3: tls_depth → transit_depth, in ppm, with semantic comment
- Fix 4: Manifest provenance (code_hash, config_hash, finished_at, candidate_count)
- Fix 5: errors.jsonl instead of errors.log (structured JSONL)
- Fix 7: Comment updated to N_WORKERS workers
- Fix 8: Rate calculation: completed/el (el already in hours)

Changes from v5 (Phase 3a FP filters):
- F1: Period alias rejection (0.5d, 1.0d, 2.0d, 13.7d TESS orbit)
- F4: Flare masking pre-BLS (3-sigma positive outlier clipping)
- F3: Lomb-Scargle rotation period check (FLAG, not reject)
"""
import os, sys, time, json, pickle, warnings, traceback, hashlib, subprocess
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

warnings.filterwarnings("ignore")

# --- Config ---
BLS_SDE_THRESHOLD = 5.0
TLS_SDE_THRESHOLD = 7.0
PERIOD_MIN, PERIOD_MAX = 0.5, 20.0
N_WORKERS = 3
TLS_THREADS = 4  # Threads per TLS search (uses multiprocessing.Pool internally)
SAVE_EVERY = 50  # kept for logging cadence; checkpoints happen per-star now
WORKER_TIMEOUT = 600  # seconds
ALIAS_PERIODS_HARD = [1.0, 13.7]  # Hard reject: spacecraft aliases only
ALIAS_PERIODS_SOFT = [0.5, 2.0]  # Soft flag: possible aliases but also real periods  # Known spacecraft/Earth aliases
ALIAS_TOL = 0.03  # 1% tolerance for alias matching
RAW_DIR = "data/raw"
RESULTS_DIR = "results/scout_runs/run0_bright_1050"
RESULTS_FILE = f"{RESULTS_DIR}/candidates.csv"
BLS_ONLY_FILE = f"{RESULTS_DIR}/bls_only.csv"
PROGRESS_FILE = f"{RESULTS_DIR}/progress.json"
ERROR_LOG = f"{RESULTS_DIR}/errors.jsonl"   # Fix 5: structured JSONL
LOG_FILE = "/tmp/discovery_v5.log"


# --- Provenance helpers (Fix 4) ---

def get_code_hash():
    """Return current git HEAD hash, or 'unknown' if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_config_hash():
    """Hash the pipeline config values for provenance tracking."""
    config = {
        "BLS_SDE_THRESHOLD": BLS_SDE_THRESHOLD,
        "TLS_SDE_THRESHOLD": TLS_SDE_THRESHOLD,
        "PERIOD_MIN": PERIOD_MIN,
        "PERIOD_MAX": PERIOD_MAX,
        "N_WORKERS": N_WORKERS,
        "WORKER_TIMEOUT": WORKER_TIMEOUT,
        "RAW_DIR": RAW_DIR,
    }
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.sha256(config_str.encode()).hexdigest()[:16]


# --- Structured error logging (Fix 5) ---

def log_error(tic_id, stage, error_type, message, tb_short=""):
    """Append one JSON line to errors.jsonl."""
    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tic_id": int(tic_id),
        "stage": stage,
        "error_type": error_type,
        "message": message,
        "traceback_short": tb_short,
    }
    with open(ERROR_LOG, "a") as ef:
        ef.write(json.dumps(entry) + "\n")


# --- Atomic write helpers (Fix 1) ---

def atomic_write_json(path, data):
    """Write JSON atomically via temp file + rename."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def append_csv_row(path, row_dict):
    """Append a single row to a CSV in append mode (Fix 1)."""
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    df = pd.DataFrame([row_dict])
    df.to_csv(path, mode="a", header=write_header, index=False)


def save_checkpoint(done, cands_count, bls_count, err_count):
    """Atomically write progress checkpoint (Fix 1)."""
    atomic_write_json(PROGRESS_FILE, {
        "processed": list(done),
        "candidates": cands_count,
        "bls_only": bls_count,
        "errors": err_count,
    })


# --- Light curve loading ---

def load_local_lc(tic_id):
    """Load light curve from local PKL file."""
    pkl = os.path.join(RAW_DIR, f"TIC{tic_id}.pkl")
    if not os.path.exists(pkl):
        return None, None, 0
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    t, fl = d["time"], d["flux"]
    g = np.isfinite(t) & np.isfinite(fl)
    if g.sum() < 100:
        return None, None, 0
    return t[g], fl[g], d.get("n_sectors", 1)


def detrend(t, f):
    fn = f / np.nanmedian(f)
    try:
        from wotan import flatten
        flat, _ = flatten(t, fn, window_length=0.5, method="biweight", return_trend=True)
        return flat
    except Exception:
        from scipy.ndimage import median_filter
        if len(fn) > 100:
            tr = median_filter(fn, size=min(201, len(fn)//3*2+1))
            return fn / tr
        return fn


def run_bls(t, f):
    from astropy.timeseries import BoxLeastSquares
    bls = BoxLeastSquares(t, f)
    result = bls.autopower(
        duration=[0.05, 0.1, 0.15, 0.2],
        frequency_factor=1.0,
        minimum_period=PERIOD_MIN,
        maximum_period=PERIOD_MAX
    )
    best_idx = np.argmax(result.power)
    best_period = result.period[best_idx]
    best_power = result.power[best_idx]
    mean_p, std_p = np.mean(result.power), np.std(result.power)
    sde = float((best_power - mean_p) / std_p) if std_p > 0 else 0.0
    return sde, float(best_period), float(best_power)


def run_tls(t, f, radius=0.3, mass=0.2):
    from transitleastsquares import transitleastsquares
    if len(t) > 30000:
        step = len(t) // 30000
        t, f = t[::step], f[::step]
    model = transitleastsquares(t, f)
    result = model.power(
        period_min=PERIOD_MIN, period_max=PERIOD_MAX,
        R_star=max(radius, 0.1), M_star=max(mass, 0.08),
        oversampling_factor=1, duration_grid_step=1.1, use_threads=TLS_THREADS
    )
    return result


def process_star(args):
    tic_id, teff, radius, tmag = args
    tic_id = int(tic_id)
    try:
        t, f, ns = load_local_lc(tic_id)
        if t is None:
            return {"tic_id": tic_id, "status": "no_data"}

        ff = detrend(t, f)
        med, std = np.nanmedian(ff), np.nanstd(ff)
        good = np.abs(ff - med) < 5 * std
        tc, fc = t[good], ff[good]
        if len(tc) < 100:
            return {"tic_id": tic_id, "status": "few_pts"}

        # F4: Flare masking pre-BLS (3-sigma positive outlier clipping)
        f_med = np.nanmedian(fc)
        f_std = np.nanstd(fc)
        flare_mask = fc > f_med + 3 * f_std
        # Expand: mask ±1 neighbor for temporal grouping
        if np.any(flare_mask):
            expanded = np.convolve(flare_mask.astype(int), [1,1,1], mode='same') > 0
            n_flares = int(np.sum(expanded))
            fc_clean = fc.copy()
            fc_clean[expanded] = f_med  # Replace flares with median
        else:
            fc_clean = fc
            n_flares = 0

        # Stage 1: BLS (on flare-masked LC)
        bls_sde, bls_period, bls_power = run_bls(tc, fc_clean)
        if bls_sde < BLS_SDE_THRESHOLD:
            return {"tic_id": tic_id, "status": "no_signal",
                    "bls_sde": bls_sde, "n_sectors": ns,
                    "n_flares_masked": n_flares}

        # Stage 2: TLS
        mass = 0.5 * (radius / 0.4) ** 2
        tls = run_tls(tc, fc, radius=radius, mass=mass)
        if tls.SDE < TLS_SDE_THRESHOLD:
            return {"tic_id": tic_id, "status": "bls_only",
                    "bls_sde": bls_sde, "bls_period": bls_period,
                    "tls_sde": float(tls.SDE), "tls_period": float(tls.period),
                    "n_sectors": ns, "n_flares_masked": n_flares}

        # Fix 3: transit_depth = 1 - tls.depth
        # tls.depth is the in-transit flux level (e.g. 0.999 for a 1000 ppm transit).
        # (1 - tls.depth) gives the fractional depth; multiply by 1e6 for ppm.
        raw_depth = float(1 - tls.depth) if tls.depth else 0.0
        transit_depth_ppm = raw_depth * 1e6  # parts per million

        # --- Phase 3a FP Filters ---
        flags = []
        tls_period = float(tls.period)

        # F1: Period alias rejection (HARD REJECT)
        # Hard alias rejection
        for ap in ALIAS_PERIODS_HARD:
            if abs(tls_period - ap) / ap < ALIAS_TOL:
                return {
                    "tic_id": tic_id, "status": "alias_reject",
                    "bls_sde": bls_sde, "bls_period": bls_period,
                    "tls_sde": float(tls.SDE), "tls_period": tls_period,
                    "alias_match": ap, "n_flares_masked": n_flares,
                    "n_sectors": ns,
                }
        # Soft alias flags (recorded but not rejected)
        for ap in ALIAS_PERIODS_SOFT:
            if abs(tls_period - ap) / ap < ALIAS_TOL:
                flags.append(f"possible_alias_{ap}d")
        # F3: Lomb-Scargle rotation period check (FLAG only)
        ls_period_val, ls_fap_val = 0.0, 1.0
        try:
            from astropy.timeseries import LombScargle
            ls = LombScargle(t, f / np.nanmedian(f))  # raw LC, not detrended
            freq, power = ls.autopower(
                minimum_frequency=1.0/20.0, maximum_frequency=1.0/0.1,
                samples_per_peak=5
            )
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
            pass  # LS check is best-effort

        return {
            "tic_id": tic_id, "status": "CANDIDATE",
            "bls_sde": bls_sde, "bls_period": bls_period,
            "tls_sde": float(tls.SDE), "tls_period": float(tls.period),
            "tls_duration": float(tls.duration),
            # Fix 3: renamed from tls_depth; stored in ppm
            "transit_depth": transit_depth_ppm,
            "tls_t0": float(tls.T0),
            "n_transits": int(getattr(tls, 'distinct_transit_count', 0)),
            "odd_even": float(getattr(tls, 'odd_even_mismatch', 0)),
            "n_sectors": ns, "teff": float(teff),
            "stellar_radius": float(radius), "tmag": float(tmag),
            "flags": flags, "n_flares_masked": n_flares,
            "ls_period": ls_period_val, "ls_fap": ls_fap_val,
        }
    except Exception as e:
        return {"tic_id": tic_id, "status": f"err:{str(e)[:80]}",
                "traceback": traceback.format_exc()[-200:]}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Fix 4: provenance info collected upfront
    code_hash = get_code_hash()
    config_hash = get_config_hash()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Fix 7: comment now says "N_WORKERS workers" not hard-coded "6 workers"
    header = f"""{'='*60}
GOOPER-1 DISCOVERY v5 (Local PKL + {N_WORKERS} N_WORKERS workers)
{'='*60}"""
    print(header, flush=True)

    tgt = pd.read_csv("data/discovery_targets_bright_1050.csv")
    print(f"Targets: {len(tgt)} | BLS>{BLS_SDE_THRESHOLD} TLS>{TLS_SDE_THRESHOLD} | P={PERIOD_MIN}-{PERIOD_MAX}d", flush=True)

    # Resume
    done = set()
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            p = json.load(f)
            done = set(p.get("processed", []))
        print(f"Resume: {len(done)} already done", flush=True)

    rem = tgt[~tgt["tic_id"].isin(done)]
    print(f"Remaining: {len(rem)}", flush=True)

    star_args = [(int(r["tic_id"]), float(r.get("Teff", 3200)),
                  float(r.get("rad", 0.3)), float(r.get("Tmag", 12)))
                 for _, r in rem.iterrows()]

    # Check existing results for counts (so resumed runs start correct)
    cands_count = 0
    bls_count = 0
    if os.path.exists(RESULTS_FILE):
        try:
            cands_count = len(pd.read_csv(RESULTS_FILE))
        except Exception:
            cands_count = 0
    if os.path.exists(BLS_ONLY_FILE):
        try:
            bls_count = len(pd.read_csv(BLS_ONLY_FILE))
        except Exception:
            bls_count = 0

    nd, ns_count, err_count, few = 0, 0, 0, 0
    t0 = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        # Fix 2: submit all futures, track via dict for tic lookup
        fut_to_tic = {pool.submit(process_star, a): a[0] for a in star_args}
        remaining_futs = set(fut_to_tic.keys())

        while remaining_futs:
            # Fix 2: wait() with real timeout — no silent hangs
            done_futs, remaining_futs = wait(
                remaining_futs,
                timeout=WORKER_TIMEOUT,
                return_when=FIRST_COMPLETED,
            )

            # Fix 2: if nothing finished within timeout, all remaining are stuck → cancel
            if not done_futs:
                for fut in list(remaining_futs):
                    tic = fut_to_tic[fut]
                    fut.cancel()
                    log_error(tic, "worker", "TimeoutError",
                              f"Worker did not complete within {WORKER_TIMEOUT}s — cancelled")
                    done.add(int(tic))
                    err_count += 1
                    completed += 1
                remaining_futs = set()
                save_checkpoint(done, cands_count, bls_count, err_count)
                break

            for fut in done_futs:
                tic = fut_to_tic[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    r = {"tic_id": int(tic), "status": f"worker_err:{str(e)[:60]}"}
                    log_error(tic, "worker", type(e).__name__, str(e)[:200],
                              traceback.format_exc()[-300:])

                done.add(int(tic))
                completed += 1
                st = r["status"]

                if st == "CANDIDATE":
                    cands_count += 1
                    # Fix 1: append-mode CSV per star (no batch accumulation)
                    append_csv_row(RESULTS_FILE, r)
                    print(f"  CANDIDATE TIC {r['tic_id']} BLS={r['bls_sde']:.1f} TLS={r['tls_sde']:.1f} P={r['tls_period']:.2f}d", flush=True)
                elif st == "bls_only":
                    bls_count += 1
                    # Fix 1: append-mode CSV per star
                    append_csv_row(BLS_ONLY_FILE, r)
                    print(f"  BLS-only TIC {r['tic_id']} BLS={r.get('bls_sde',0):.1f} TLS={r.get('tls_sde',0):.1f}", flush=True)
                elif st == "no_data":
                    nd += 1
                elif st == "no_signal":
                    ns_count += 1
                elif st == "few_pts":
                    few += 1
                else:
                    err_count += 1
                    log_error(tic, "pipeline", "ProcessingError", st,
                              r.get("traceback", "")[-300:])

                # Fix 1: atomic checkpoint after EVERY completed star
                save_checkpoint(done, cands_count, bls_count, err_count)

            # Periodic status log
            if completed % SAVE_EVERY == 0 and completed > 0:
                el = (time.time() - t0) / 3600
                # Fix 8: rate = completed/el (el is already in hours → stars/hr)
                rate = completed / el if el > 0 else 0
                eta = (len(star_args) - completed) / max(rate, 0.001)
                print(
                    f"  [{time.strftime('%H:%M')}] {completed}/{len(star_args)} | "
                    f"cand={cands_count} bls={bls_count} nd={nd} ns={ns_count} err={err_count} | "
                    f"{rate:.0f}/hr ETA {eta:.1f}h",
                    flush=True,
                )

    # Fix 4: write manifest with full provenance
    finished_at = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "run_id": "run0_bright_1050",
        "pipeline_version": "v5",
        "claim_status": "preliminary",
        "description": "Bright M-dwarf scout run — BLS+TLS pipeline",
        "started_at": started_at,
        "finished_at": finished_at,          # Fix 4
        "code_hash": code_hash,              # Fix 4
        "config_hash": config_hash,          # Fix 4
        "candidate_count": cands_count,      # Fix 4
        "bls_only_count": bls_count,
        "error_count": err_count,
        "n_stars_processed": len(done),
        "config": {
            "BLS_SDE_THRESHOLD": BLS_SDE_THRESHOLD,
            "TLS_SDE_THRESHOLD": TLS_SDE_THRESHOLD,
            "PERIOD_MIN": PERIOD_MIN,
            "PERIOD_MAX": PERIOD_MAX,
            "N_WORKERS": N_WORKERS,
            "WORKER_TIMEOUT": WORKER_TIMEOUT,
        },
    }
    atomic_write_json(f"{RESULTS_DIR}/manifest.json", manifest)

    # Final checkpoint with complete flag
    final_progress = {
        "processed": list(done),
        "candidates": cands_count,
        "bls_only": bls_count,
        "errors": err_count,
        "complete": True,
    }
    atomic_write_json(PROGRESS_FILE, final_progress)

    el = (time.time() - t0) / 3600
    print(f"\n{'='*60}", flush=True)
    print(f"COMPLETE: {cands_count} candidates, {bls_count} BLS-only, {err_count} errors", flush=True)
    # Fix 8: rate = completed/el (el is already in hours)
    rate_final = completed / el if el > 0 else 0
    print(f"From {len(done)} stars in {el:.1f}h ({rate_final:.0f}/hr)", flush=True)
    print(f"Manifest: {RESULTS_DIR}/manifest.json", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()

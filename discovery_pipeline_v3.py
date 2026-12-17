#!/usr/bin/env python3
"""
Gooper-1 Discovery Pipeline v2 — Hybrid BLS+TLS
Stage 1: BLS pre-screen (fast, ~2s/star) → flag suspicious signals
Stage 2: TLS on BLS hits (thorough, ~20-60s/star) → confirm candidates
"""
import os, sys, time, json, pickle, warnings
import numpy as np, pandas as pd

from io import BytesIO
warnings.filterwarnings("ignore")

BLS_SDE_THRESHOLD = 5.0   # Low threshold to catch everything
TLS_SDE_THRESHOLD = 7.0   # Higher for confirmation
PERIOD_MIN, PERIOD_MAX = 0.5, 20.0
WOTAN_TIMEOUT = 20
S3_BUCKET, S3_MAX_SECTOR = "stpubdata", 83
RESULTS_FILE = "results/discovery_candidates_v3.csv"
PROGRESS_FILE = "results/discovery_progress_v3.json"

def tic_s3(tic):
    s=f'{tic:016d}'; return f'{s[0:4]}/{s[4:8]}/{s[8:12]}/{s[12:16]}'

def download_lc(tic_id):
    import boto3; from botocore import UNSIGNED; from botocore.config import Config; from astropy.io import fits
    s3=boto3.client('s3',config=Config(signature_version=UNSIGNED))
    path=tic_s3(tic_id); at,af=[],[]
    for sec in range(1,S3_MAX_SECTOR+1):
        pfx=f'tess/public/tid/s{sec:04d}/{path}/'
        try:
            r=s3.list_objects_v2(Bucket=S3_BUCKET,Prefix=pfx)
            for o in r.get('Contents',[]):
                if '_lc.fits' not in o['Key']: continue
                fr=s3.get_object(Bucket=S3_BUCKET,Key=o['Key'])
                with fits.open(BytesIO(fr['Body'].read()),memmap=False) as h:
                    d=h[1].data; q=d['QUALITY']; m=q==0
                    t,f=d['TIME'][m],d['PDCSAP_FLUX'][m]
                    g=np.isfinite(t)&np.isfinite(f)
                    if g.sum()>10: at.append(t[g]); af.append(f[g])
        except: pass
    if not at: return None,None,0
    t=np.concatenate(at); f=np.concatenate(af); o=np.argsort(t)
    return t[o],f[o],len(at)

def detrend(t,f):
    fn=f/np.nanmedian(f)
    try:
        from wotan import flatten
        flat,_=flatten(t,fn,window_length=0.5,method="biweight",return_trend=True)
        return flat
    except:
        from scipy.ndimage import median_filter
        if len(fn)>100: tr=median_filter(fn,size=min(201,len(fn)//3*2+1)); return fn/tr
        return fn

def run_bls(t, f):
    """Fast BLS pre-screen using astropy."""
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
    # Compute SDE-like metric
    mean_power = np.mean(result.power)
    std_power = np.std(result.power)
    sde = (best_power - mean_power) / std_power if std_power > 0 else 0
    return float(sde), float(best_period), float(best_power)

def run_tls(t, f, radius=0.3, mass=0.2):
    """Full TLS confirmation."""
    from transitleastsquares import transitleastsquares
    if len(t) > 30000:
        step = len(t) // 30000
        t, f = t[::step], f[::step]
    model = transitleastsquares(t, f)
    result = model.power(period_min=PERIOD_MIN, period_max=PERIOD_MAX,
        R_star=max(radius,0.1), M_star=max(mass,0.08),
        oversampling_factor=1, duration_grid_step=1.1, use_threads=1)
    return result

def process_star(args):
    tic_id, teff, radius, tmag = args
    try:
        # Download
        t, f, ns = download_lc(int(tic_id))
        if t is None or len(t) < 100:
            return {"tic_id": int(tic_id), "status": "no_data"}
        
        # Detrend
        ff = detrend(t, f)
        med, std = np.nanmedian(ff), np.nanstd(ff)
        good = np.abs(ff - med) < 5 * std
        tc, fc = t[good], ff[good]
        if len(tc) < 100:
            return {"tic_id": int(tic_id), "status": "few_pts"}
        
        # STAGE 1: BLS Pre-Screen (fast)
        bls_sde, bls_period, bls_power = run_bls(tc, fc)
        
        if bls_sde < BLS_SDE_THRESHOLD:
            return {"tic_id": int(tic_id), "status": "no_signal",
                    "bls_sde": bls_sde, "bls_period": bls_period, "n_sectors": ns}
        
        # STAGE 2: TLS Confirmation (thorough)
        mass = 0.5 * (radius / 0.4) ** 2
        tls_result = run_tls(tc, fc, radius=radius, mass=mass)
        
        if tls_result.SDE < TLS_SDE_THRESHOLD:
            return {"tic_id": int(tic_id), "status": "bls_only",
                    "bls_sde": bls_sde, "bls_period": bls_period,
                    "tls_sde": float(tls_result.SDE), "tls_period": float(tls_result.period),
                    "n_sectors": ns}
        
        # CANDIDATE — Both BLS and TLS agree!
        return {
            "tic_id": int(tic_id), "status": "CANDIDATE",
            "bls_sde": bls_sde, "bls_period": bls_period,
            "tls_sde": float(tls_result.SDE), "tls_period": float(tls_result.period),
            "tls_duration": float(tls_result.duration),
            "tls_depth": float(1 - tls_result.depth) if tls_result.depth else 0,
            "tls_t0": float(tls_result.T0),
            "n_transits": int(getattr(tls_result, 'distinct_transit_count', 0)),
            "odd_even": float(getattr(tls_result, 'odd_even_mismatch', 0)),
            "n_sectors": ns, "teff": float(teff),
            "stellar_radius": float(radius), "tmag": float(tmag),
        }
    except Exception as e:
        return {"tic_id": int(tic_id), "status": f"err:{str(e)[:40]}"}

def main():
    print(f"{'='*60}\n🔭 GOOPER-1 DISCOVERY v2 (Parallel BLS+TLS (6 workers))\n{'='*60}", flush=True)
    tgt = pd.read_csv("data/discovery_targets_with_lc.csv")
    print(f"Targets: {len(tgt)} | BLS threshold: {BLS_SDE_THRESHOLD} | TLS threshold: {TLS_SDE_THRESHOLD}", flush=True)
    
    # Resume
    done = set()
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            p = json.load(f)
            done = set(p.get("processed", []))
        print(f"Resume: {len(done)} done", flush=True)
    
    rem = tgt[~tgt["tic_id"].isin(done)]
    print(f"Remaining: {len(rem)}", flush=True)
    
    args = [(int(r["tic_id"]), float(r.get("Teff",3200)), float(r.get("rad",0.3)), float(r.get("Tmag",12)))
            for _, r in rem.iterrows()]
    
    cands, bls_only, nd, ns, err = [], [], 0, 0, 0
    t0 = time.time()
    
    for i, a in enumerate(args):
        r = process_star(a)
        done.add(int(a[0]))
        
        if r["status"] == "CANDIDATE":
            cands.append(r)
            print(f"  🪐 CANDIDATE TIC {r['tic_id']} BLS={r['bls_sde']:.1f} TLS={r['tls_sde']:.1f} P={r['tls_period']:.2f}d", flush=True)
        elif r["status"] == "bls_only":
            bls_only.append(r)
            print(f"  ⚡ BLS-only TIC {r['tic_id']} BLS={r['bls_sde']:.1f} TLS={r['tls_sde']:.1f}", flush=True)
        elif r["status"] == "no_data": nd += 1
        elif r["status"] == "no_signal": ns += 1
        else: err += 1
        
        tot = i + 1
        if tot % 25 == 0:
            el = time.time() - t0
            rate = tot / el * 3600
            eta = (len(args) - tot) / max(tot / el, 0.001) / 3600
            print(f"  [{time.strftime('%H:%M')}] {tot}/{len(args)} | cand={len(cands)} bls={len(bls_only)} nd={nd} ns={ns} | {rate:.0f}/hr ETA {eta:.1f}h", flush=True)
            
            with open(PROGRESS_FILE, "w") as f:
                json.dump({"processed": list(done), "candidates": len(cands), "bls_only": len(bls_only)}, f)
            if cands:
                pd.DataFrame(cands).to_csv(RESULTS_FILE, index=False)
    
    # Final save
    if cands: pd.DataFrame(cands).to_csv(RESULTS_FILE, index=False)
    if bls_only: pd.DataFrame(bls_only).to_csv("results/discovery_bls_only_v3.csv", index=False)
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"processed": list(done), "candidates": len(cands), "bls_only": len(bls_only), "complete": True}, f)
    
    el = (time.time() - t0) / 3600
    print(f"\n{'='*60}\nCOMPLETE: {len(cands)} candidates, {len(bls_only)} BLS-only from {len(done)} stars in {el:.1f}h\n{'='*60}", flush=True)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Injection-Recovery Test for Gooper-1 Pipeline v6."""
import os, sys, json, pickle, time, warnings, tempfile, subprocess
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

PERIOD_GRID = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
RADIUS_GRID = [1.0, 1.5, 2.0, 3.0]
STARS_PER_BIN = 10
PERIOD_MATCH_TOL = 0.05
MIN_TRANSITS_COVERED = 3
R_EARTH_RSUN = 0.00916
G_CGS = 6.674e-8; MSUN_CGS = 1.989e33; RSUN_CM = 6.957e10
RAW_DIR = "data/raw"
TARGET_FILE = "data/discovery_targets_bright_1050.csv"
RESULTS_FILE = "results/injection_recovery_v2.json"

def transit_duration_hours(P_days, Ms_solar=0.3, Rs_solar=0.3, b=0.5):
    P_sec = P_days * 86400
    a = (G_CGS * Ms_solar*MSUN_CGS * P_sec**2 / (4*np.pi**2))**(1/3)
    arg = Rs_solar*RSUN_CM / a * np.sqrt(1-b**2)
    if arg >= 1: return P_days*24*0.1
    return (P_sec/np.pi) * np.arcsin(arg) / 3600

def inject_transit(t, f, period, depth, dur_h, t0=None):
    if t0 is None: t0 = t[0] + np.random.uniform(0, period)
    fi = f.copy(); hd = dur_h/24/2; nc = 0
    for n in range(int((t[-1]-t0)/period)+2):
        tc = t0+n*period; m = np.abs(t-tc)<hd
        if np.sum(m)>=2: fi[m]*=(1-depth); nc+=1
    return fi, nc

def compute_noise(t, f):
    fn = f/np.nanmedian(f)
    from scipy.ndimage import median_filter
    if len(fn)>50:
        tr = median_filter(fn, size=min(51, len(fn)//5*2+1)); r = fn-tr
    else: r = fn-1.0
    return float(np.nanstd(r))

def select_stars(targets, n=STARS_PER_BIN):
    noises, valid = [], []
    for _, row in targets.iterrows():
        pkl = os.path.join(RAW_DIR, f"TIC{int(row['tic_id'])}.pkl")
        if not os.path.exists(pkl): continue
        try:
            d = pickle.load(open(pkl,"rb"))
            t,f = np.array(d["time"],dtype=float), np.array(d["flux"],dtype=float)
            g = np.isfinite(t)&np.isfinite(f)
            if g.sum()<200: continue
            noises.append(compute_noise(t[g],f[g])); valid.append(row)
        except: continue
    noises = np.array(noises)
    edges = np.percentile(noises, [0,33,67,100])
    sel, sn = [], []
    for i in range(3):
        mask = (noises>=edges[i])&(noises<edges[i+1]+1e-10)
        idx = np.where(mask)[0]
        if len(idx)==0: continue
        ch = np.random.choice(idx, min(n//3+1, len(idx)), replace=False)
        for c in ch: sel.append(valid[c]); sn.append(noises[c])
    return sel, sn

def run_injection(star, period, rp, noise_lvl="?"):
    tic = int(star["tic_id"]); rs = float(star.get("rad",0.3))
    if rs<=0 or rs>2: rs=0.3
    d = pickle.load(open(os.path.join(RAW_DIR,f"TIC{tic}.pkl"),"rb"))
    t,f = np.array(d["time"],dtype=float), np.array(d["flux"],dtype=float)
    g = np.isfinite(t)&np.isfinite(f); t,f = t[g],f[g]
    depth = (rp*R_EARTH_RSUN/rs)**2
    ms = (rs/0.9)**(1/0.8)  # main-sequence M-R
    dur = transit_duration_hours(period, ms, rs)
    fi, ntr = inject_transit(t, f, period, depth, dur)
    if ntr < MIN_TRANSITS_COVERED:
        return {"tic_id":tic,"injected_period":period,"injected_rp":rp,"injected_depth_ppm":round(depth*1e6,1),
                "n_transits_covered":ntr,"status":"insufficient_transits","recovered":False,"noise_level":noise_lvl}
    tmp = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
    pickle.dump({"time":t,"flux":fi,"n_sectors":d.get("n_sectors",1)}, tmp); tmp.close()
    try:
        res = subprocess.run([sys.executable,"scripts/star_worker_v8.py",tmp.name,str(tic)],
            capture_output=True, text=True, timeout=600, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        os.unlink(tmp.name)
        r = {}
        for line in reversed(res.stdout.strip().split("\n")):
            if line.strip().startswith("{"): r=json.loads(line.strip()); break
        rec, rtype = False, "not_found"
        if r.get("status")=="CANDIDATE":
            dp = r.get("tls_period",0)
            if dp>0 and abs(dp-period)/period<PERIOD_MATCH_TOL: rec,rtype=True,"direct"
            elif dp>0 and abs(dp-period/2)/(period/2)<PERIOD_MATCH_TOL: rec,rtype=True,"half"
            elif dp>0 and abs(dp-period*2)/(period*2)<PERIOD_MATCH_TOL: rec,rtype=True,"double"
            elif dp>0 and abs(dp-period*3)/(period*3)<PERIOD_MATCH_TOL: rec,rtype=True,"triple"
            elif dp>0 and period/3>0.1 and abs(dp-period/3)/(period/3)<PERIOD_MATCH_TOL: rec,rtype=True,"third"
        return {"tic_id":tic,"injected_period":period,"injected_rp":rp,"injected_depth_ppm":round(depth*1e6,1),
                "duration_hours":round(dur,2),"n_transits_covered":ntr,"detected_status":r.get("status"),
                "detected_period":r.get("tls_period",0),"detected_sde":r.get("tls_sde",0),
                "detected_flags":r.get("flags",[]),"recovered":rec,"recovery_type":rtype,
                "noise_level":noise_lvl,"rs_solar":rs}
    except subprocess.TimeoutExpired:
        os.unlink(tmp.name)
        return {"tic_id":tic,"injected_period":period,"injected_rp":rp,"status":"timeout","recovered":False,"noise_level":noise_lvl}
    except Exception as e:
        if os.path.exists(tmp.name): os.unlink(tmp.name)
        return {"tic_id":tic,"injected_period":period,"injected_rp":rp,"status":f"error:{str(e)[:80]}","recovered":False,"noise_level":noise_lvl}

def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    PARALLELISM = 8
    print("="*60); print("Gooper-1 Injection-Recovery v2 (PARALLEL)"); print("="*60)
    targets = pd.read_csv(TARGET_FILE); print(f"Targets: {len(targets)}")
    stars, noises = select_stars(targets); print(f"Selected: {len(stars)} stars, parallelism={PARALLELISM}")
    if not stars: print("ERROR: No valid stars!"); sys.exit(1)
    jobs = []
    for period in PERIOD_GRID:
        for rp in RADIUS_GRID:
            idx = np.random.choice(len(stars), min(STARS_PER_BIN, len(stars)), replace=False)
            for i in idx:
                n = noises[i]
                nb = "low" if n < np.percentile(noises, 33) else ("high" if n > np.percentile(noises, 67) else "med")
                jobs.append((stars[i], period, rp, nb))
    total = len(jobs)
    print(f"Total jobs: {total}, ~{total/PARALLELISM*10/60:.0f}min estimated", flush=True)
    results = []; done = 0; start = time.time()
    with ProcessPoolExecutor(max_workers=PARALLELISM) as executor:
        futures = {executor.submit(run_injection, s, p, r, nb): (p, r) for s, p, r, nb in jobs}
        for future in as_completed(futures):
            p_inj, rp_inj = futures[future]
            try:
                r = future.result()
            except Exception as e:
                r = {"injected_period": p_inj, "injected_rp": rp_inj, "status": f"error:{e}", "recovered": False, "tic_id": "?"}
            results.append(r); done += 1
            el = time.time() - start
            rate = done / el if el > 0 else 0
            eta = (total - done) / rate if rate > 0 else 0
            ch = "Y" if r.get("recovered") else "N"
            print(f"  [{done}/{total}] {ch} P={p_inj:.1f}d Rp={rp_inj:.1f}Re TIC{r.get('tic_id','?')} -> {r.get('detected_status','?')} ({r.get('injected_depth_ppm',0):.0f}ppm {r.get('n_transits_covered',0)}tr) [{rate*3600:.0f}/hr ETA{eta/60:.0f}m]", flush=True)
    el = time.time() - start
    rec = sum(1 for r in results if r.get("recovered"))
    val = sum(1 for r in results if r.get("status") != "insufficient_transits")
    print(f"\n{'='*60}")
    print(f"DONE {el/60:.1f}min | {rec}/{val} recovered ({100*rec/max(val,1):.1f}%)")
    print(f"\nRecovery (Rp x P):")
    print(f"{'Rp/P':>8}", end="")
    for p in PERIOD_GRID: print(f" {p:>5.1f}d", end="")
    print()
    for rp in RADIUS_GRID:
        print(f" {rp:.1f}Re ", end="")
        for p in PERIOD_GRID:
            br = [r for r in results if r["injected_period"]==p and r["injected_rp"]==rp and r.get("status")!="insufficient_transits"]
            if br: print(f" {sum(1 for r in br if r['recovered']):>2}/{len(br):<2}", end="")
            else: print(f"  -/- ", end="")
        print()
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump({"config": {"periods": PERIOD_GRID, "radii": RADIUS_GRID, "stars_per_bin": STARS_PER_BIN, "parallelism": PARALLELISM},
                    "summary": {"total": len(results), "valid": val, "recovered": rec, "rate": rec/max(val,1)},
                    "results": results}, f, indent=2)
    print(f"Saved: {RESULTS_FILE}")

if __name__ == "__main__": main()

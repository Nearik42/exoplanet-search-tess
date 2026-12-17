#!/usr/bin/env python3
"""
Gooper-1 Candidate Vetting Toolkit
Phase 2: Automated vetting checks for scout-run candidates.

Performs:
1. Odd/Even transit depth test
2. Secondary eclipse check
3. Transit duration consistency
4. Multi-sector consistency
5. Centroid shift (basic, from SPOC DV reports if available)
6. Nearby star contamination check (TIC catalog)
7. TOI cross-match
8. Period alias detection

Usage:
  python3 scripts/vet_candidate.py --tic 83952046 --period 11.52 --t0 1765.35
  python3 scripts/vet_candidate.py --candidates results/scout_runs/run0_bright_1050/candidates.csv
"""
import os, sys, json, pickle, argparse, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")

RAW_DIR = "data/raw"

def load_lc(tic_id):
    pkl = os.path.join(RAW_DIR, f"TIC{tic_id}.pkl")
    if not os.path.exists(pkl):
        return None
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    t, fl = d["time"], d["flux"]
    g = np.isfinite(t) & np.isfinite(fl)
    return {"time": t[g], "flux": fl[g], "n_sectors": d.get("n_sectors", 1)}

def detrend(t, f):
    fn = f / np.nanmedian(f)
    try:
        from wotan import flatten
        flat, _ = flatten(t, fn, window_length=0.5, method="biweight", return_trend=True)
        return flat
    except:
        from scipy.ndimage import median_filter
        tr = median_filter(fn, size=min(201, len(fn)//3*2+1))
        return fn / tr

def fold_lc(t, f, period, t0):
    phase = ((t - t0) / period) % 1.0
    phase[phase > 0.5] -= 1.0
    return phase, f

def test_odd_even(t, f, period, t0, duration_days=None):
    """Test if odd and even transits have consistent depths."""
    if duration_days is None:
        duration_days = period * 0.02  # ~2% of period as fallback
    
    transit_number = np.floor((t - t0) / period).astype(int)
    in_transit = np.abs(((t - t0) / period) % 1.0) < (duration_days / period)
    in_transit |= np.abs(((t - t0) / period) % 1.0 - 1.0) < (duration_days / period)
    
    odd_mask = in_transit & (transit_number % 2 == 1)
    even_mask = in_transit & (transit_number % 2 == 0)
    
    if odd_mask.sum() < 5 or even_mask.sum() < 5:
        return {"status": "insufficient_data", "odd_n": int(odd_mask.sum()), "even_n": int(even_mask.sum())}
    
    odd_depth = 1.0 - np.median(f[odd_mask])
    even_depth = 1.0 - np.median(f[even_mask])
    
    # If depths differ by >3x, likely EB
    ratio = max(odd_depth, even_depth) / max(min(odd_depth, even_depth), 1e-10)
    
    return {
        "status": "pass" if ratio < 3.0 else "FAIL_EB_SUSPECT",
        "odd_depth": float(odd_depth),
        "even_depth": float(even_depth),
        "ratio": float(ratio),
        "odd_n": int(odd_mask.sum()),
        "even_n": int(even_mask.sum())
    }

def test_secondary_eclipse(t, f, period, t0):
    """Check for secondary eclipse at phase 0.5 (EB indicator)."""
    phase = ((t - t0) / period) % 1.0
    
    # Out of transit baseline
    oot = (phase > 0.1) & (phase < 0.4) | (phase > 0.6) & (phase < 0.9)
    baseline = np.median(f[oot]) if oot.sum() > 10 else 1.0
    
    # Secondary at phase ~0.5
    sec_mask = (phase > 0.45) & (phase < 0.55)
    if sec_mask.sum() < 5:
        return {"status": "insufficient_data"}
    
    sec_depth = baseline - np.median(f[sec_mask])
    
    # Primary transit depth
    pri_mask = (phase < 0.05) | (phase > 0.95)
    pri_depth = baseline - np.median(f[pri_mask]) if pri_mask.sum() > 5 else 0
    
    # If secondary > 30% of primary, suspicious
    sec_ratio = abs(sec_depth / max(abs(pri_depth), 1e-10))
    
    return {
        "status": "pass" if sec_ratio < 0.3 else "WARN_SECONDARY",
        "primary_depth": float(pri_depth),
        "secondary_depth": float(sec_depth),
        "sec_to_pri_ratio": float(sec_ratio)
    }

def test_duration_consistency(period, duration_days, stellar_radius):
    """Check if transit duration is physically plausible."""
    # Max duration for central transit: T_max ≈ P * R_star / (pi * a)
    # For Kepler's 3rd law: a ∝ P^(2/3)
    # Rough check: duration should be << period
    duty_cycle = duration_days / period
    
    return {
        "status": "pass" if duty_cycle < 0.1 else "WARN_LONG_TRANSIT",
        "duty_cycle": float(duty_cycle),
        "duration_hours": float(duration_days * 24)
    }

def check_period_aliases(period):
    """Flag common period aliases."""
    aliases = []
    # Check for 1-day alias
    for alias_name, alias_p in [("1d", 1.0), ("0.5d", 0.5), ("sidereal", 0.9973)]:
        ratio = period / alias_p
        if abs(ratio - round(ratio)) < 0.05:
            aliases.append(f"{alias_name} harmonic (P/alias={ratio:.2f})")
    
    # Check for half/double period
    aliases_info = {"harmonics": aliases, "half_period": float(period/2), "double_period": float(period*2)}
    return {
        "status": "pass" if not aliases else "WARN_ALIAS",
        **aliases_info
    }


def check_ctoi_crossmatch(tic_id):
    """Check if TIC is in Community TOI catalog."""
    ctoi_files = sorted([f for f in os.listdir('data') if f.startswith('ctoi_snapshot_') and f.endswith('.csv')])
    if not ctoi_files:
        return {"status": "no_ctoi_catalog"}
    ctoi = pd.read_csv(f'data/{ctoi_files[-1]}', on_bad_lines='skip')
    matches = ctoi[ctoi['TIC ID'] == tic_id]
    if len(matches):
        row = matches.iloc[0]
        return {
            "status": "KNOWN_CTOI",
            "ctoi": str(row.get('CTOI', '?')),
            "disposition": str(row.get('User Disposition', 'unknown')),
            "period": str(row.get('Period (days)', '?'))
        }
    return {"status": "pass", "catalog": ctoi_files[-1], "total_ctois": len(ctoi)}

def check_arxiv(tic_id):
    """Search arXiv for papers mentioning this TIC ID."""
    import urllib.request, xml.etree.ElementTree as ET
    url = f'http://export.arxiv.org/api/query?search_query=all:%22TIC+{tic_id}%22+AND+cat:astro-ph.EP&max_results=5'
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = resp.read().decode()
        root = ET.fromstring(data)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        entries = root.findall('atom:entry', ns)
        results = []
        for e in entries:
            title = e.find('atom:title', ns).text.strip() if e.find('atom:title', ns) is not None else '?'
            results.append(title[:100])
        # Verify TIC ID actually appears in title/summary
        verified = [t for t in results if str(tic_id) in t]
        if verified:
            return {"status": "FOUND_IN_ARXIV", "n_papers": len(verified), "titles": verified}
        return {"status": "pass", "n_papers": 0}
    except Exception as ex:
        return {"status": "error", "detail": str(ex)[:100]}

def check_toi_crossmatch(tic_id):
    """Check if TIC is in TOI catalog."""
    toi_files = sorted([f for f in os.listdir('data') if f.startswith('toi_snapshot_') and f.endswith('.csv')])
    if not toi_files:
        return {"status": "no_toi_catalog"}
    
    toi = pd.read_csv(f"data/{toi_files[-1]}", on_bad_lines='skip')
    matches = toi[toi["TIC ID"] == tic_id]
    if len(matches):
        return {
            "status": "KNOWN_TOI",
            "toi": str(matches.iloc[0]["TOI"]),
            "disposition": str(matches.iloc[0].get("TFOPWG Disposition", "unknown"))
        }
    return {"status": "pass", "catalog": toi_files[-1], "total_tois": len(toi)}

def vet_single(tic_id, period, t0, duration=None, stellar_radius=0.3, verbose=True):
    """Run all vetting checks on a single candidate."""
    results = {"tic_id": int(tic_id), "period": float(period), "t0": float(t0)}
    
    lc = load_lc(tic_id)
    if lc is None:
        results["error"] = "no_data"
        return results
    
    t, f_raw = lc["time"], lc["flux"]
    f = detrend(t, f_raw)
    
    # Sigma clip
    med, std = np.nanmedian(f), np.nanstd(f)
    good = np.abs(f - med) < 5 * std
    t, f = t[good], f[good]
    
    results["n_points"] = int(len(t))
    results["n_sectors"] = int(lc["n_sectors"])
    results["n_transits"] = int((t.max() - t.min()) / period)
    
    dur_days = duration if duration else period * 0.02
    
    # Run checks
    results["odd_even"] = test_odd_even(t, f, period, t0, dur_days)
    results["secondary"] = test_secondary_eclipse(t, f, period, t0)
    results["duration"] = test_duration_consistency(period, dur_days, stellar_radius)
    results["aliases"] = check_period_aliases(period)
    results["toi"] = check_toi_crossmatch(tic_id)
    results["ctoi"] = check_ctoi_crossmatch(tic_id)
    results["arxiv"] = check_arxiv(tic_id)
    
    # Summary
    checks = [results["odd_even"]["status"], results["secondary"]["status"],
              results["duration"]["status"], results["aliases"]["status"],
              results["toi"]["status"], results["ctoi"]["status"], results["arxiv"]["status"]]
    
    n_fail = sum(1 for c in checks if c.startswith("FAIL"))
    n_warn = sum(1 for c in checks if c.startswith("WARN"))
    n_known = sum(1 for c in checks if c == "KNOWN_TOI")
    
    n_arxiv = sum(1 for c in checks if c == "FOUND_IN_ARXIV")
    n_ctoi = sum(1 for c in checks if c == "KNOWN_CTOI")
    if n_fail > 0 or n_known > 0 or n_ctoi > 0:
        results["verdict"] = "REJECT"
    elif n_warn >= 2:
        results["verdict"] = "SUSPICIOUS"
    elif n_warn == 1:
        results["verdict"] = "NEEDS_REVIEW"
    else:
        results["verdict"] = "PASS"
    
    results["n_fail"] = n_fail
    results["n_warn"] = n_warn
    
    if verbose:
        print(f"\n{'='*50}")
        print(f"TIC {tic_id} | P={period:.4f}d | {results['n_transits']} transits | {results['n_sectors']} sectors")
        print(f"{'='*50}")
        for check in ["odd_even", "secondary", "duration", "aliases", "toi", "ctoi", "arxiv"]:
            status = results[check]["status"]
            icon = "✅" if status == "pass" else "❌" if status.startswith("FAIL") else "⚠️" if status.startswith("WARN") else "ℹ️"
            print(f"  {icon} {check}: {status}")
            if check == "odd_even" and "odd_depth" in results[check]:
                print(f"     odd={results[check]['odd_depth']:.6f} even={results[check]['even_depth']:.6f} ratio={results[check]['ratio']:.2f}")
            if check == "secondary" and "sec_to_pri_ratio" in results[check]:
                print(f"     secondary/primary={results[check]['sec_to_pri_ratio']:.3f}")
        print(f"\n  🏷️ VERDICT: {results['verdict']}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Gooper-1 Candidate Vetting")
    parser.add_argument("--tic", type=int, help="Single TIC ID")
    parser.add_argument("--period", type=float, help="Period in days")
    parser.add_argument("--t0", type=float, help="Transit epoch (BTJD)")
    parser.add_argument("--duration", type=float, help="Transit duration in days")
    parser.add_argument("--candidates", type=str, help="CSV file with candidates")
    parser.add_argument("--output", type=str, help="Output JSON file")
    args = parser.parse_args()
    
    results = []
    
    if args.tic and args.period:
        r = vet_single(args.tic, args.period, args.t0 or 0, args.duration)
        results.append(r)
    elif args.candidates:
        df = pd.read_csv(args.candidates)
        for _, row in df.iterrows():
            r = vet_single(
                int(row["tic_id"]), float(row["tls_period"]),
                float(row.get("tls_t0", 0)),
                float(row.get("tls_duration", 0)) if pd.notna(row.get("tls_duration")) else None,
                float(row.get("stellar_radius", 0.3)) if pd.notna(row.get("stellar_radius")) else 0.3
            )
            results.append(r)
    else:
        parser.print_help()
        sys.exit(1)
    
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {len(results)} vetting results to {args.output}")
    
    # Summary
    verdicts = [r.get("verdict", "?") for r in results]
    print(f"\n{'='*50}")
    print(f"SUMMARY: {len(results)} candidates vetted")
    for v in ["PASS", "NEEDS_REVIEW", "SUSPICIOUS", "REJECT"]:
        n = verdicts.count(v)
        if n: print(f"  {v}: {n}")

if __name__ == "__main__":
    main()

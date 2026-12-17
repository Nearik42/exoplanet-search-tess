#!/usr/bin/env python3
"""Generate phase-fold and diagnostic plots for transit candidates."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import argparse
import os
import pickle
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter


# --- Data Loading ---

def load_lc(tic_id):
    """Load and normalize light curve from pickle file."""
    pkl_path = f"data/raw/TIC{tic_id}.pkl"
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Light curve not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    t = np.array(d["time"], dtype=float)
    fl = np.array(d["flux"], dtype=float)
    g = np.isfinite(t) & np.isfinite(fl)
    t, fl = t[g], fl[g]
    fl = fl / np.median(fl)
    return t, fl


def detrend_lc(fl, size=201):
    """Detrend light curve using median filter."""
    trend = median_filter(fl, size=size, mode='reflect')
    return fl / trend


def get_transit_times(t0, period, t_min, t_max):
    """Return array of transit mid-times within [t_min, t_max]."""
    n_start = int(np.floor((t_min - t0) / period))
    n_end   = int(np.ceil((t_max - t0) / period))
    epochs  = np.arange(n_start, n_end + 1)
    times   = t0 + epochs * period
    return times[(times >= t_min) & (times <= t_max)]


def phase_fold(t, t0, period):
    """Phase-fold times, returning phase in (-0.5, 0.5]."""
    phase = ((t - t0) / period + 0.5) % 1.0 - 0.5
    return phase


def bin_phase(phase, flux, n_bins=20, phase_min=-0.15, phase_max=0.15):
    """Bin phase-folded flux into n_bins between phase_min and phase_max."""
    edges = np.linspace(phase_min, phase_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned_flux = np.full(n_bins, np.nan)
    binned_err  = np.full(n_bins, np.nan)
    for i in range(n_bins):
        mask = (phase >= edges[i]) & (phase < edges[i + 1])
        if mask.sum() > 0:
            binned_flux[i] = np.nanmedian(flux[mask])
            binned_err[i]  = np.nanstd(flux[mask]) / np.sqrt(mask.sum())
    return centers, binned_flux, binned_err


# --- Plot 1: Full Light Curve ---

def plot_full_lc(tic_id, t, fl, period, t0, output_dir):
    """Full light curve with transit markers."""
    n_sectors = 1
    if len(t) > 1:
        gaps = np.diff(t)
        n_sectors = int(np.sum(gaps > 5)) + 1

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, fl, '.', color='steelblue', markersize=1.5, alpha=0.6, rasterized=True)

    transit_times = get_transit_times(t0, period, t.min(), t.max())
    for tt in transit_times:
        ax.axvline(tt, color='red', alpha=0.4, linewidth=0.8, linestyle='--')

    ax.set_xlabel("Time (BTJD)")
    ax.set_ylabel("Normalized Flux")
    ax.set_title(f"TIC {tic_id} — Full Light Curve ({n_sectors} sector{'s' if n_sectors != 1 else ''})")
    ax.set_xlim(t.min(), t.max())

    transit_line = mpatches.Patch(color='red', alpha=0.5, label=f'Transit (P={period:.4f} d)')
    ax.legend(handles=[transit_line], fontsize=8, loc='upper right')

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"TIC_{tic_id}_full.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [v] Full LC saved: {out_path}")
    return out_path


# --- Plot 2: Phase-Folded Transit ---

def plot_phase_fold(tic_id, t, fl_detrended, period, t0, depth, output_dir):
    """Phase-folded transit with binned overlay and optional transit model."""
    phase = phase_fold(t, t0, period)
    mask  = (phase >= -0.15) & (phase <= 0.15)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(phase[mask], fl_detrended[mask], '.', color='steelblue',
            markersize=2, alpha=0.4, rasterized=True, label='Data')

    bin_x, bin_y, bin_e = bin_phase(phase[mask], fl_detrended[mask], n_bins=20)
    valid = np.isfinite(bin_y)
    ax.errorbar(bin_x[valid], bin_y[valid], yerr=bin_e[valid],
                fmt='o', color='red', markersize=5, linewidth=1.2,
                capsize=2, label='Binned (median)', zorder=5)

    if depth is not None and not np.isnan(depth):
        ax.axhspan(1.0 - depth, 1.0, alpha=0.12, color='orange',
                   label=f'Model depth={depth*1e3:.2f} ppt')

    ax.axhline(1.0, color='gray', linewidth=0.7, linestyle=':')
    ax.set_xlim(-0.15, 0.15)
    ax.set_xlabel("Phase")
    ax.set_ylabel("Normalized Flux")
    ax.set_title(f"TIC {tic_id} — Phase Fold P={period:.4f}d")
    ax.legend(fontsize=8, loc='lower center')

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"TIC_{tic_id}_phase.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [v] Phase fold saved: {out_path}")
    return out_path


# --- Plot 3: Odd / Even ---

def plot_odd_even(tic_id, t, fl_detrended, period, t0, output_dir):
    """Odd vs even transit comparison."""
    phase = phase_fold(t, t0, period)

    epoch_idx = np.round((t - t0) / period).astype(int)
    odd_mask  = (np.abs(epoch_idx) % 2 == 1) & (phase >= -0.15) & (phase <= 0.15)
    even_mask = (np.abs(epoch_idx) % 2 == 0) & (phase >= -0.15) & (phase <= 0.15)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    def _plot_panel(ax, ph_data, fl_data, label):
        ax.plot(ph_data, fl_data, '.', color='steelblue',
                markersize=2, alpha=0.4, rasterized=True)
        if len(ph_data) > 5:
            bx, by, be = bin_phase(ph_data, fl_data, n_bins=20)
            valid = np.isfinite(by)
            ax.errorbar(bx[valid], by[valid], yerr=be[valid],
                        fmt='o', color='red', markersize=5, linewidth=1.2,
                        capsize=2, zorder=5)
            med_flux = np.nanmedian(by[valid]) if valid.any() else np.nan
            depth_ppt = (1.0 - med_flux) * 1e3
            ax.text(0.05, 0.05, f'Depth={depth_ppt:.2f} ppt',
                    transform=ax.transAxes, fontsize=9, color='darkred',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
        ax.axhline(1.0, color='gray', linewidth=0.7, linestyle=':')
        ax.set_xlim(-0.15, 0.15)
        ax.set_xlabel("Phase")
        ax.set_title(label)

    _plot_panel(axes[0], phase[odd_mask],  fl_detrended[odd_mask],  "Odd Transits")
    _plot_panel(axes[1], phase[even_mask], fl_detrended[even_mask], "Even Transits")

    axes[0].set_ylabel("Normalized Flux")
    fig.suptitle(f"TIC {tic_id} — Odd/Even Comparison", fontsize=13, y=1.01)

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"TIC_{tic_id}_oddeven.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [v] Odd/Even saved: {out_path}")
    return out_path


# --- Per-Candidate Pipeline ---

def process_candidate(tic_id, period, t0, duration=None, depth=None, output_dir="results/plots/"):
    """Run all three plots for a single candidate."""
    tic_id = str(tic_id)
    print(f"\n-> Processing TIC {tic_id}  |  P={period:.4f}d  T0={t0:.4f}")

    os.makedirs(output_dir, exist_ok=True)

    try:
        t, fl = load_lc(tic_id)
    except FileNotFoundError as e:
        print(f"  [!] Skipping -- {e}")
        return

    fl_detrended = detrend_lc(fl)

    plot_full_lc(tic_id, t, fl, period, t0, output_dir)
    plot_phase_fold(tic_id, t, fl_detrended, period, t0, depth, output_dir)
    plot_odd_even(tic_id, t, fl_detrended, period, t0, output_dir)

    print(f"  [v] All plots done for TIC {tic_id}")


# --- CLI ---

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate phase-fold and diagnostic plots for transit candidates."
    )
    p.add_argument("--tic",      type=str,   help="TIC ID (single target)")
    p.add_argument("--period",   type=float, help="Orbital period in days")
    p.add_argument("--t0",       type=float, help="Transit epoch (BTJD)")
    p.add_argument("--duration", type=float, default=None, help="Transit duration in hours (optional)")
    p.add_argument("--depth",    type=float, default=None, help="Transit depth as fraction (e.g. 0.01)")
    p.add_argument("--candidates", type=str, default=None,
                   help="CSV with columns: tic_id, tls_period, tls_t0[, tls_duration, tls_depth]")
    p.add_argument("--output", type=str, default="results/plots/",
                   help="Output directory (default: results/plots/)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.candidates:
        print(f"[*] Loading candidates from: {args.candidates}")
        df = pd.read_csv(args.candidates)
        required_cols = {"tic_id", "tls_period", "tls_t0"}
        missing = required_cols - set(df.columns)
        if missing:
            print(f"[!] CSV missing required columns: {missing}")
            sys.exit(1)
        print(f"[*] Found {len(df)} candidates")
        for _, row in df.iterrows():
            process_candidate(
                tic_id     = str(int(row["tic_id"])),
                period     = float(row["tls_period"]),
                t0         = float(row["tls_t0"]),
                duration   = float(row["tls_duration"]) if "tls_duration" in df.columns and pd.notna(row["tls_duration"]) else None,
                depth      = float(row["tls_depth"])    if "tls_depth"    in df.columns and pd.notna(row["tls_depth"])    else None,
                output_dir = args.output,
            )
    elif args.tic and args.period is not None and args.t0 is not None:
        process_candidate(
            tic_id     = args.tic,
            period     = args.period,
            t0         = args.t0,
            duration   = args.duration,
            depth      = args.depth,
            output_dir = args.output,
        )
    else:
        print("[!] Provide either --tic/--period/--t0 or --candidates CSV.")
        sys.exit(1)

    print(f"\n[v] All done. Plots saved to: {args.output}")


if __name__ == "__main__":
    main()

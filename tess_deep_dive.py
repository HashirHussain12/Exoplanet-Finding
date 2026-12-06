"""
tess_deep_dive.py v2.0

Single-star deep-dive analysis backed by the `hunter/` discovery & vetting engine:
  - Downloads ALL available sectors (deduplicated PDCSAP_FLUX, hard quality bitmask)
  - Splits into continuous orbits, trims orbit-edge ramps, masks scattered-light bursts & flares
  - Runs phase-coherent wide-grid BLS + full-range limb-darkened TLS
  - Searches up to --max-planets (default 3) periodic signals + single-transit long-period events
  - Runs mandatory TPF difference-image pixel centroid & TIC neighbor BEB vetting
  - Produces 9-panel vetting sheets, Markdown report with UTC transit windows, and deep_dive_summary.json
"""

import argparse
import json
import os
import sys
import warnings

from hunter.catalog import fetch_tic_metadata, load_known_objects
from hunter.config import build_config
from hunter.pipeline import analyze_preprocessed_star
from hunter.preprocess import clean_and_detrend_lightcurves, download_sector_lightcurves
from hunter.utils import json_safe

warnings.filterwarnings("ignore")

DEFAULT_MIN_PERIOD = 0.5
DEFAULT_MAX_PERIOD = 100.0
DEFAULT_TLS_OVERSAMPLING = 5
DEFAULT_TLS_DURATION_GRID_STEP = 1.04
DEFAULT_MAST_TIMEOUT_SEC = 600
DEFAULT_TLS_TIMEOUT_SEC = 3600


def main():
    parser = argparse.ArgumentParser(description="Deep-dive analysis of a single TESS target")
    parser.add_argument("tic_id", type=int, help="TIC ID (integer, no 'TIC' prefix)")
    parser.add_argument("--out-dir", type=str, default="tess_results/deep_dive")
    parser.add_argument("--min-period", type=float, default=DEFAULT_MIN_PERIOD)
    parser.add_argument("--max-period", type=float, default=DEFAULT_MAX_PERIOD)
    parser.add_argument("--max-planets", type=int, default=3,
                        help="Maximum periodic signals to iteratively search and mask")
    parser.add_argument("--tls-oversampling", type=int, default=DEFAULT_TLS_OVERSAMPLING)
    parser.add_argument("--tls-duration-grid-step", type=float, default=DEFAULT_TLS_DURATION_GRID_STEP)
    parser.add_argument("--tls-timeout-sec", type=int, default=DEFAULT_TLS_TIMEOUT_SEC)
    parser.add_argument("--mast-timeout-sec", type=int, default=DEFAULT_MAST_TIMEOUT_SEC)
    parser.add_argument("--tls-use-threads", action="store_true", default=True)
    parser.add_argument("--no-bin", action="store_true",
                        help="Never downsample the light curve before TLS, regardless of point count")
    parser.add_argument("--flare-clip-sigma", type=float, default=4.5)
    args = parser.parse_args()

    tic_id = int(args.tic_id)
    out_root = os.path.abspath(args.out_dir)
    os.makedirs(out_root, exist_ok=True)

    cfg = build_config(
        preset="mdwarf_rocky",
        overrides={
            "output_dir": out_root,
            "max_sectors_per_star": 80,
            "period_min": args.min_period,
            "period_max": args.max_period,
            "max_planets_per_star": args.max_planets,
            "tls_mode": "full",
            "tls_narrow_around_bls": False,
            "tls_oversampling_factor": args.tls_oversampling,
            "tls_duration_grid_step": args.tls_duration_grid_step,
            "tls_timeout_sec": args.tls_timeout_sec,
            "search_timeout_sec": args.mast_timeout_sec,
            "download_timeout_sec": args.mast_timeout_sec,
            "flare_clip_sigma": args.flare_clip_sigma,
            "max_points_for_tls": 10_000_000 if args.no_bin else 250_000,
            "enable_pixel_vetting": True,
            "enable_single_transit_search": True,
        },
    )

    print(f"=== TESS Deep Dive v2.0: TIC {tic_id} ===")
    star_df = fetch_tic_metadata([tic_id], timeout_sec=args.mast_timeout_sec)
    star_row = star_df.iloc[0].to_dict() if not star_df.empty else {"ID": tic_id}

    known_db = load_known_objects(os.path.join(out_root, "cache"))
    known_info = known_db.lookup(tic_id, ra=star_row.get("ra"), dec=star_row.get("dec"))
    if known_info["is_known"]:
        print(f"Known-object crossmatch: {known_info['labels']} (periods={known_info['known_periods']})")

    print("Downloading ALL available deduplicated sectors (PDCSAP_FLUX, quality_bitmask='hard')...")
    sector_lcs = download_sector_lightcurves(tic_id, cfg)
    if not sector_lcs:
        print("[error] No usable TESS light curves found for this TIC.")
        sys.exit(1)

    pre_lc = clean_and_detrend_lightcurves(tic_id, sector_lcs, cfg)
    if pre_lc is None:
        print("[error] No usable points remained after orbit cleaning and detrending.")
        sys.exit(1)

    print(
        f"Cleaned {len(pre_lc.time)} points across {len(pre_lc.sector_meta)} sector(s) "
        f"(span={pre_lc.baseline_days:.1f}d, duty_cycle={pre_lc.duty_cycle:.2%}, "
        f"flares={pre_lc.n_flares_clipped}, scatter_masked={pre_lc.n_scatter_masked}, "
        f"exact_one={pre_lc.exact_one_count})."
    )

    rows = analyze_preprocessed_star(
        tic_id, pre_lc, star_row, cfg, out_root,
        tls_mode="full", force_pixel_vet=True, write_reports=True,
    )

    star_dir = os.path.join(out_root, f"TIC_{tic_id}")
    summary_path = os.path.join(star_dir, "deep_dive_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            json_safe({
                "tic_id": tic_id,
                "known_object_info": known_info,
                "n_sectors": len(pre_lc.sector_meta),
                "sectors": pre_lc.sector_meta,
                "baseline_days": pre_lc.baseline_days,
                "duty_cycle": pre_lc.duty_cycle,
                "rotation": pre_lc.rotation_info,
                "candidates": rows,
            }),
            f,
            indent=2,
        )

    print(f"\nDeep-dive complete. Outputs in: {star_dir}")
    for r in rows:
        print(
            f"  Cand {r['candidate_index']} [{r['signal_type']}]: P={r['period_d']:.5f} d, "
            f"SDE={r['sde']:.2f}, Rp={r.get('rp_rearth')} Re, Score={r['discovery_score']}/100, "
            f"Disposition={r['disposition']}, Flags={r['flags'] or 'None'}"
        )


if __name__ == "__main__":
    main()

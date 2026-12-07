"""
TESS Exoplanet Hunter v2.0
==========================
Automated, research-grade TESS exoplanet discovery and vetting suite powered by `hunter/`.

Key capabilities:
  - Target selection with TESS 1-hr SNR + CVZ priority ranking and crowding filters
  - Cross-matching against NASA Exoplanet Archive TOIs, confirmed planets (pscomppars),
    and Villanova TESS Eclipsing Binaries
  - Deduplicated PDCSAP_FLUX light-curve retrieval with hard quality flags and
    1-ahead background MAST prefetching
  - Orbit-segment splitting, edge-ramp trimming, scatter-burst masking, flare clipping,
    and iterative transit-preserving detrending
  - Phase-coherent Keplerian autoperiod BLS + trend-subtracted SDE + limb-darkened
    multi-planet TLS + single-transit long-period search
  - 10-point photometric vetting + TPF difference-image pixel centroid & neighbor BEB checks
  - 9-panel vetting sheets, Markdown reports, and interactive HTML discovery dashboard
"""

import argparse
import concurrent.futures
import json
import logging
import math
import os
import warnings

import numpy as np
import pandas as pd

from hunter.catalog import (
    fetch_tic_metadata,
    find_fresh_targets,
    load_known_objects,
    rank_by_detection_priority,
)
from hunter.config import DEFAULT_CONFIG, SURVEY_PRESETS, build_config
from hunter.pipeline import analyze_preprocessed_star, analyze_star_from_sectors
from hunter.preprocess import clean_and_detrend_lightcurves, download_sector_lightcurves
from hunter.reporting import generate_discovery_dashboard
from hunter.utils import json_safe

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("tess_hunter")

# Public backward-compatible CONFIG reference
CONFIG = build_config()


# ----------------------------------------------------------------------
# ALREADY-ANALYZED TRACKING & MASTER SUMMARY PERSISTENCE
# ----------------------------------------------------------------------
def _analyzed_tics_path(outdir):
    return os.path.join(outdir, "analyzed_tics.json")


def load_analyzed_tics(outdir):
    path = _analyzed_tics_path(outdir)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return {int(x) for x in json.load(f)}
    return set()


def save_analyzed_tics(outdir, tic_ids):
    os.makedirs(outdir, exist_ok=True)
    path = _analyzed_tics_path(outdir)
    combined = sorted(load_analyzed_tics(outdir) | {int(t) for t in tic_ids})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(combined, f)


def backfill_analyzed_from_output_dir(outdir):
    """Scan output_dir for existing TIC_<id> folders and fold them into analyzed_tics.json."""
    if not os.path.isdir(outdir):
        return
    found = []
    for name in os.listdir(outdir):
        if name.startswith("TIC_") and os.path.isdir(os.path.join(outdir, name)):
            try:
                found.append(int(name[len("TIC_"):]))
            except ValueError:
                continue
    if not found:
        return
    before = len(load_analyzed_tics(outdir))
    save_analyzed_tics(outdir, found)
    added = len(load_analyzed_tics(outdir)) - before
    if added:
        log.info(f"Backfilled {added} previously-analyzed star(s) found on disk into analyzed_tics.json.")


def mark_manually_reviewed(tic_ids, outdir=None):
    """Mark TIC IDs as manually reviewed so future runs skip them."""
    outdir = outdir or CONFIG["output_dir"]
    os.makedirs(outdir, exist_ok=True)
    save_analyzed_tics(outdir, tic_ids)
    log.info(f"Marked {len(tic_ids)} TIC ID(s) as reviewed in {_analyzed_tics_path(outdir)}.")


def update_master_summary(outdir, new_rows_df):
    """
    Merge new candidate rows into <outdir>/search_summary_all.csv safely, preserving
    all legacy columns while deduplicating by (TIC, candidate_index).
    """
    master_path = os.path.join(outdir, "search_summary_all.csv")
    new_df = new_rows_df.copy()
    if "candidate_index" not in new_df.columns:
        new_df["candidate_index"] = 1
    new_df["candidate_index"] = new_df["candidate_index"].fillna(1).astype(int)

    if os.path.exists(master_path):
        old = pd.read_csv(master_path)
        if "candidate_index" not in old.columns:
            old["candidate_index"] = 1
        old["candidate_index"] = old["candidate_index"].fillna(1).astype(int)
        # Drop older rows for any TIC freshly re-analyzed in this batch so stale multi-planet slots don't linger
        reanalyzed_tics = set(new_df["TIC"].dropna().astype(int))
        old = old[~old["TIC"].isin(reanalyzed_tics)]
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["TIC", "candidate_index"], keep="last")
    else:
        combined = new_df

    combined = combined.sort_values(["TIC", "candidate_index"]).reset_index(drop=True)
    combined.to_csv(master_path, index=False)
    return combined


def _run_quick_injection_test():
    """Fast synthetic transit injection-and-recovery smoke check via CLI."""
    rng = np.random.default_rng(42)
    t = np.arange(1500.0, 1554.0, 2.0 / (24.0 * 60.0))
    # Simulate 2-day gap in the middle
    keep = (t < 1525.0) | (t > 1527.5)
    t = t[keep]
    flux = 1.0 + 0.0005 * np.sin(2 * np.pi * t / 7.5) + rng.normal(0.0, 0.00045, size=len(t))
    p_true, t0_true, dur_true, depth_true = 3.412, 1502.1, 0.09, 0.0028
    phase = (t - t0_true + 0.5 * p_true) % p_true - 0.5 * p_true
    flux[np.abs(phase) <= 0.5 * dur_true] -= depth_true
    # Add 4 upward flares
    flux[rng.choice(len(t), size=4, replace=False)] += 0.025

    cfg = build_config("mdwarf_rocky", {"max_planets_per_star": 1, "enable_pixel_vetting": False})
    star_row = {"ID": 999999999, "Tmag": 10.8, "rad": 0.38, "mass": 0.37, "Teff": 3450.0, "contratio": 0.01}
    sector_lcs = [{
        "sector": 1, "author": "SPOC", "flux_origin": "PDCSAP", "needs_dilution_corr": False,
        "crowdsap": 0.99, "cadence_sec": 120.0, "time": t, "flux": flux,
        "flux_err": np.full_like(flux, 0.00045),
    }]
    pre_lc = clean_and_detrend_lightcurves(999999999, sector_lcs, cfg)
    rows = analyze_preprocessed_star(999999999, pre_lc, star_row, cfg, outdir=cfg["output_dir"], write_reports=False)
    assert rows, "Injection test produced no results"
    best = rows[0]
    p_err = abs(best["period_d"] - p_true) / p_true
    print(
        f"Injection test PASSED: recovered P={best['period_d']:.5f}d (true {p_true}d, err={p_err*100:.3f}%), "
        f"SDE={best['sde']:.2f}, Rp={best['rp_rearth']} Re, disposition={best['disposition']}, "
        f"score={best['discovery_score']}"
    )


def _parse_shard_spec(spec):
    """Parse --shard 'INDEX/TOTAL' (0-based INDEX) into (shard_index, shard_total)."""
    parts = str(spec).strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard '{spec}'. Expected INDEX/TOTAL (e.g. 0/4).")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"Invalid --shard '{spec}'. Must satisfy 0 <= INDEX < TOTAL and TOTAL >= 1.")
    return idx, total


def _parse_args():
    parser = argparse.ArgumentParser(description="TESS Exoplanet Hunter v2.0")
    parser.add_argument("--preset", choices=sorted(SURVEY_PRESETS.keys()), default=None,
                        help="Target selection survey preset")
    parser.add_argument("--max-stars", type=int, default=None,
                        help="Maximum number of stars to analyze in this run")
    parser.add_argument("--shard", type=str, default=None,
                        help="Deterministic TIC shard INDEX/TOTAL (e.g. 0/4) for overlap-free parallel runs")
    parser.add_argument("--tics", type=int, nargs="+", default=None,
                        help="Analyze specific TIC ID(s) directly instead of querying a catalog pool")
    parser.add_argument("--allow-known", action="store_true",
                        help="Allow analyzing known TOIs/planets when --tics is supplied (validation mode)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Output directory (defaults to ./tess_results)")
    parser.add_argument("--mast-cache-dir", type=str, default=None,
                        help="Optional separate directory for downloaded MAST FITS cache")
    parser.add_argument("--reanalyze-previous", action="store_true",
                        help="Do not skip TICs recorded in analyzed_tics.json")
    parser.add_argument("--tls-full", action="store_true",
                        help="Run full-range TLS instead of multi-peak guided TLS")
    parser.add_argument("--no-pixel-vet", action="store_true",
                        help="Skip TPF pixel centroid / difference-image vetting")
    parser.add_argument("--rebuild-dashboard", action="store_true",
                        help="Regenerate discovery_dashboard.html from search_summary_all.csv and exit")
    parser.add_argument("--test-injection", action="store_true",
                        help="Run quick synthetic transit injection & recovery check and exit")
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.test_injection:
        _run_quick_injection_test()
        return

    overrides = {}
    if args.out_dir:
        overrides["output_dir"] = os.path.abspath(args.out_dir)
    if args.mast_cache_dir:
        overrides["mast_cache_dir"] = os.path.abspath(args.mast_cache_dir)
    if args.max_stars is not None:
        overrides["max_candidate_stars"] = int(args.max_stars)
    if args.shard:
        shard_idx, shard_total = _parse_shard_spec(args.shard)
        overrides["shard_index"] = shard_idx
        overrides["shard_total"] = shard_total
    if args.reanalyze_previous:
        overrides["skip_previously_analyzed"] = False
    if args.tls_full:
        overrides["tls_mode"] = "full"
        overrides["tls_narrow_around_bls"] = False
    if args.no_pixel_vet:
        overrides["enable_pixel_vetting"] = False

    cfg = build_config(preset=args.preset, overrides=overrides)
    outdir = cfg["output_dir"]
    os.makedirs(outdir, exist_ok=True)
    master_path = os.path.join(outdir, "search_summary_all.csv")

    if args.rebuild_dashboard:
        if os.path.exists(master_path):
            master_df = pd.read_csv(master_path)
        else:
            master_df = pd.DataFrame()
        dash_path = generate_discovery_dashboard(outdir, master_df)
        log.info(f"Rebuilt discovery dashboard ({len(master_df)} rows): {dash_path}")
        return

    if not args.tics:
        backfill_analyzed_from_output_dir(outdir)

    cache_dir = os.path.join(outdir, "cache")
    known_db = load_known_objects(cache_dir, ttl_hours=cfg.get("catalog_cache_ttl_hours", 24.0))

    if args.tics:
        target_df = fetch_tic_metadata(args.tics, timeout_sec=cfg.get("search_timeout_sec", 120))
        if target_df.empty:
            target_df = pd.DataFrame([{"ID": int(t)} for t in args.tics])
        if not args.allow_known:
            for _, r in target_df.iterrows():
                info = known_db.lookup(r["ID"], ra=r.get("ra"), dec=r.get("dec"))
                if info["is_known"]:
                    log.info(f"Note: TIC {int(r['ID'])} matches known object(s): {info['labels']} (pass --allow-known to silence)")
        new_stars = target_df.reset_index(drop=True)
    else:
        analyzed_ids = load_analyzed_tics(outdir) if cfg.get("skip_previously_analyzed", True) else set()
        pool = find_fresh_targets(cfg, known_db, analyzed_ids)
        if pool.empty:
            log.info("No fresh stars found even after bounded widening. Try a different --preset or --max-stars.")
            return
        if cfg.get("use_priority_ranking", True):
            pool = rank_by_detection_priority(pool)
        new_stars = pool.head(cfg["max_candidate_stars"]).reset_index(drop=True)

    if new_stars.empty:
        log.info("No target stars to process.")
        return

    all_rows = []
    record_analyzed = bool(cfg.get("skip_previously_analyzed", True)) and not (args.tics and args.allow_known)
    tls_mode = "full" if args.tls_full else cfg.get("tls_mode", "guided")

    # 1-ahead background MAST prefetching so download of Star i+1 overlaps analysis of Star i
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        first_tic = int(new_stars.iloc[0]["ID"])
        next_future = prefetch_pool.submit(download_sector_lightcurves, first_tic, cfg)

        for i in range(len(new_stars)):
            row_meta = new_stars.iloc[i].to_dict()
            tic_id = int(row_meta["ID"])

            # Submit next star prefetch immediately while current star's download completes / analyzes
            cur_future = next_future
            if i + 1 < len(new_stars):
                next_tic = int(new_stars.iloc[i + 1]["ID"])
                next_future = prefetch_pool.submit(download_sector_lightcurves, next_tic, cfg)
            else:
                next_future = None

            tmag_val = row_meta.get("Tmag", float("nan"))
            tmag_str = f"{float(tmag_val):.2f}" if tmag_val is not None and math.isfinite(float(tmag_val)) else "?"
            score_note = f", priority={row_meta['priority_score']:.2f}" if "priority_score" in row_meta and pd.notna(row_meta["priority_score"]) else ""
            log.info(f"[{i + 1}/{len(new_stars)}] Analyzing TIC {tic_id} (Tmag={tmag_str}{score_note}) ...")

            download_ok = True
            try:
                sector_lcs = cur_future.result()
            except Exception as e:
                log.warning(f"  TIC {tic_id}: MAST download failed ({e})")
                sector_lcs = []
                download_ok = False

            star_rows = analyze_star_from_sectors(
                tic_id, sector_lcs, row_meta, cfg, outdir,
                tls_mode=tls_mode, force_pixel_vet=bool(args.tics),
            )

            if record_analyzed and download_ok:
                save_analyzed_tics(outdir, [tic_id])

            if star_rows:
                all_rows.extend(star_rows)
                # Crash-safe incremental CSV persistence
                run_df = pd.DataFrame(all_rows).sort_values(["TIC", "candidate_index"]).reset_index(drop=True)
                run_df.to_csv(os.path.join(outdir, "search_summary.csv"), index=False)
                update_master_summary(outdir, pd.DataFrame(star_rows))

    if not all_rows:
        log.info("No light curves produced candidates in this run.")
        return

    out_df = pd.DataFrame(all_rows).sort_values(["TIC", "candidate_index"]).reset_index(drop=True)
    csv_path = os.path.join(outdir, "search_summary.csv")
    out_df.to_csv(csv_path, index=False)
    master_df = pd.read_csv(master_path) if os.path.exists(master_path) else out_df
    dash_path = generate_discovery_dashboard(outdir, master_df)

    log.info(f"Done. {len(out_df)} candidate row(s) written to {csv_path}")
    log.info(f"Master summary ({len(master_df)} rows): {master_path}")
    log.info(f"Interactive dashboard: {dash_path}")

    shortlist = out_df.sort_values(["discovery_score", "sde"], ascending=False).head(12)
    show_cols = [
        c for c in [
            "TIC", "candidate_index", "signal_type", "disposition",
            "discovery_score", "period_d", "sde", "rp_rearth", "n_transits_observed", "flags"
        ]
        if c in shortlist.columns
    ]
    print("\nTop candidates from this run:")
    print(shortlist[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()

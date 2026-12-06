"""
exoplanet_search.py v2.0
========================
Targeted sky-region cone search backed by the full `hunter/` discovery & vetting suite.
Defaults to the TESS Southern Continuous Viewing Zone (RA 90.0, Dec -66.56) where
targets have multi-year coverage ideal for discovering small and temperate planets.
"""

import argparse
import os
import logging

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs

from hunter.catalog import (
    _filter_catalog_df,
    filter_new_targets,
    load_known_objects,
    rank_by_detection_priority,
)
from hunter.config import SURVEY_PRESETS, build_config
from hunter.pipeline import analyze_star
from hunter.reporting import generate_discovery_dashboard
from hunter.utils import run_with_timeout
from tess_exoplanet_hunter import load_analyzed_tics, save_analyzed_tics, update_master_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("tess_hunter")


def cone_exoplanet_search(ra=90.0, dec=-66.56, radius_deg=3.0, preset="cvz_multi_sector", max_stars=10, out_dir=None):
    overrides = {"max_candidate_stars": int(max_stars)}
    if out_dir:
        overrides["output_dir"] = os.path.abspath(out_dir)
    cfg = build_config(preset=preset, overrides=overrides)
    outdir = cfg["output_dir"]
    os.makedirs(outdir, exist_ok=True)

    coord = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg)
    log.info(f"Querying TIC cone around RA={ra:.2f}, Dec={dec:.2f} (radius={radius_deg:.2f} deg) ...")
    tbl = run_with_timeout(Catalogs.query_region, cfg["search_timeout_sec"], coord, radius=float(radius_deg) * u.deg, catalog="Tic")
    df = tbl.to_pandas()

    crit = cfg["star_criteria"]
    for col in ("Tmag", "rad", "Teff"):
        if col in crit and col in df.columns:
            lo, hi = crit[col]
            df = df[(df[col] >= lo) & (df[col] <= hi)]
    if "LUMCLASS" in crit and "LUMCLASS" in df.columns:
        df = df[df["LUMCLASS"].astype(str).str.upper() == str(crit["LUMCLASS"]).upper()]

    df = _filter_catalog_df(df, max_contratio=cfg.get("max_contratio", 0.25))
    known_db = load_known_objects(os.path.join(outdir, "cache"), ttl_hours=cfg.get("catalog_cache_ttl_hours", 24.0))
    df = filter_new_targets(df, known_db)
    analyzed_ids = load_analyzed_tics(outdir)
    df = df[~df["ID"].isin(analyzed_ids)].reset_index(drop=True)

    if df.empty:
        log.info("No fresh stars matched cone filters.")
        return pd.DataFrame()

    df = rank_by_detection_priority(df).head(max_stars).reset_index(drop=True)
    log.info(f"Analyzing top {len(df)} ranked cone targets ...")

    all_rows = []
    for i, row in df.iterrows():
        star_dict = row.to_dict()
        tic_id = int(star_dict["ID"])
        log.info(f"[{i + 1}/{len(df)}] Cone target TIC {tic_id} (Tmag={star_dict.get('Tmag', float('nan')):.2f})")
        rows = analyze_star(tic_id, cfg, outdir, star_row=star_dict)
        save_analyzed_tics(outdir, [tic_id])
        if rows:
            all_rows.extend(rows)
            update_master_summary(outdir, pd.DataFrame(rows))

    if all_rows:
        out_df = pd.DataFrame(all_rows)
        master_path = os.path.join(outdir, "search_summary_all.csv")
        master_df = pd.read_csv(master_path) if os.path.exists(master_path) else out_df
        dash = generate_discovery_dashboard(outdir, master_df)
        log.info(f"Cone search finished ({len(out_df)} candidates). Dashboard: {dash}")
        return out_df
    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Sky-region cone search for TESS exoplanets")
    parser.add_argument("--ra", type=float, default=90.0, help="Right Ascension in degrees (default: Southern CVZ 90.0)")
    parser.add_argument("--dec", type=float, default=-66.56, help="Declination in degrees (default: Southern CVZ -66.56)")
    parser.add_argument("--radius-deg", type=float, default=3.0, help="Cone radius in degrees")
    parser.add_argument("--preset", choices=sorted(SURVEY_PRESETS.keys()), default="cvz_multi_sector")
    parser.add_argument("--max-stars", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    cone_exoplanet_search(
        ra=args.ra,
        dec=args.dec,
        radius_deg=args.radius_deg,
        preset=args.preset,
        max_stars=args.max_stars,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()

"""TIC target selection, cached known-planet/EB cross-matching, and SNR-based priority ranking."""

import hashlib
import json
import logging
import math
import os
import re
import time as _time
from dataclasses import dataclass, field

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
from astroquery.mast import Catalogs
from astroquery.utils.tap.core import TapPlus
from astroquery.vizier import Vizier

from .config import WIDEN_BOUNDS
from .utils import run_with_timeout

log = logging.getLogger("tess_hunter")

TIC_QUERY_COLUMNS = [
    "ID", "ra", "dec", "eclong", "eclat",
    "Tmag", "Vmag", "Jmag", "Hmag", "Kmag",
    "rad", "e_rad", "mass", "e_mass",
    "Teff", "e_Teff", "logg", "rho", "lum",
    "LUMCLASS", "contratio", "plx", "d", "disposition",
]


@dataclass
class KnownObjectsDB:
    """In-memory index of known TOIs, confirmed planets, and TESS Eclipsing Binaries."""

    toi_tics: set = field(default_factory=set)
    confirmed_tics: set = field(default_factory=set)
    eb_tics: set = field(default_factory=set)
    tic_labels: dict = field(default_factory=dict)
    tic_periods: dict = field(default_factory=dict)
    non_tic_coords: list = field(default_factory=list)  # list of (ra, dec, label)
    _skycoord_cache: object = field(default=None, repr=False)

    @property
    def all_known_tics(self):
        return self.toi_tics | self.confirmed_tics | self.eb_tics

    def _ensure_skycoord(self):
        if self._skycoord_cache is None and self.non_tic_coords:
            ras = [c[0] for c in self.non_tic_coords]
            decs = [c[1] for c in self.non_tic_coords]
            self._skycoord_cache = SkyCoord(ra=ras * u.deg, dec=decs * u.deg)
        return self._skycoord_cache

    def lookup(self, tic_id, ra=None, dec=None, match_radius_arcsec=12.0):
        tid = int(tic_id)
        labels = list(self.tic_labels.get(tid, []))
        periods = list(self.tic_periods.get(tid, []))

        if (not labels) and ra is not None and dec is not None and math.isfinite(ra) and math.isfinite(dec):
            coords = self._ensure_skycoord()
            if coords is not None and len(coords) > 0:
                target = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg)
                seps = target.separation(coords)
                hits = np.where(seps.arcsec <= match_radius_arcsec)[0]
                for idx in hits:
                    labels.append(self.non_tic_coords[int(idx)][2])

        return {
            "is_known": len(labels) > 0,
            "is_toi": tid in self.toi_tics,
            "is_confirmed_planet": tid in self.confirmed_tics,
            "is_known_eb": tid in self.eb_tics,
            "labels": sorted(set(labels)),
            "known_periods": sorted(set(round(float(p), 5) for p in periods if p is not None and math.isfinite(p))),
        }

    def to_dict(self):
        return {
            "timestamp": _time.time(),
            "toi_tics": sorted(self.toi_tics),
            "confirmed_tics": sorted(self.confirmed_tics),
            "eb_tics": sorted(self.eb_tics),
            "tic_labels": {str(k): v for k, v in self.tic_labels.items()},
            "tic_periods": {str(k): v for k, v in self.tic_periods.items()},
            "non_tic_coords": self.non_tic_coords,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            toi_tics={int(x) for x in data.get("toi_tics", [])},
            confirmed_tics={int(x) for x in data.get("confirmed_tics", [])},
            eb_tics={int(x) for x in data.get("eb_tics", [])},
            tic_labels={int(k): list(v) for k, v in data.get("tic_labels", {}).items()},
            tic_periods={int(k): list(v) for k, v in data.get("tic_periods", {}).items()},
            non_tic_coords=[tuple(x) for x in data.get("non_tic_coords", [])],
        )


def _extract_tic_int(val):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    m = re.search(r"(\d+)", str(val))
    return int(m.group(1)) if m else None


def load_known_objects(cache_dir, ttl_hours=24.0, timeout_sec=120):
    """
    Download (or load cached) known TOIs, confirmed NASA Exoplanet Archive planets
    (pscomppars), and Villanova TESS Eclipsing Binaries (Prsa et al. 2022).
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "known_objects.json")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            age_hours = (_time.time() - float(cached.get("timestamp", 0))) / 3600.0
            if age_hours <= float(ttl_hours):
                db = KnownObjectsDB.from_dict(cached)
                log.info(
                    f"Loaded cached known-objects catalog ({len(db.all_known_tics)} unique TICs: "
                    f"{len(db.toi_tics)} TOI, {len(db.confirmed_tics)} confirmed, {len(db.eb_tics)} EBs)."
                )
                return db
        except Exception as e:
            log.warning(f"Failed reading known_objects cache ({e}) - refreshing.")

    db = KnownObjectsDB()
    fetched_any = False

    # 1. TESS Objects of Interest (TOI)
    try:
        log.info("Downloading TOI table from NASA Exoplanet Archive ...")
        toi = run_with_timeout(
            NasaExoplanetArchive.query_criteria,
            timeout_sec,
            table="toi",
            select="tid,toi,tfopwg_disp,pl_orbper",
        )
        toi_df = toi.to_pandas()
        for _, row in toi_df.iterrows():
            tid = _extract_tic_int(row.get("tid"))
            if tid is None:
                continue
            db.toi_tics.add(tid)
            disp = str(row.get("tfopwg_disp", "") or "").strip()
            toi_name = str(row.get("toi", "") or "").strip()
            label = f"TOI-{toi_name} ({disp})" if disp else f"TOI-{toi_name}"
            db.tic_labels.setdefault(tid, []).append(label)
            per = row.get("pl_orbper")
            if per is not None and pd.notna(per):
                db.tic_periods.setdefault(tid, []).append(float(per))
        fetched_any = True
    except Exception as e:
        log.warning(f"TOI query failed ({e})")

    # 2. Confirmed Planets (pscomppars) - catches K2/Kepler/ground-discovered planets without a TOI
    try:
        log.info("Downloading confirmed planets (pscomppars) from NASA Exoplanet Archive ...")
        ps = run_with_timeout(
            NasaExoplanetArchive.query_criteria,
            timeout_sec,
            table="pscomppars",
            select="tic_id,pl_name,ra,dec,pl_orbper",
        )
        ps_df = ps.to_pandas()
        for _, row in ps_df.iterrows():
            tid = _extract_tic_int(row.get("tic_id"))
            pl_name = str(row.get("pl_name", "") or "").strip()
            per = row.get("pl_orbper")
            if tid is not None:
                db.confirmed_tics.add(tid)
                if pl_name:
                    db.tic_labels.setdefault(tid, []).append(f"Confirmed: {pl_name}")
                if per is not None and pd.notna(per):
                    db.tic_periods.setdefault(tid, []).append(float(per))
            else:
                ra = row.get("ra")
                dec = row.get("dec")
                if ra is not None and dec is not None and pd.notna(ra) and pd.notna(dec):
                    db.non_tic_coords.append((float(ra), float(dec), f"Confirmed: {pl_name}"))
        fetched_any = True
    except Exception as e:
        log.warning(f"Confirmed planets query failed ({e})")

    # 3. Villanova TESS Eclipsing Binary Catalog (Prsa et al. 2022, ApJS 258, 16)
    try:
        v = Vizier(columns=["TIC", "Per"], row_limit=-1)
        res = run_with_timeout(v.get_catalogs, min(15, timeout_sec), "J/ApJS/258/16/tess-eb")
        if res and len(res) > 0:
            eb_df = res[0].to_pandas()
            for _, row in eb_df.iterrows():
                tid = _extract_tic_int(row.get("TIC"))
                if tid is None:
                    continue
                db.eb_tics.add(tid)
                db.tic_labels.setdefault(tid, []).append("TESS-EB (Prsa+22)")
                per = row.get("Per")
                if per is not None and pd.notna(per):
                    db.tic_periods.setdefault(tid, []).append(float(per))
            fetched_any = True
    except Exception as e:
        log.debug(f"Villanova TESS-EB catalog unavailable ({e}); continuing with TOI + pscomppars.")

    if fetched_any:
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(db.to_dict(), f)
        except Exception as e:
            log.warning(f"Could not write known_objects cache: {e}")
        log.info(
            f"Known-objects index ready: {len(db.all_known_tics)} unique TICs "
            f"({len(db.toi_tics)} TOIs, {len(db.confirmed_tics)} confirmed, {len(db.eb_tics)} EBs)."
        )
        return db

    # Offline fallback to stale cache if live queries all failed
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                db = KnownObjectsDB.from_dict(json.load(f))
            log.warning("Network queries failed; using stale known_objects.json cache.")
            return db
        except Exception:
            pass

    log.warning("Proceeding with empty KnownObjectsDB (offline and no cache).")
    return db


def load_known_tic_ids(cache_dir=None, ttl_hours=24.0):
    """Backward-compatible wrapper returning set of known TIC IDs."""
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tess_results", "cache")
    return load_known_objects(cache_dir, ttl_hours=ttl_hours).all_known_tics


def compute_tess_noise_ppm_1hr(tmag):
    """
    Estimate TESS 1-hour photometric noise in ppm using the Sullivan et al. (2015) /
    Stassun et al. (2018) empirical noise curve (photon + sky + read + 60 ppm floor).
    """
    t = np.asarray(tmag, dtype=float)
    # Approximate zero-point: Tmag=10 yields ~1.5e6 e- per 2-min cadence -> ~4.5e7 e- per hr
    electrons_1hr = 4.5e7 * (10.0 ** (-0.4 * (t - 10.0)))
    sky_electrons_1hr = 1.6e5  # typical zodiacal + camera background in ~12-pixel aperture
    read_noise_1hr = 30.0 * (10.0 ** 2) * 12.0  # ~30 frames/hr * 12 pix * 10e-^2
    shot_var = electrons_1hr + sky_electrons_1hr + read_noise_1hr
    rel_noise_ppm = (np.sqrt(np.maximum(shot_var, 1.0)) / np.maximum(electrons_1hr, 1.0)) * 1e6
    return np.sqrt(rel_noise_ppm ** 2 + 60.0 ** 2)


def rank_by_detection_priority(df):
    """
    Rank stars by expected single-transit SNR of a 1.5 R_earth planet, weighted by
    ecliptic latitude (CVZ stars get more sectors) and crowding dilution (1 + contratio).
    """
    if df.empty:
        return df.copy()
    d = df.dropna(subset=["Tmag", "rad"]).copy()
    if d.empty:
        return d

    r_earth_in_rsun = 1.0 / 109.076
    depth_15_ppm = ((1.5 * r_earth_in_rsun) / np.maximum(d["rad"].astype(float), 0.08)) ** 2 * 1e6
    contratio = d["contratio"].fillna(0.05).clip(lower=0.0, upper=5.0) if "contratio" in d.columns else 0.05
    noise_1hr = compute_tess_noise_ppm_1hr(d["Tmag"].astype(float))

    if "eclat" in d.columns:
        abs_eclat = d["eclat"].abs().fillna(20.0)
        # Smooth boost from 1.0 at ecliptic plane up to 2.2 in Continuous Viewing Zones (|beta| > 75)
        eclat_weight = 1.0 + 1.2 * np.clip((abs_eclat - 45.0) / 35.0, 0.0, 1.0)
    else:
        eclat_weight = 1.0

    snr_15 = (depth_15_ppm / ((1.0 + contratio) * noise_1hr)) * eclat_weight
    d["expected_1hr_noise_ppm"] = np.round(noise_1hr, 1)
    d["expected_earth_snr"] = np.round(snr_15, 2)

    s_min, s_max = float(snr_15.min()), float(snr_15.max())
    if s_max > s_min:
        d["priority_score"] = (snr_15 - s_min) / (s_max - s_min)
    else:
        d["priority_score"] = 1.0

    return d.sort_values("priority_score", ascending=False).reset_index(drop=True)


def _filter_catalog_df(df, max_contratio=0.25, min_abs_eclat=None):
    """Apply quality, crowding, duplicate-disposition, and optional CVZ filters to TIC DataFrame."""
    if df.empty:
        return df
    out = df.dropna(subset=["ID"]).copy()
    out["ID"] = out["ID"].astype(int)

    if "disposition" in out.columns:
        disp = out["disposition"].astype(str).str.upper()
        out = out[~disp.isin({"DUPLICATE", "SPLIT"})]

    if "contratio" in out.columns and max_contratio is not None:
        out["contratio_missing"] = out["contratio"].isna()
        out = out[out["contratio"].isna() | (out["contratio"] <= float(max_contratio))]

    if min_abs_eclat is not None and "eclat" in out.columns:
        out = out[out["eclat"].abs() >= float(min_abs_eclat)]

    return out.reset_index(drop=True)


def _query_tic_votap(criteria, top_n=600, min_abs_eclat=None, timeout_sec=180):
    """
    Query MAST TIC v8.2 via VO-TAP (SELECT TOP N without server-side ORDER BY or
    unindexed LUMCLASS filtering) so large all-sky queries finish in ~20-70s instead
    of timing out on Mashup.
    """
    col_list = ", ".join(TIC_QUERY_COLUMNS)
    clauses = []
    for key, val in criteria.items():
        if key.upper() == "LUMCLASS":
            continue  # Post-filter in Pandas to avoid slow full-table varchar scan
        if isinstance(val, list) and len(val) == 2 and all(isinstance(v, (int, float)) for v in val):
            clauses.append(f"{key} BETWEEN {float(val[0])} AND {float(val[1])}")
        elif isinstance(val, str):
            safe_val = val.replace("'", "''")
            clauses.append(f"{key} = '{safe_val}'")

    if min_abs_eclat is not None:
        clauses.append(f"ABS(eclat) >= {float(min_abs_eclat)}")

    where_sql = " AND ".join(clauses) if clauses else "Tmag BETWEEN 8.0 AND 12.0"
    sql = f"SELECT TOP {int(top_n)} {col_list} FROM dbo.catalogrecord WHERE {where_sql}"

    tap = TapPlus(url="https://mast.stsci.edu/vo-tap/api/v0.1/tic")
    job = run_with_timeout(tap.launch_job, timeout_sec, sql)
    df = job.get_results().to_pandas()
    if df.empty:
        return df

    # Normalize lowercase VO-TAP column names back to TIC_QUERY_COLUMNS casing
    col_map = {c.lower(): c for c in TIC_QUERY_COLUMNS}
    df = df.rename(columns={c: col_map[c.lower()] for c in df.columns if c.lower() in col_map})

    # Post-filter LUMCLASS if specified
    if "LUMCLASS" in criteria and "LUMCLASS" in df.columns:
        want = str(criteria["LUMCLASS"]).upper()
        df = df[df["LUMCLASS"].astype(str).str.upper() == want]

    return df.reset_index(drop=True)


def find_candidate_stars(criteria, max_stars, sort_by="Tmag", max_contratio=0.25, min_abs_eclat=None, timeout_sec=180):
    """
    Query the TIC for candidate stars. Uses MAST VO-TAP (brightness-shell first when
    Tmag span is wide, to avoid 180s Mashup timeouts and prioritize bright high-SNR stars),
    falling back to Catalogs.query_criteria(..., pagesize=...) if needed.
    """
    log.info(f"Querying TIC with criteria: {criteria}")
    frames = []

    # If Tmag range is wide (> 2.0 mag) and sorting by Tmag, query bright shell first for speed + SNR
    tmag_val = criteria.get("Tmag")
    query_list = []
    if (
        sort_by == "Tmag"
        and isinstance(tmag_val, list)
        and len(tmag_val) == 2
        and (float(tmag_val[1]) - float(tmag_val[0])) > 2.0
    ):
        bright_crit = dict(criteria)
        bright_crit["Tmag"] = [float(tmag_val[0]), min(float(tmag_val[1]), float(tmag_val[0]) + 2.0)]
        query_list.append(("bright_shell", bright_crit))
        query_list.append(("full_range", dict(criteria)))
    else:
        query_list.append(("full_range", dict(criteria)))

    top_n = min(800, max(350, int(max_stars)))
    collected = pd.DataFrame()

    for stage_name, crit in query_list:
        df_part = pd.DataFrame()
        try:
            df_part = _query_tic_votap(
                crit, top_n=top_n, min_abs_eclat=min_abs_eclat, timeout_sec=timeout_sec
            )
        except Exception as e:
            log.warning(f"VO-TAP TIC query ({stage_name}) failed ({e}); falling back to MAST Mashup...")
            try:
                table = run_with_timeout(
                    Catalogs.query_criteria, timeout_sec, catalog="Tic",
                    pagesize=top_n, page=1, **crit
                )
                df_part = table.to_pandas()
            except Exception as e2:
                log.warning(f"MAST Mashup fallback ({stage_name}) failed ({e2})")

        if not df_part.empty:
            frames.append(df_part)
            combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ID"])
            filtered = _filter_catalog_df(combined, max_contratio=max_contratio, min_abs_eclat=min_abs_eclat)
            collected = filtered
            if len(collected) >= min(max_stars, 200):
                break

    if collected.empty:
        return pd.DataFrame(columns=TIC_QUERY_COLUMNS)

    if sort_by in collected.columns:
        collected = collected.sort_values(sort_by, ascending=True)
    collected = collected.head(max_stars).reset_index(drop=True)

    keep_cols = [c for c in TIC_QUERY_COLUMNS + ["contratio_missing"] if c in collected.columns]
    collected = collected[keep_cols]
    log.info(f"Keeping {len(collected)} clean TIC targets after crowding/disposition filtering.")
    return collected


def fetch_tic_metadata(tic_ids, timeout_sec=120):
    """Fetch TIC metadata rows for explicit TIC IDs."""
    if not tic_ids:
        return pd.DataFrame()
    clean_ids = [int(t) for t in tic_ids]
    log.info(f"Fetching TIC metadata for {len(clean_ids)} explicit target(s) ...")
    table = run_with_timeout(Catalogs.query_criteria, timeout_sec, catalog="Tic", ID=clean_ids)
    df = table.to_pandas()
    if df.empty:
        return df
    df = df.dropna(subset=["ID"]).copy()
    df["ID"] = df["ID"].astype(int)
    keep_cols = [c for c in TIC_QUERY_COLUMNS if c in df.columns]
    df = df[keep_cols].drop_duplicates(subset=["ID"]).reset_index(drop=True)
    return df


def _widen_criteria(criteria, step_fraction=0.25, attempt=1):
    """
    Bounded widening: step Tmag faintward first on odd attempts, then widen rad/Teff
    strictly within WIDEN_BOUNDS so dwarf stellar class is never corrupted.
    """
    widened = dict(criteria)
    step_tmag_only = (attempt == 1) and ("Tmag" in widened)

    for key, val in criteria.items():
        if not (isinstance(val, list) and len(val) == 2 and all(isinstance(v, (int, float)) for v in val)):
            continue
        if step_tmag_only and key != "Tmag":
            continue

        lo, hi = float(val[0]), float(val[1])
        span = hi - lo
        pad = span * step_fraction if span > 0 else max(abs(lo), 1.0) * step_fraction
        bound_lo, bound_hi = WIDEN_BOUNDS.get(key, (0.0, float("inf")))

        if key == "Tmag":
            # Prefer stepping faintward rather than brightward into saturation
            new_lo = max(bound_lo, round(lo - 0.25 * pad, 3))
            new_hi = min(bound_hi, round(hi + pad, 3))
        else:
            new_lo = max(bound_lo, round(lo - pad, 3))
            new_hi = min(bound_hi, round(hi + pad, 3))

        widened[key] = [new_lo, new_hi]
        log.info(f"  widening {key}: [{lo}, {hi}] -> [{new_lo}, {new_hi}]")

    return widened


def filter_new_targets(star_df, known_db):
    """Filter candidate DataFrame against KnownObjectsDB (by TIC ID and 12-arcsec coordinate)."""
    if star_df.empty:
        return star_df.copy()

    known_ids = known_db.all_known_tics if isinstance(known_db, KnownObjectsDB) else set(known_db)
    mask = ~star_df["ID"].isin(known_ids)
    filtered = star_df[mask].reset_index(drop=True)

    if isinstance(known_db, KnownObjectsDB) and known_db.non_tic_coords:
        keep = []
        for _, row in filtered.iterrows():
            ra = row.get("ra")
            dec = row.get("dec")
            info = known_db.lookup(row["ID"], ra=ra, dec=dec)
            keep.append(not info["is_known"])
        filtered = filtered[pd.Series(keep, index=filtered.index)].reset_index(drop=True)

    log.info(f"{len(filtered)} / {len(star_df)} candidate stars have no known planet, TOI, or EB.")
    return filtered


def _pool_cache_path(config, criteria):
    cache_dir = os.path.join(config.get("output_dir", "."), "cache")
    os.makedirs(cache_dir, exist_ok=True)
    key_obj = {"criteria": criteria, "min_abs_eclat": config.get("min_abs_eclat"), "max_contratio": config.get("max_contratio", 0.25)}
    digest = hashlib.md5(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_dir, f"tic_pool_{digest}.csv")


def _apply_shard_filter(df, shard_index=0, shard_total=1):
    """Deterministically partition targets by TIC ID modulo shard_total for overlap-free parallel runs."""
    if df.empty or int(shard_total) <= 1:
        return df
    total = int(shard_total)
    idx = int(shard_index)
    if idx < 0 or idx >= total:
        raise ValueError(f"Invalid shard ({idx}/{total}): shard_index must satisfy 0 <= index < total.")
    mask = (df["ID"].astype(int) % total) == idx
    return df[mask].reset_index(drop=True)


def find_fresh_targets(config, known_db, analyzed_ids):
    """
    Pull candidate stars from local pool cache or MAST TIC, remove known planets/TOIs/EBs
    and previously analyzed TICs, apply optional deterministic TIC sharding, and widen
    criteria within physical bounds up to max_widen_attempts if too few remain.
    """
    criteria = dict(config["star_criteria"])
    max_attempts = int(config.get("max_widen_attempts", 4))
    max_contratio = config.get("max_contratio", 0.25)
    min_abs_eclat = config.get("min_abs_eclat")
    timeout_sec = config.get("search_timeout_sec", 180)
    needed = int(config["max_candidate_stars"])
    shard_index = int(config.get("shard_index", 0) or 0)
    shard_total = int(config.get("shard_total", 1) or 1)
    if shard_total < 1 or shard_index < 0 or shard_index >= shard_total:
        raise ValueError(f"Invalid shard configuration ({shard_index}/{shard_total}).")

    # Fast local cache check (instant 0.02s on repeat runs)
    cache_path = _pool_cache_path(config, criteria)
    if os.path.exists(cache_path):
        try:
            age_days = (_time.time() - os.path.getmtime(cache_path)) / 86400.0
            if age_days <= 7.0:
                cached_pool = pd.read_csv(cache_path)
                cached_fresh = filter_new_targets(cached_pool, known_db)
                cached_fresh = cached_fresh[~cached_fresh["ID"].isin(analyzed_ids)].reset_index(drop=True)
                cached_fresh = _apply_shard_filter(cached_fresh, shard_index, shard_total)
                if len(cached_fresh) >= needed:
                    log.info(f"Using cached TIC target pool ({len(cached_fresh)} fresh targets available in {os.path.basename(cache_path)}).")
                    return cached_fresh
        except Exception as e:
            log.debug(f"TIC pool cache read skipped ({e})")

    pool_query_size = int(config["catalog_pool_size"])
    if shard_total > 1:
        pool_query_size = min(800, max(pool_query_size, needed * shard_total * 2))

    attempt = 0
    while True:
        pool = find_candidate_stars(
            criteria,
            max_stars=pool_query_size,
            sort_by=config.get("sort_catalog_by", "Tmag"),
            max_contratio=max_contratio,
            min_abs_eclat=min_abs_eclat,
            timeout_sec=timeout_sec,
        )
        if attempt == 0 and not pool.empty:
            try:
                pool.to_csv(cache_path, index=False)
            except Exception as e:
                log.debug(f"Could not write TIC pool cache ({e})")

        pool = filter_new_targets(pool, known_db)
        pool = pool[~pool["ID"].isin(analyzed_ids)].reset_index(drop=True)
        pool = _apply_shard_filter(pool, shard_index, shard_total)

        if len(pool) >= needed or attempt >= max_attempts:
            return pool

        attempt += 1
        log.info(
            f"Only {len(pool)} fresh star(s) available after filtering - "
            f"widening criteria (attempt {attempt}/{max_attempts}) ..."
        )
        criteria = _widen_criteria(criteria, config.get("widen_step_fraction", 0.25), attempt=attempt)

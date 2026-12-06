"""MAST TESS light-curve download, sector deduplication, quality filtering, scatter/flare cleaning, and transit-preserving detrending."""

import logging
import math
from dataclasses import dataclass, field

import astropy.units as u
import lightkurve as lk
import numpy as np
from astropy.stats import mad_std
from astropy.timeseries import LombScargle
from scipy.ndimage import median_filter, uniform_filter1d

from .utils import run_with_timeout

log = logging.getLogger("tess_hunter")


@dataclass
class PreprocessedLightCurve:
    tic_id: int
    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    sector_arr: np.ndarray
    segments: list
    raw_time: np.ndarray
    raw_flux: np.ndarray
    sector_meta: list = field(default_factory=list)
    rotation_info: dict = field(default_factory=dict)
    flux_origin: str = "PDCSAP"
    needs_dilution_corr: bool = False
    median_crowdsap: float = 1.0
    n_flares_clipped: int = 0
    n_scatter_masked: int = 0
    n_edge_trimmed: int = 0
    exact_one_count: int = 0
    baseline_days: float = 0.0
    duty_cycle: float = 0.0


def _parse_sector_from_search_row(sr_row):
    """Extract integer TESS sector from a lightkurve SearchResult table row."""
    for col in ("sequence_number", "sector"):
        if col in sr_row.colnames:
            val = sr_row[col]
            if val is not None and np.isfinite(float(val)):
                return int(val)
    mission_str = str(sr_row["mission"]) if "mission" in sr_row.colnames else ""
    digits = "".join(ch if ch.isdigit() else " " for ch in mission_str).split()
    if digits:
        return int(digits[-1])
    return -1


def _select_best_products_per_sector(search_result, authors_priority, max_sectors):
    """
    Deduplicate MAST SearchResult by sector, choosing the single best pipeline product
    per sector according to authors_priority and cadence (120s SPOC preferred over 20s).
    """
    if search_result is None or len(search_result) == 0:
        return search_result, []

    author_rank_map = {str(a).upper(): idx for idx, a in enumerate(authors_priority)}
    table = search_result.table
    best_by_sector = {}

    for idx in range(len(search_result)):
        row = table[idx]
        author = str(row["author"]).upper() if "author" in table.colnames else ""
        if author not in author_rank_map:
            continue
        sector = _parse_sector_from_search_row(row)
        if sector < 0:
            continue

        exptime = float(row["t_exptime"]) if "t_exptime" in table.colnames and np.isfinite(row["t_exptime"]) else 1800.0
        # Rank cadence: 120s (0) > 20s (1) > other fast (2) > 600s/1800s FFI (3+)
        if abs(exptime - 120.0) < 10.0:
            cadence_rank = (0, exptime)
        elif exptime < 110.0:
            cadence_rank = (1, exptime)
        else:
            cadence_rank = (2, exptime)

        score = (author_rank_map[author], cadence_rank)
        if sector not in best_by_sector or score < best_by_sector[sector][0]:
            best_by_sector[sector] = (score, idx)

    if not best_by_sector:
        return search_result[:0], []

    chosen_sectors = sorted(best_by_sector.keys())
    if max_sectors is not None and len(chosen_sectors) > int(max_sectors):
        # Keep the most recent max_sectors (higher quality Extended Mission data + long baseline)
        chosen_sectors = chosen_sectors[-int(max_sectors):]

    indices = [best_by_sector[sec][1] for sec in chosen_sectors]
    return search_result[indices], chosen_sectors


def _bin_20s_to_120s(lc):
    """Bin 20-second cadence LightCurve down to ~120s safely."""
    try:
        return lc.bin(time_bin_size=120.0 * u.s)
    except Exception:
        t = np.asarray(lc.time.value, dtype=float)
        f = np.asarray(lc.flux.value, dtype=float)
        fe = np.asarray(lc.flux_err.value, dtype=float) if lc.flux_err is not None else np.full_like(f, np.nan)
        n = len(t)
        factor = 6
        n_bins = n // factor
        if n_bins < 10:
            return lc
        trimmed = n_bins * factor
        tb = t[:trimmed].reshape(n_bins, factor).mean(axis=1)
        fb = np.nanmean(f[:trimmed].reshape(n_bins, factor), axis=1)
        feb = np.sqrt(np.nanmean(fe[:trimmed].reshape(n_bins, factor) ** 2, axis=1)) / math.sqrt(factor)
        out = lk.LightCurve(time=tb, flux=fb, flux_err=feb)
        out.meta.update(lc.meta)
        return out


def download_sector_lightcurves(tic_id, config):
    """
    Search MAST for light curves of TIC <tic_id>, deduplicate per sector across
    configured authors, download with quality_bitmask='hard', and extract clean
    per-sector dicts ready for clean_and_detrend_lightcurves().
    """
    authors_priority = config.get("authors_priority") or [config.get("author", "SPOC")]
    max_sectors = config.get("max_sectors_per_star", 40)
    quality_bitmask = config.get("quality_bitmask", "hard")
    mast_cache_dir = config.get("mast_cache_dir")

    log.info(f"  TIC {tic_id}: stage=search (authors={authors_priority})")
    search_to = config.get("search_timeout_sec", 180)
    try:
        sr = run_with_timeout(lk.search_lightcurve, search_to, f"TIC {tic_id}", mission="TESS")
    except TimeoutError:
        log.warning(f"  TIC {tic_id}: search timed out once, retrying ...")
        sr = run_with_timeout(lk.search_lightcurve, search_to, f"TIC {tic_id}", mission="TESS")
    if sr is None or len(sr) == 0:
        log.info(f"  TIC {tic_id}: no TESS light curves found.")
        return []

    filtered_sr, chosen_sectors = _select_best_products_per_sector(sr, authors_priority, max_sectors)
    if len(filtered_sr) == 0:
        log.info(f"  TIC {tic_id}: no light curves matched authors {authors_priority}.")
        return []

    log.info(f"  TIC {tic_id}: stage=download ({len(filtered_sr)} deduplicated sector(s): {chosen_sectors})")
    dl_kwargs = {"quality_bitmask": quality_bitmask}
    if mast_cache_dir:
        dl_kwargs["download_dir"] = mast_cache_dir

    per_sec_timeout = max(90, min(180, int(config.get("download_timeout_sec", 300))))
    lc_collection = []
    for idx_sr, sec_num in zip(range(len(filtered_sr)), chosen_sectors):
        for attempt in range(2):
            try:
                lc_one = run_with_timeout(
                    filtered_sr[idx_sr].download,
                    per_sec_timeout,
                    **dl_kwargs,
                )
                if lc_one is not None:
                    lc_collection.append(lc_one)
                break
            except Exception as e:
                if attempt == 0:
                    log.warning(f"  TIC {tic_id} S{sec_num}: download attempt 1 failed ({e}); retrying ...")
                else:
                    log.warning(f"  TIC {tic_id} S{sec_num}: download skipped after retry ({e})")

    if len(lc_collection) == 0:
        return []

    sector_lcs = []
    for lc in lc_collection:
        try:
            sector = int(getattr(lc, "sector", lc.meta.get("SECTOR", -1)))
            author = str(getattr(lc, "author", lc.meta.get("AUTHOR", "UNKNOWN"))).upper()

            # Select flux column: prefer PDCSAP_FLUX, fallback to KSPSAP_FLUX or SAP/flux
            flux_origin = "SAP"
            needs_dilution = True
            flux_arr = None
            flux_err_arr = None

            colnames = set(lc.colnames) if hasattr(lc, "colnames") else set()
            if "pdcsap_flux" in colnames:
                cand = np.asarray(lc["pdcsap_flux"].value, dtype=float)
                if np.isfinite(cand).sum() > 50:
                    flux_arr = cand
                    flux_origin = "PDCSAP"
                    needs_dilution = False
                    if "pdcsap_flux_err" in colnames:
                        flux_err_arr = np.asarray(lc["pdcsap_flux_err"].value, dtype=float)
            if flux_arr is None and "kspsap_flux" in colnames:
                cand = np.asarray(lc["kspsap_flux"].value, dtype=float)
                if np.isfinite(cand).sum() > 50:
                    flux_arr = cand
                    flux_origin = "KSPSAP"
                    needs_dilution = True
                    if "kspsap_flux_err" in colnames:
                        flux_err_arr = np.asarray(lc["kspsap_flux_err"].value, dtype=float)
            if flux_arr is None:
                flux_arr = np.asarray(lc.flux.value, dtype=float)
                flux_origin = "PDCSAP" if author in {"SPOC", "TESS-SPOC"} and "sap" not in str(lc.meta.get("FLUX_ORIGIN", "")).lower() else "SAP"
                needs_dilution = flux_origin != "PDCSAP"
                if lc.flux_err is not None:
                    flux_err_arr = np.asarray(lc.flux_err.value, dtype=float)

            time_arr = np.asarray(lc.time.value, dtype=float)
            if flux_err_arr is None:
                flux_err_arr = np.full_like(flux_arr, np.nan)

            # Downsample 20s cadence to 120s so multi-sector weights remain uniform
            dt_med_sec = float(np.nanmedian(np.diff(np.sort(time_arr)))) * 86400.0 if len(time_arr) > 5 else 120.0
            if dt_med_sec < 90.0:
                tmp_lc = lk.LightCurve(time=time_arr, flux=flux_arr, flux_err=flux_err_arr)
                tmp_lc.meta.update(lc.meta)
                tmp_lc = _bin_20s_to_120s(tmp_lc)
                time_arr = np.asarray(tmp_lc.time.value, dtype=float)
                flux_arr = np.asarray(tmp_lc.flux.value, dtype=float)
                flux_err_arr = np.asarray(tmp_lc.flux_err.value, dtype=float)
                dt_med_sec = 120.0

            valid = np.isfinite(time_arr) & np.isfinite(flux_arr) & (flux_arr > 0)
            time_arr = time_arr[valid]
            flux_arr = flux_arr[valid]
            flux_err_arr = flux_err_arr[valid]
            if len(time_arr) < 50:
                continue

            order = np.argsort(time_arr)
            time_arr = time_arr[order]
            flux_arr = flux_arr[order]
            flux_err_arr = flux_err_arr[order]

            med = float(np.nanmedian(flux_arr))
            if not math.isfinite(med) or med <= 0:
                continue
            flux_arr = flux_arr / med
            flux_err_arr = flux_err_arr / med
            # Fill invalid errors with point-to-point empirical noise
            bad_err = ~np.isfinite(flux_err_arr) | (flux_err_arr <= 0)
            if bad_err.any():
                emp_err = float(mad_std(np.diff(flux_arr), ignore_nan=True) / math.sqrt(2.0))
                if not math.isfinite(emp_err) or emp_err <= 0:
                    emp_err = float(mad_std(flux_arr, ignore_nan=True))
                flux_err_arr[bad_err] = max(emp_err, 1e-5)

            crowdsap = lc.meta.get("CROWDSAP", np.nan)
            try:
                crowdsap = float(crowdsap)
            except (TypeError, ValueError):
                crowdsap = np.nan

            sector_lcs.append({
                "sector": sector,
                "author": author,
                "flux_origin": flux_origin,
                "needs_dilution_corr": needs_dilution,
                "crowdsap": crowdsap,
                "cadence_sec": round(dt_med_sec, 1),
                "time": time_arr,
                "flux": flux_arr,
                "flux_err": flux_err_arr,
            })
        except Exception as e:
            log.warning(f"  TIC {tic_id}: skipping sector light curve ({e})")

    # Deduplicate in case search returned two rows with same sector id
    seen_sectors = set()
    unique_lcs = []
    for item in sorted(sector_lcs, key=lambda x: x["sector"]):
        if item["sector"] not in seen_sectors:
            seen_sectors.add(item["sector"])
            unique_lcs.append(item)

    return unique_lcs


def measure_stellar_rotation(time, flux):
    """Estimate dominant stellar rotation period (0.3-25 d) via Lomb-Scargle periodogram."""
    if len(time) < 100 or (time.max() - time.min()) < 2.0:
        return {"rot_period_d": None, "rot_ls_power": 0.0, "rot_amp_ppm": 0.0}

    # Subsample if huge for rapid rotation estimation
    if len(time) > 15_000:
        step = int(math.ceil(len(time) / 15_000))
        t_sub, f_sub = time[::step], flux[::step]
    else:
        t_sub, f_sub = time, flux

    med = np.nanmedian(f_sub)
    y = f_sub - med
    try:
        ls = LombScargle(t_sub, y)
        max_p = min(25.0, max(2.0, 0.8 * (t_sub.max() - t_sub.min())))
        freq, power = ls.autopower(minimum_frequency=1.0 / max_p, maximum_frequency=1.0 / 0.3, samples_per_peak=5)
        if len(power) == 0:
            return {"rot_period_d": None, "rot_ls_power": 0.0, "rot_amp_ppm": 0.0}
        best_idx = int(np.argmax(power))
        best_p = float(1.0 / freq[best_idx])
        best_pow = float(power[best_idx])
        amp_ppm = float((np.nanpercentile(f_sub, 95) - np.nanpercentile(f_sub, 5)) * 0.5 * 1e6)
        return {
            "rot_period_d": round(best_p, 4),
            "rot_ls_power": round(best_pow, 4),
            "rot_amp_ppm": round(amp_ppm, 1),
        }
    except Exception:
        return {"rot_period_d": None, "rot_ls_power": 0.0, "rot_amp_ppm": 0.0}


def _running_median_interp(time, flux, mask_good, window_days):
    """
    Compute a smooth running median trend on mask_good points and linearly
    interpolate across masked (e.g. in-transit) cadences.
    """
    t_good = time[mask_good]
    f_good = flux[mask_good]
    if len(t_good) < 15:
        return np.full_like(flux, np.nanmedian(flux))

    dt = float(np.nanmedian(np.diff(t_good)))
    win_pts = int(round(window_days / max(dt, 1e-4)))
    win_pts = max(11, win_pts)
    if win_pts % 2 == 0:
        win_pts += 1
    if win_pts >= len(f_good):
        win_pts = max(5, (len(f_good) // 3) | 1)

    trend_good = median_filter(f_good, size=win_pts, mode="nearest")
    # Smooth out discrete median quantization with a boxcar average so f / trend never hits exact 1.0000
    smooth_pts = max(5, (win_pts // 5) | 1)
    trend_good = uniform_filter1d(trend_good, size=smooth_pts, mode="nearest")
    return np.interp(time, t_good, trend_good)


def _clean_single_segment(time, flux, flux_err, config, rot_info):
    """
    Clean one continuous spacecraft orbit segment:
    1. Trim noisy orbit-edge ramps (first/last 0.20 d if scatter > 2.5x segment MAD)
    2. Mask local high-jitter/scattered-light bursts via point-to-point diff MAD
    3. Clip upward flares (+ superflare adjacent wings)
    4. Iterative transit-preserving detrending (masking downward dips < -2.2 MAD)
    """
    stats = {"edge_trimmed": 0, "scatter_masked": 0, "flares_clipped": 0}
    if len(time) < 50 or (time[-1] - time[0]) < 0.5:
        return None, stats

    t = time.copy()
    f = flux.copy() / float(np.nanmedian(flux))
    fe = flux_err.copy() / float(np.nanmedian(flux))

    # Segment baseline point-to-point noise estimate (immune to smooth transits & rotation)
    diffs = np.abs(np.diff(f))
    seg_diff_mad = float(mad_std(diffs, ignore_nan=True)) if len(diffs) > 10 else float(mad_std(f, ignore_nan=True))
    seg_diff_mad = max(seg_diff_mad, 1e-5)

    # 1. Orbit-edge ramp trimming (0.20 d at start/end of segment)
    edge_window_d = 0.20
    keep_edge = np.ones(len(t), dtype=bool)
    dt_med = float(np.nanmedian(np.diff(t)))
    edge_pts = max(5, int(round(edge_window_d / max(dt_med, 1e-4))))

    if len(t) > 3 * edge_pts:
        # Left edge
        left_mask = t < (t[0] + edge_window_d)
        if left_mask.sum() >= 5:
            left_diff_mad = float(mad_std(np.diff(f[left_mask]), ignore_nan=True))
            if left_diff_mad > 2.5 * seg_diff_mad:
                keep_edge[left_mask] = False
        # Right edge
        right_mask = t > (t[-1] - edge_window_d)
        if right_mask.sum() >= 5:
            right_diff_mad = float(mad_std(np.diff(f[right_mask]), ignore_nan=True))
            if right_diff_mad > 2.5 * seg_diff_mad:
                keep_edge[right_mask] = False

    stats["edge_trimmed"] += int((~keep_edge).sum())
    t, f, fe = t[keep_edge], f[keep_edge], fe[keep_edge]
    if len(t) < 50:
        return None, stats

    # 2. Rolling high-jitter / scattered-light burst masking (using point-to-point |diff| MAD)
    # A genuine transit changes slowly relative to per-point noise or has <=2 steep edges;
    # a scattered-light burst elevates point-to-point scatter across many cadences.
    abs_diff = np.empty(len(f), dtype=float)
    abs_diff[0] = abs(f[1] - f[0])
    abs_diff[1:] = np.abs(np.diff(f))

    burst_win = max(9, int(round((2.0 / 24.0) / max(dt_med, 1e-4))) | 1)  # ~2 hour window
    local_scatter = median_filter(abs_diff, size=burst_win, mode="nearest")
    # Normal relation: median(|diff|) for Gaussian noise sigma_diff = 0.6745 * sigma_diff
    base_abs_diff = max(float(np.nanmedian(abs_diff)), 1e-5)
    burst_mask = local_scatter <= (3.8 * base_abs_diff)

    # Dilate burst mask by +/- 3 cadences around detected bursts
    if (~burst_mask).any():
        bad_idx = np.where(~burst_mask)[0]
        expanded = np.zeros(len(burst_mask), dtype=bool)
        for idx in bad_idx:
            lo = max(0, idx - 3)
            hi = min(len(burst_mask), idx + 4)
            expanded[lo:hi] = True
        burst_mask = ~expanded

    stats["scatter_masked"] += int((~burst_mask).sum())
    t, f, fe = t[burst_mask], f[burst_mask], fe[burst_mask]
    if len(t) < 50:
        return None, stats

    # 3. Choose adaptive detrending window based on stellar rotation
    window_days = float(config.get("detrend_window_days", 1.5))
    rot_p = rot_info.get("rot_period_d")
    rot_pow = rot_info.get("rot_ls_power", 0.0)
    if rot_p is not None and rot_pow > 0.15 and rot_p < 4.5:
        window_days = max(0.55, min(window_days, rot_p / 3.5))

    # 4. Initial coarse trend + upward flare clipping (with superflare wing removal)
    coarse_trend = _running_median_interp(t, f, np.ones(len(f), dtype=bool), window_days)
    resid = f / np.maximum(coarse_trend, 1e-6) - 1.0
    resid_mad = max(float(mad_std(resid, ignore_nan=True)), 1e-5)

    flare_sigma = float(config.get("flare_clip_sigma", 4.0))
    upward_keep = resid < (flare_sigma * resid_mad)
    big_flares = resid > (7.0 * resid_mad)
    if big_flares.any():
        for idx in np.where(big_flares)[0]:
            lo = max(0, idx - 2)
            hi = min(len(upward_keep), idx + 3)
            upward_keep[lo:hi] = False

    stats["flares_clipped"] += int((~upward_keep).sum())
    t, f, fe = t[upward_keep], f[upward_keep], fe[upward_keep]
    if len(t) < 50:
        return None, stats

    # 5. Iterative transit-preserving detrending (3 passes)
    mask_trend = np.ones(len(f), dtype=bool)
    trend = np.ones(len(f), dtype=float)
    for _ in range(3):
        trend = _running_median_interp(t, f, mask_trend, window_days)
        trend = np.maximum(trend, 1e-6)
        det = f / trend
        det_mad = max(float(mad_std(det - 1.0, ignore_nan=True)), 1e-5)
        # Exclude downward transit-like excursions (< -2.2 MAD) & residual positive glitches (> 3.5 MAD)
        new_mask = (det - 1.0 > -2.2 * det_mad) & (det - 1.0 < 3.5 * det_mad)
        if new_mask.sum() >= 25:
            mask_trend = new_mask

    det_flux = f / trend
    det_err = fe / trend
    good = np.isfinite(t) & np.isfinite(det_flux) & np.isfinite(det_err) & (det_flux > 0) & (det_err > 0)
    if good.sum() < 40:
        return None, stats

    return {
        "time": t[good],
        "flux": det_flux[good],
        "flux_err": det_err[good],
        "raw_flux": f[good],
    }, stats


def _coerce_sector_input(item, idx):
    """Accept either our sector dict or a lightkurve LightCurve object (for unit tests/scripts)."""
    if isinstance(item, dict):
        return item
    t = np.asarray(item.time.value, dtype=float)
    f = np.asarray(item.flux.value, dtype=float)
    fe = np.asarray(item.flux_err.value, dtype=float) if getattr(item, "flux_err", None) is not None else np.full_like(f, np.nan)
    valid = np.isfinite(t) & np.isfinite(f) & (f > 0)
    t, f, fe = t[valid], f[valid], fe[valid]
    med = float(np.nanmedian(f))
    f = f / med
    fe = fe / med
    bad = ~np.isfinite(fe) | (fe <= 0)
    if bad.any():
        emp = max(float(mad_std(np.diff(f), ignore_nan=True) / math.sqrt(2.0)), 1e-5)
        fe[bad] = emp
    return {
        "sector": int(getattr(item, "sector", idx + 1)),
        "author": str(getattr(item, "author", "SPOC")).upper(),
        "flux_origin": "PDCSAP",
        "needs_dilution_corr": False,
        "crowdsap": 1.0,
        "cadence_sec": 120.0,
        "time": t,
        "flux": f,
        "flux_err": fe,
    }


def clean_and_detrend_lightcurves(tic_id, sector_lcs, config):
    """
    Split sectors into continuous spacecraft orbits, clean orbit-edge ramps,
    scattered-light bursts, and upward flares, perform transit-preserving detrending,
    and assemble a PreprocessedLightCurve.
    """
    if not sector_lcs:
        return None

    norm_sectors = [_coerce_sector_input(s, i) for i, s in enumerate(sector_lcs)]
    all_raw_t = np.concatenate([s["time"] for s in norm_sectors])
    all_raw_f = np.concatenate([s["flux"] for s in norm_sectors])
    raw_order = np.argsort(all_raw_t)
    all_raw_t = all_raw_t[raw_order]
    all_raw_f = all_raw_f[raw_order]

    rot_info = measure_stellar_rotation(all_raw_t, all_raw_f)

    clean_t_list = []
    clean_f_list = []
    clean_fe_list = []
    clean_sec_list = []
    segments = []
    sector_meta = []

    total_flares = 0
    total_scatter = 0
    total_edge = 0
    cursor = 0

    for sec_obj in norm_sectors:
        sec_num = sec_obj["sector"]
        t = sec_obj["time"]
        f = sec_obj["flux"]
        fe = sec_obj["flux_err"]
        if len(t) < 50:
            continue

        # Split sector at orbit gaps > 0.4 days
        gaps = np.where(np.diff(t) > 0.4)[0]
        split_bounds = [0] + [int(g + 1) for g in gaps] + [len(t)]
        sec_pts_kept = 0

        for a, b in zip(split_bounds[:-1], split_bounds[1:]):
            seg_res, st = _clean_single_segment(t[a:b], f[a:b], fe[a:b], config, rot_info)
            total_edge += st["edge_trimmed"]
            total_scatter += st["scatter_masked"]
            total_flares += st["flares_clipped"]
            if seg_res is None:
                continue

            n_seg = len(seg_res["time"])
            clean_t_list.append(seg_res["time"])
            clean_f_list.append(seg_res["flux"])
            clean_fe_list.append(seg_res["flux_err"])
            clean_sec_list.append(np.full(n_seg, sec_num, dtype=int))
            segments.append({
                "sector": sec_num,
                "start_idx": cursor,
                "end_idx": cursor + n_seg,
                "t_start": float(seg_res["time"][0]),
                "t_end": float(seg_res["time"][-1]),
                "n_points": n_seg,
            })
            cursor += n_seg
            sec_pts_kept += n_seg

        if sec_pts_kept > 0:
            sector_meta.append({
                "sector": sec_num,
                "author": sec_obj["author"],
                "flux_origin": sec_obj["flux_origin"],
                "cadence_sec": sec_obj["cadence_sec"],
                "n_points": sec_pts_kept,
                "crowdsap": None if not math.isfinite(sec_obj["crowdsap"]) else round(sec_obj["crowdsap"], 4),
            })

    if not clean_t_list:
        return None

    stitched_t = np.concatenate(clean_t_list)
    stitched_f = np.concatenate(clean_f_list)
    stitched_fe = np.concatenate(clean_fe_list)
    stitched_sec = np.concatenate(clean_sec_list)

    # Sort globally and rebuild segment boundaries cleanly
    order = np.argsort(stitched_t)
    stitched_t = stitched_t[order]
    stitched_f = stitched_f[order]
    stitched_fe = stitched_fe[order]
    stitched_sec = stitched_sec[order]

    # Recompute exact segment intervals after global sort
    gaps = np.where(np.diff(stitched_t) > 0.4)[0]
    bounds = [0] + [int(g + 1) for g in gaps] + [len(stitched_t)]
    final_segments = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= 10:
            final_segments.append({
                "sector": int(stitched_sec[a]),
                "start_idx": int(a),
                "end_idx": int(b),
                "t_start": float(stitched_t[a]),
                "t_end": float(stitched_t[b - 1]),
                "n_points": int(b - a),
            })

    baseline_days = float(stitched_t[-1] - stitched_t[0])
    covered_days = sum(seg["t_end"] - seg["t_start"] for seg in final_segments)
    duty_cycle = covered_days / max(baseline_days, 1e-6)

    origins = [s["flux_origin"] for s in norm_sectors]
    primary_origin = max(set(origins), key=origins.count)
    needs_dilution = any(s["needs_dilution_corr"] for s in norm_sectors) if primary_origin != "PDCSAP" else False
    cs_vals = [s["crowdsap"] for s in norm_sectors if math.isfinite(s["crowdsap"])]
    median_crowdsap = float(np.median(cs_vals)) if cs_vals else 1.0

    exact_one_count = int(np.sum(stitched_f == 1.0))

    return PreprocessedLightCurve(
        tic_id=int(tic_id),
        time=stitched_t,
        flux=stitched_f,
        flux_err=stitched_fe,
        sector_arr=stitched_sec,
        segments=final_segments,
        raw_time=all_raw_t,
        raw_flux=all_raw_f,
        sector_meta=sector_meta,
        rotation_info=rot_info,
        flux_origin=primary_origin,
        needs_dilution_corr=needs_dilution,
        median_crowdsap=median_crowdsap,
        n_flares_clipped=total_flares,
        n_scatter_masked=total_scatter,
        n_edge_trimmed=total_edge,
        exact_one_count=exact_one_count,
        baseline_days=baseline_days,
        duty_cycle=duty_cycle,
    )

"""Pixel-level vetting: TPF difference image, flux-weighted centroid shift, aperture halo/core ratio, and TIC neighbor BEB check."""

import logging
import math

import astropy.units as u
import lightkurve as lk
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.stats import mad_std
from astroquery.mast import Catalogs

from .utils import run_with_timeout

log = logging.getLogger("tess_hunter")
TESS_PIXEL_SCALE_ARCSEC = 21.0


def _query_beb_neighbors(ra, dec, target_tic, target_tmag, depth, timeout_sec=60):
    """Query nearby TIC stars within 105 arcsec capable of causing the observed transit depth as a BEB."""
    if not (math.isfinite(ra) and math.isfinite(dec) and math.isfinite(target_tmag) and depth > 0):
        return [], 0, None

    # A 100% eclipsing binary neighbor at delta_mag produces apparent depth <= 0.5 * 10^(-0.4 * delta_mag)
    max_delta_mag = -2.5 * math.log10(max(2.0 * depth, 1e-6)) + 0.5
    max_neighbor_tmag = target_tmag + max(0.5, max_delta_mag)

    coord = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg)
    tbl = run_with_timeout(Catalogs.query_region, timeout_sec, coord, radius=105.0 * u.arcsec, catalog="Tic")
    df = tbl.to_pandas()
    if df.empty or "ID" not in df.columns:
        return [], 0, None

    df["ID"] = df["ID"].astype(int)
    df = df[df["ID"] != int(target_tic)].copy()
    if df.empty:
        return [], 0, None

    n_coords = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg)
    df["sep_arcsec"] = coord.separation(n_coords).arcsec

    neighbors = []
    beb_seps = []
    for _, r in df.sort_values("sep_arcsec").head(25).iterrows():
        ntmag = float(r["Tmag"]) if np.isfinite(r["Tmag"]) else 99.0
        can_beb = ntmag <= max_neighbor_tmag
        if can_beb:
            beb_seps.append(float(r["sep_arcsec"]))
        neighbors.append({
            "ID": int(r["ID"]),
            "ra": float(r["ra"]),
            "dec": float(r["dec"]),
            "Tmag": ntmag,
            "sep_arcsec": round(float(r["sep_arcsec"]), 2),
            "beb_capable": bool(can_beb),
        })

    nearest_beb = round(min(beb_seps), 2) if beb_seps else None
    return neighbors, len(beb_seps), nearest_beb


def _analyze_single_tpf(tpf, period, t0, duration):
    """Compute difference image, flux-weighted centroid shift, and halo/core aperture ratio on one TPF."""
    time = np.asarray(tpf.time.value, dtype=float)
    flux_cube = np.asarray(tpf.flux.value, dtype=float)  # (N, rows, cols)
    if flux_cube.ndim != 3 or len(time) < 50:
        return None

    # Clean invalid frames
    frame_ok = np.isfinite(time) & np.all(np.isfinite(flux_cube), axis=(1, 2))
    time = time[frame_ok]
    flux_cube = flux_cube[frame_ok]
    if len(time) < 50:
        return None

    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    in_mask = np.abs(phase) <= (0.5 * duration)
    oot_mask = (np.abs(phase) >= 1.2 * duration) & (np.abs(phase) <= 3.5 * duration)
    if in_mask.sum() < 4 or oot_mask.sum() < 12:
        return None

    oot_med_img = np.nanmedian(flux_cube[oot_mask], axis=0)
    in_med_img = np.nanmedian(flux_cube[in_mask], axis=0)
    diff_img = oot_med_img - in_med_img  # positive at pixels that dimmed during transit

    # Baseline aperture mask
    ap_mask = np.asarray(tpf.pipeline_mask, dtype=bool) if getattr(tpf, "pipeline_mask", None) is not None else None
    if ap_mask is None or ap_mask.shape != oot_med_img.shape or not ap_mask.any():
        # Central 3x3 mask
        ap_mask = np.zeros_like(oot_med_img, dtype=bool)
        cy, cx = oot_med_img.shape[0] // 2, oot_med_img.shape[1] // 2
        ap_mask[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = True

    # Flux-weighted centroids of OOT image vs Difference image within pipeline aperture
    # (Avoid 1-pixel outer sky-ring noise rectification which pulls low-SNR planet centroids)
    yy, xx = np.indices(oot_med_img.shape)
    sky_floor = np.nanpercentile(oot_med_img, 10)
    oot_clean = np.maximum(oot_med_img - sky_floor, 0.0)

    # Dilate aperture by 1 pixel ONLY for the halo-vs-core aperture depth check
    weight_mask = ap_mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(np.roll(ap_mask, dy, axis=0), dx, axis=1)
            weight_mask |= shifted

    # Restrict centroid weights to pixels with meaningful stellar flux / transit signal inside aperture
    oot_ap = oot_clean * ap_mask
    diff_ap = np.maximum(diff_img, 0.0) * ap_mask
    oot_thresh = 0.05 * float(np.max(oot_ap)) if np.max(oot_ap) > 0 else 0.0
    diff_thresh = 0.15 * float(np.max(diff_ap)) if np.max(diff_ap) > 0 else 0.0

    oot_w = np.where(oot_ap >= oot_thresh, oot_ap, 0.0)
    diff_w = np.where(diff_ap >= diff_thresh, diff_ap, 0.0)

    if oot_w.sum() <= 0 or diff_w.sum() <= 0:
        return None

    cx_oot = float(np.sum(xx * oot_w) / np.sum(oot_w))
    cy_oot = float(np.sum(yy * oot_w) / np.sum(oot_w))
    cx_diff = float(np.sum(xx * diff_w) / np.sum(diff_w))
    cy_diff = float(np.sum(yy * diff_w) / np.sum(diff_w))

    shift_pix = math.hypot(cx_diff - cx_oot, cy_diff - cy_oot)
    shift_arcsec = shift_pix * TESS_PIXEL_SCALE_ARCSEC

    # Estimate centroid uncertainty via OOT frame-to-frame scatter
    oot_frames = flux_cube[oot_mask]
    oot_cxs, oot_cys = [], []
    step = max(1, len(oot_frames) // 40)
    for fr in oot_frames[::step]:
        fr_ap = np.maximum(fr - sky_floor, 0.0) * ap_mask
        w_fr = np.where(fr_ap >= oot_thresh, fr_ap, 0.0)
        if w_fr.sum() > 0:
            oot_cxs.append(float(np.sum(xx * w_fr) / np.sum(w_fr)))
            oot_cys.append(float(np.sum(yy * w_fr) / np.sum(w_fr)))
    if len(oot_cxs) >= 5:
        c_err_pix = math.hypot(
            max(float(mad_std(oot_cxs)), 0.02) / math.sqrt(max(in_mask.sum(), 1)),
            max(float(mad_std(oot_cys)), 0.02) / math.sqrt(max(in_mask.sum(), 1)),
        )
    else:
        c_err_pix = 0.08
    shift_sigma = shift_pix / max(c_err_pix, 0.03)

    # Halo vs Core aperture depth check
    peak_y, peak_x = np.unravel_index(np.argmax(oot_clean * ap_mask), oot_clean.shape)
    core_mask = np.zeros_like(ap_mask, dtype=bool)
    core_mask[max(0, peak_y - 1):peak_y + 2, max(0, peak_x - 1):peak_x + 2] = True
    halo_mask = weight_mask.copy()

    def _ap_depth(mask):
        lc_flux = np.sum(flux_cube[:, mask], axis=1)
        oot_vals = lc_flux[oot_mask]
        in_vals = lc_flux[in_mask]
        med_oot = float(np.nanmedian(oot_vals))
        med_in = float(np.nanmedian(in_vals))
        d = (med_oot - med_in) / max(med_oot, 1e-6)
        noise = max(float(mad_std(oot_vals / max(med_oot, 1e-6))), 1e-5)
        err = noise * math.sqrt(1.0 / max(in_mask.sum(), 1) + 1.0 / max(oot_mask.sum(), 1))
        return d, err

    d_core, err_core = _ap_depth(core_mask)
    d_halo, err_halo = _ap_depth(halo_mask)
    halo_ratio = (d_halo / d_core) if d_core > 1e-5 else 1.0
    diff_hd = d_halo - d_core
    halo_sigma = diff_hd / max(math.sqrt(err_core ** 2 + err_halo ** 2), 1e-6)

    return {
        "sector": int(getattr(tpf, "sector", -1)),
        "oot_img": oot_med_img,
        "diff_img": diff_img,
        "ap_mask": ap_mask,
        "wcs": getattr(tpf, "wcs", None),
        "oot_centroid": (cx_oot, cy_oot),
        "diff_centroid": (cx_diff, cy_diff),
        "centroid_shift_arcsec": float(shift_arcsec),
        "centroid_shift_sigma": float(shift_sigma),
        "core_depth": float(d_core),
        "halo_depth": float(d_halo),
        "halo_core_ratio": float(halo_ratio),
        "halo_core_sigma": float(halo_sigma),
    }


def run_pixel_vetting(tic_id, cand, star_row, config):
    """
    Download 1-2 TPFs (SPOC 120s or TESScut FFI fallback) and verify transit is on-target
    via difference imaging, centroid offset, halo/core aperture ratio, and TIC neighbor BEB search.
    """
    period = float(cand["period_d"])
    t0 = float(cand["t0_btjd"])
    duration = float(cand["duration_d"])
    depth = float(cand["depth"])

    ra = float(star_row.get("ra", np.nan)) if isinstance(star_row, dict) else float(getattr(star_row, "ra", np.nan))
    dec = float(star_row.get("dec", np.nan)) if isinstance(star_row, dict) else float(getattr(star_row, "dec", np.nan))
    tmag = float(star_row.get("Tmag", np.nan)) if isinstance(star_row, dict) else float(getattr(star_row, "Tmag", np.nan))

    neighbors, n_beb, nearest_beb = [], 0, None
    try:
        neighbors, n_beb, nearest_beb = _query_beb_neighbors(ra, dec, tic_id, tmag, depth, timeout_sec=45)
    except Exception as e:
        log.warning(f"  TIC {tic_id}: neighbor query failed ({e})")

    max_tpf = int(config.get("pixel_vet_max_sectors", 2))
    dl_kwargs = {"quality_bitmask": config.get("quality_bitmask", "hard")}
    if config.get("mast_cache_dir"):
        dl_kwargs["download_dir"] = config["mast_cache_dir"]

    tpfs = None
    try:
        sr = run_with_timeout(
            lk.search_targetpixelfile,
            config.get("search_timeout_sec", 120),
            f"TIC {tic_id}", mission="TESS", author="SPOC", exptime=120,
        )
        if sr is not None and len(sr) > 0:
            tpfs = run_with_timeout(sr[:max_tpf].download_all, config.get("download_timeout_sec", 300), **dl_kwargs)
        else:
            sr_cut = run_with_timeout(
                lk.search_tesscut,
                config.get("search_timeout_sec", 120),
                f"TIC {tic_id}",
            )
            if sr_cut is not None and len(sr_cut) > 0:
                tpfs = run_with_timeout(sr_cut[:1].download_all, config.get("download_timeout_sec", 300), cutout_size=11)
    except Exception as e:
        log.warning(f"  TIC {tic_id}: pixel TPF download failed ({e})")

    tpf_results = []
    if tpfs:
        for tpf in tpfs:
            try:
                res = _analyze_single_tpf(tpf, period, t0, duration)
                if res is not None:
                    tpf_results.append(res)
            except Exception as e:
                log.warning(f"  TIC {tic_id}: TPF analysis failed ({e})")

    if not tpf_results:
        return {
            "status": "NO_TPF",
            "centroid_shift_arcsec": None,
            "centroid_shift_sigma": None,
            "halo_core_ratio": None,
            "halo_core_sigma": None,
            "n_beb_capable_neighbors": n_beb,
            "nearest_beb_neighbor_arcsec": nearest_beb,
            "neighbors": neighbors,
            "plot_data": None,
            "flags": [],
            "warnings": ["BEB_CAPABLE_NEIGHBOR"] if n_beb > 0 else [],
        }

    med_shift = float(np.median([r["centroid_shift_arcsec"] for r in tpf_results]))
    med_shift_sig = float(np.median([r["centroid_shift_sigma"] for r in tpf_results]))
    med_halo = float(np.median([r["halo_core_ratio"] for r in tpf_results]))
    med_halo_sig = float(np.median([r["halo_core_sigma"] for r in tpf_results]))

    flags = []
    warnings = []
    # 10.5 arcsec = 0.5 TESS pixel; flag hard BEB only above 0.5 pixel & 4 sigma
    if med_shift > 10.5 and med_shift_sig > 4.0:
        flags.append("CENTROID_OFFSET_BEB")
    elif med_shift > 6.5 and med_shift_sig > 3.0:
        warnings.append("MARGINAL_CENTROID_SHIFT")

    if med_halo > 1.25 and med_halo_sig > 2.5:
        flags.append("APERTURE_DEPTH_INCREASE_BEB")

    if n_beb > 0:
        warnings.append("BEB_CAPABLE_NEIGHBOR")

    # Project neighbors into pixel coords on the first TPF for diagnostic plotting
    plot_data = tpf_results[0]
    wcs = plot_data.get("wcs")
    pix_neighbors = []
    if wcs is not None and neighbors:
        try:
            coords = SkyCoord(ra=[n["ra"] for n in neighbors] * u.deg, dec=[n["dec"] for n in neighbors] * u.deg)
            px, py = wcs.world_to_pixel(coords)
            for n, x, y in zip(neighbors, px, py):
                if np.isfinite(x) and np.isfinite(y):
                    item = dict(n)
                    item["px"] = float(x)
                    item["py"] = float(y)
                    pix_neighbors.append(item)
        except Exception:
            pass
    plot_data["pix_neighbors"] = pix_neighbors

    return {
        "status": "OK",
        "centroid_shift_arcsec": round(med_shift, 2),
        "centroid_shift_sigma": round(med_shift_sig, 2),
        "halo_core_ratio": round(med_halo, 3),
        "halo_core_sigma": round(med_halo_sig, 2),
        "n_beb_capable_neighbors": int(n_beb),
        "nearest_beb_neighbor_arcsec": nearest_beb,
        "neighbors": neighbors,
        "plot_data": plot_data,
        "flags": flags,
        "warnings": warnings,
    }

"""10-point photometric vetting suite, physical radius/HZ evaluation, composite scoring, and disposition logic."""

import math
import numpy as np
from astropy.stats import mad_std
from scipy.stats import chi2

from .utils import (
    circular_transit_duration_days,
    derive_planet_properties,
    estimate_stellar_mass,
    predict_upcoming_transits_utc,
)

HARD_EB_FLAGS = {"ODD_EVEN_MISMATCH", "SECONDARY_ECLIPSE", "RADIUS_TOO_LARGE_EB"}
HARD_BEB_FLAGS = {"CENTROID_OFFSET_BEB", "APERTURE_DEPTH_INCREASE_BEB", "SECTOR_DEPTH_MISMATCH"}
HARD_SYS_FLAGS = {"SINGLE_EVENT_DOMINATED", "GAP_EDGE_DOMINATED"}


def _safe_float(val, default=np.nan):
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _measure_transit_census(time, flux, flux_err, sector_arr, period, t0, duration):
    """Evaluate every predicted transit epoch falling inside the observed data."""
    if not (math.isfinite(period) and period > 0 and math.isfinite(duration) and duration > 0):
        return [], 0, 0.0

    k_min = int(math.floor((time.min() - t0) / period)) - 1
    k_max = int(math.ceil((time.max() - t0) / period)) + 1

    half_dur = 0.5 * duration
    oot_lo = 1.2 * duration
    oot_hi = 3.5 * duration

    events = []
    for k in range(k_min, k_max + 1):
        tc = t0 + k * period
        if tc < time.min() - half_dur or tc > time.max() + half_dur:
            continue
        in_mask = np.abs(time - tc) <= half_dur
        oot_mask = (np.abs(time - tc) >= oot_lo) & (np.abs(time - tc) <= oot_hi)
        if in_mask.sum() < 4 or oot_mask.sum() < 6:
            continue

        oot_vals = flux[oot_mask]
        in_vals = flux[in_mask]
        oot_med = float(np.nanmedian(oot_vals))
        in_med = float(np.nanmedian(in_vals))
        depth_k = oot_med - in_med
        local_scatter = max(
            float(mad_std(oot_vals - oot_med, ignore_nan=True)),
            float(np.nanmedian(flux_err[in_mask])),
            1e-5,
        )
        err_in = local_scatter / math.sqrt(in_mask.sum())
        err_oot = local_scatter / math.sqrt(oot_mask.sum())
        # Include 3% relative systematic floor (detrending/rotation residual) so high-SNR planets don't false-flag
        sys_floor = 0.03 * max(abs(depth_k), 1e-4)
        depth_err_k = max(math.sqrt(err_in ** 2 + err_oot ** 2 + sys_floor ** 2), 1e-6)
        snr_k = depth_k / depth_err_k
        dchi2_k = max(0.0, depth_k / depth_err_k) ** 2 if depth_k > 0 else 0.0

        sec_vals = sector_arr[in_mask]
        sec_mode = int(np.median(sec_vals)) if len(sec_vals) > 0 else -1
        events.append({
            "epoch": int(k),
            "tc_btjd": float(tc),
            "sector": sec_mode,
            "n_in": int(in_mask.sum()),
            "depth": float(depth_k),
            "depth_err": float(depth_err_k),
            "snr": float(snr_k),
            "delta_chi2": float(dchi2_k),
        })

    n_obs = len(events)
    tot_chi2 = sum(e["delta_chi2"] for e in events)
    max_frac = max((e["delta_chi2"] for e in events), default=0.0) / tot_chi2 if tot_chi2 > 0 else 1.0
    return events, n_obs, float(max_frac)


def _gap_edge_fraction(time, segments, period, t0, duration):
    """Fraction of in-transit points lying within 0.20 days of any continuous segment edge."""
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    in_tr = np.abs(phase) <= (0.5 * duration)
    if not in_tr.any() or not segments:
        return 0.0
    t_in = time[in_tr]
    near_edge = np.zeros(len(t_in), dtype=bool)
    for seg in segments:
        near_edge |= (np.abs(t_in - seg["t_start"]) <= 0.20) | (np.abs(t_in - seg["t_end"]) <= 0.20)
    return float(near_edge.mean())


def _odd_even_statistical_test(events):
    """
    Inverse-variance weighted odd vs. even transit depth comparison incorporating
    empirical transit-to-transit scatter (spot/detrending noise) to avoid false EB
    flags on high-SNR planets around active stars.
    """
    odd_ev = [e for e in events if e["epoch"] % 2 != 0]
    even_ev = [e for e in events if e["epoch"] % 2 == 0]
    if not odd_ev or not even_ev:
        return None, None, None, False

    def _wmean(evs):
        w = np.array([1.0 / max(e["depth_err"] ** 2, 1e-12) for e in evs])
        d = np.array([e["depth"] for e in evs])
        mean_d = float(np.sum(w * d) / np.sum(w))
        formal_err = float(math.sqrt(1.0 / np.sum(w)))
        emp_err = float(np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) >= 2 else 0.0
        err_d = math.hypot(formal_err, emp_err)
        return mean_d, err_d

    odd_d, odd_err = _wmean(odd_ev)
    even_d, even_err = _wmean(even_ev)
    comb_err = max(math.sqrt(odd_err ** 2 + even_err ** 2), 1e-7)
    sigma = abs(odd_d - even_d) / comb_err
    rel_diff = abs(odd_d - even_d) / max(abs(odd_d), abs(even_d), 1e-6)
    flag = bool(sigma > 3.5 and rel_diff > 0.15)
    return float(odd_d), float(even_d), float(sigma), flag


def _secondary_eclipse_scan(time, flux, flux_err, period, t0, duration):
    """
    Scan phase [0.08, 0.92] (primary transit at 0.0) using a sliding box of width duration
    to detect secondary eclipses characteristic of eclipsing binaries.
    """
    phase = ((time - t0) % period) / period  # [0, 1), primary at 0/1
    dur_phase = min(0.15, max(0.01, duration / period))
    oot_mask = (phase > max(0.08, 1.5 * dur_phase)) & (phase < min(0.92, 1.0 - 1.5 * dur_phase))
    if oot_mask.sum() < 20:
        return None, None, 0.0

    ph_oot = phase[oot_mask]
    fl_oot = flux[oot_mask]
    fe_oot = flux_err[oot_mask]
    oot_med = float(np.nanmedian(fl_oot))
    global_noise = max(float(mad_std(fl_oot - oot_med, ignore_nan=True)), 1e-5)

    best_snr = 0.0
    best_phase = 0.5
    best_depth = 0.0
    grid = np.linspace(max(0.09, 1.5 * dur_phase), min(0.91, 1.0 - 1.5 * dur_phase), 90)
    half_w = 0.5 * dur_phase

    for p_center in grid:
        in_sec = np.abs(ph_oot - p_center) <= half_w
        if in_sec.sum() < 5:
            continue
        d_sec = oot_med - float(np.nanmedian(fl_oot[in_sec]))
        if d_sec <= 0:
            continue
        err_sec = max(float(np.nanmedian(fe_oot[in_sec])) / math.sqrt(in_sec.sum()), global_noise / math.sqrt(in_sec.sum()))
        snr = d_sec / max(err_sec, 1e-6)
        if snr > best_snr:
            best_snr = float(snr)
            best_phase = float(p_center)
            best_depth = float(d_sec)

    return round(best_phase, 4), round(best_depth, 6), round(best_snr, 2)


def _estimate_v_shape(time, flux, period, t0, duration, depth):
    """
    Estimate transit V-shapedness: compare inner core depth (|phase_t| < 0.18*dur)
    vs outer ingress/egress shoulders (0.25*dur < |phase_t| < 0.45*dur).
    Box/U-shaped planets have core ~ shoulder (metric ~ 0.0-0.4); V-shaped grazing EBs > 0.70.
    """
    if depth <= 0 or duration <= 0:
        return 0.0
    phase_t = (time - t0 + 0.5 * period) % period - 0.5 * period
    core = np.abs(phase_t) <= (0.18 * duration)
    wing = (np.abs(phase_t) >= 0.26 * duration) & (np.abs(phase_t) <= 0.45 * duration)
    if core.sum() < 4 or wing.sum() < 4:
        return 0.0
    d_core = 1.0 - float(np.nanmedian(flux[core]))
    d_wing = 1.0 - float(np.nanmedian(flux[wing]))
    if d_core <= 0:
        return 0.0
    return float(max(0.0, min(1.5, (d_core - d_wing) / max(d_core, 1e-6))))


def _sector_depth_consistency(events):
    """Test whether measured transit depth varies significantly across sectors (BEB/blending indicator)."""
    by_sec = {}
    for e in events:
        if e["sector"] >= 0:
            by_sec.setdefault(e["sector"], []).append(e)
    if len(by_sec) < 2:
        return [], 1.0

    sec_stats = []
    for sec in sorted(by_sec):
        evs = by_sec[sec]
        w = np.array([1.0 / max(e["depth_err"] ** 2, 1e-12) for e in evs])
        d = np.array([e["depth"] for e in evs])
        mean_d = float(np.sum(w * d) / np.sum(w))
        err_d = float(math.sqrt(1.0 / np.sum(w)))
        sec_stats.append({"sector": int(sec), "depth": mean_d, "depth_err": err_d, "n_transits": len(evs)})

    w_all = np.array([1.0 / max(s["depth_err"] ** 2, 1e-12) for s in sec_stats])
    d_all = np.array([s["depth"] for s in sec_stats])
    grand_mean = float(np.sum(w_all * d_all) / np.sum(w_all))
    chi2_val = float(np.sum(w_all * ((d_all - grand_mean) ** 2)))
    dof = len(sec_stats) - 1
    p_val = float(chi2.sf(chi2_val, dof)) if dof > 0 else 1.0
    return sec_stats, p_val


def vet_periodic_candidate(cand, pre_lc, star_row, config):
    """Run all 10 photometric vetting checks and derive physical planet properties."""
    period = float(cand["period_d"])
    t0 = float(cand["t0_btjd"])
    duration = float(cand["duration_d"])
    depth = float(cand["depth"])

    time = pre_lc.time
    flux = pre_lc.flux
    flux_err = pre_lc.flux_err

    events, n_obs, max_single_frac = _measure_transit_census(
        time, flux, flux_err, pre_lc.sector_arr, period, t0, duration
    )
    gap_frac = _gap_edge_fraction(time, pre_lc.segments, period, t0, duration)
    odd_d, even_d, odd_even_sigma, odd_even_flag = _odd_even_statistical_test(events)
    sec_phase, sec_depth, sec_snr = _secondary_eclipse_scan(time, flux, flux_err, period, t0, duration)
    v_shape = _estimate_v_shape(time, flux, period, t0, duration, depth)
    sector_depths, sector_p_val = _sector_depth_consistency(events)

    # Physical radius & properties (do NOT double-correct PDCSAP)
    contratio = _safe_float(star_row.get("contratio") if isinstance(star_row, dict) else getattr(star_row, "contratio", 0.0), 0.0)
    if not math.isfinite(contratio) or contratio < 0:
        contratio = 0.0
    dilution_factor = (1.0 + contratio) if pre_lc.needs_dilution_corr else 1.0
    depth_err = float(np.median([e["depth_err"] for e in events])) if events else None

    phys = derive_planet_properties(depth, period, star_row, dilution_factor=dilution_factor, depth_err=depth_err)

    r_star = _safe_float(star_row.get("rad") if isinstance(star_row, dict) else getattr(star_row, "rad", 0.5), 0.5)
    m_star = estimate_stellar_mass(star_row)
    t_circ = circular_transit_duration_days(period, r_star, m_star)
    dur_ratio = float(duration / t_circ) if (math.isfinite(t_circ) and t_circ > 0) else None

    flags = []
    warnings = []

    # 1. Single-event dominance
    if n_obs < 2 or (n_obs >= 2 and max_single_frac > 0.62 and n_obs >= 3) or (n_obs == 2 and max_single_frac > 0.80):
        flags.append("SINGLE_EVENT_DOMINATED")

    # 2. Gap-edge proximity
    if gap_frac > 0.50:
        flags.append("GAP_EDGE_DOMINATED")
    elif gap_frac > 0.25:
        warnings.append("GAP_EDGE_PARTIAL")

    # 3. Odd-even depth mismatch
    if odd_even_flag:
        flags.append("ODD_EVEN_MISMATCH")

    # 4. Secondary eclipse check (compare against generous reflected+thermal upper limit)
    a_over_rs = phys.get("a_over_rstar") or 20.0
    rp_over_rs = math.sqrt(max(depth, 1e-6))
    planet_sec_limit = max(0.00018, 2.0 * ((rp_over_rs / max(a_over_rs, 2.0)) ** 2) + 0.0002)
    if sec_snr >= 4.0 and sec_depth is not None and sec_depth > planet_sec_limit:
        flags.append("SECONDARY_ECLIPSE")

    # 5. Radius & grazing shape
    rp = phys.get("rp_rearth")
    if rp is not None:
        if rp > 22.0:
            flags.append("RADIUS_TOO_LARGE_EB")
        elif rp > 15.0:
            warnings.append("INFLATED_OR_GRAZING")
    if v_shape > 0.72:
        warnings.append("V_SHAPED_TRANSIT")

    # 6. Duration ratio
    if dur_ratio is not None:
        if dur_ratio < 0.20 or dur_ratio > 2.2:
            warnings.append("DURATION_ANOMALY")

    # 7. Stellar rotation alias
    rot_p = pre_lc.rotation_info.get("rot_period_d")
    rot_pow = pre_lc.rotation_info.get("rot_ls_power", 0.0)
    if rot_p is not None and rot_pow > 0.12:
        for mult in (0.5, 1.0, 2.0):
            if abs(period - mult * rot_p) / max(mult * rot_p, 1e-6) < 0.03:
                warnings.append("ROTATION_ALIAS")
                break

    # 8. Spacecraft orbital alias
    in_sc_band = (
        (13.3 <= period <= 14.1)
        or (6.7 <= period <= 7.0)
        or (26.8 <= period <= 28.0)
    )
    if in_sc_band and gap_frac > 0.25:
        flags.append("SPACECRAFT_ALIAS_RISK")
    elif in_sc_band:
        warnings.append("NEAR_SPACECRAFT_PERIOD")

    # 9. Sector depth consistency (require both statistical significance and >35% fractional swing)
    if len(sector_depths) >= 2 and sector_p_val < 0.001:
        sec_d_vals = [s["depth"] for s in sector_depths]
        mean_sec_d = max(float(np.mean(sec_d_vals)), 1e-5)
        rel_swing = (max(sec_d_vals) - min(sec_d_vals)) / mean_sec_d
        if rel_swing > 0.35:
            flags.append("SECTOR_DEPTH_MISMATCH")

    # 10. Exact 1.0 sanity check
    if pre_lc.exact_one_count > max(10, 0.002 * len(time)):
        warnings.append("EXACT_ONE_ARTIFACT")

    vet = {
        "n_transits_observed": int(n_obs),
        "max_single_event_fraction": round(float(max_single_frac), 4),
        "gap_edge_in_transit_frac": round(float(gap_frac), 4),
        "odd_depth": round(odd_d, 6) if odd_d is not None else None,
        "even_depth": round(even_d, 6) if even_d is not None else None,
        "odd_even_sigma": round(odd_even_sigma, 2) if odd_even_sigma is not None else None,
        "odd_even_flag": bool(odd_even_flag),
        "secondary_phase": sec_phase,
        "secondary_depth": sec_depth,
        "secondary_snr": sec_snr,
        "v_shape_metric": round(float(v_shape), 3),
        "duration_to_circ_ratio": round(float(dur_ratio), 3) if dur_ratio is not None else None,
        "sector_depth_p_value": round(float(sector_p_val), 5),
        "sector_depths": sector_depths,
        "transit_events": events,
        "dilution_factor_applied": round(float(dilution_factor), 4),
        "exact_one_count": int(pre_lc.exact_one_count),
        "flags": flags,
        "warnings": warnings,
    }
    vet.update(phys)
    vet["upcoming_transits_utc"] = predict_upcoming_transits_utc(t0, period, duration, n_events=6)
    return vet


def finalize_vetting_score(vet, cand, star_row, pixel_vet=None):
    """
    Merge optional pixel_vet metrics into vet, compute composite 0-100 discovery_score,
    and assign final disposition.
    """
    flags = list(vet.get("flags", []))
    warnings = list(vet.get("warnings", []))

    if pixel_vet:
        vet.update({
            "pixel_vet_ran": True,
            "centroid_shift_arcsec": pixel_vet.get("centroid_shift_arcsec"),
            "centroid_shift_sigma": pixel_vet.get("centroid_shift_sigma"),
            "halo_core_ratio": pixel_vet.get("halo_core_ratio"),
            "halo_core_sigma": pixel_vet.get("halo_core_sigma"),
            "n_beb_capable_neighbors": pixel_vet.get("n_beb_capable_neighbors"),
            "nearest_beb_neighbor_arcsec": pixel_vet.get("nearest_beb_neighbor_arcsec"),
        })
        for f in pixel_vet.get("flags", []):
            if f not in flags:
                flags.append(f)
        for w in pixel_vet.get("warnings", []):
            if w not in warnings:
                warnings.append(w)
    else:
        vet.setdefault("pixel_vet_ran", False)

    vet["flags"] = flags
    vet["warnings"] = warnings

    sde = float(cand.get("sde", 0.0) or 0.0)
    n_obs = int(vet.get("n_transits_observed", 0) or 0)
    max_single = float(vet.get("max_single_event_fraction", 1.0) or 1.0)
    rp = vet.get("rp_rearth")

    # 1. Signal strength (0-40 pts)
    sde_pts = max(0.0, min(40.0, (sde - 5.0) * (40.0 / 10.0)))

    # 2. Repeatability / transit count (0-20 pts)
    count_pts = min(12.0, n_obs * 3.0)
    evenness_pts = max(0.0, 8.0 * (1.0 - max(0.0, max_single - 0.30) / 0.70)) if n_obs >= 2 else 0.0
    repeat_pts = count_pts + evenness_pts

    # 3. Photometric cleanliness (0-25 pts)
    clean_pts = 25.0
    if "INFLATED_OR_GRAZING" in warnings:
        clean_pts -= 8.0
    if "V_SHAPED_TRANSIT" in warnings:
        clean_pts -= 6.0
    if "DURATION_ANOMALY" in warnings:
        clean_pts -= 6.0
    if "ROTATION_ALIAS" in warnings:
        clean_pts -= 12.0
    if "GAP_EDGE_PARTIAL" in warnings:
        clean_pts -= 6.0
    if "NEAR_SPACECRAFT_PERIOD" in warnings:
        clean_pts -= 5.0
    clean_pts = max(0.0, clean_pts)

    # 4. Pixel & crowding confirmation (0-15 pts)
    if pixel_vet and pixel_vet.get("status") == "OK":
        pixel_pts = 15.0
        if (pixel_vet.get("n_beb_capable_neighbors") or 0) > 0:
            pixel_pts -= 4.0
    else:
        pixel_pts = 8.0  # neutral when pixel vetting not run

    raw_score = sde_pts + repeat_pts + clean_pts + pixel_pts

    # Hard false-positive penalties
    has_eb = any(f in HARD_EB_FLAGS for f in flags)
    has_beb = any(f in HARD_BEB_FLAGS for f in flags)
    has_sys = any(f in HARD_SYS_FLAGS for f in flags) or ("SPACECRAFT_ALIAS_RISK" in flags)
    has_rot = ("ROTATION_ALIAS" in warnings) and sde < 10.0

    if has_eb or has_beb or has_sys:
        raw_score = min(raw_score, 32.0)
    elif has_rot:
        raw_score = min(raw_score, 42.0)

    score = round(max(0.0, min(100.0, raw_score)), 1)
    vet["discovery_score"] = score

    # Final disposition
    if sde < 6.5 and not (n_obs >= 3 and sde >= 6.0):
        disposition = "SUBTHRESHOLD_NO_SIGNAL"
    elif has_eb:
        disposition = "LIKELY_ECLIPSING_BINARY"
    elif has_beb:
        disposition = "LIKELY_BACKGROUND_EB"
    elif has_sys:
        disposition = "SYSTEMATIC_OR_ALIAS"
    elif has_rot:
        disposition = "STELLAR_ROTATION_FP"
    elif score >= 75.0 and sde >= 8.5 and n_obs >= 3 and (rp is None or rp < 15.0):
        disposition = "TIER_1_STRONG_CANDIDATE"
    elif score >= 55.0 and sde >= 7.0 and n_obs >= 2:
        disposition = "TIER_2_PROMISING_CANDIDATE"
    else:
        disposition = "SUBTHRESHOLD_NO_SIGNAL"

    vet["disposition"] = disposition
    return vet


def vet_single_transit_candidate(ev, pre_lc, star_row, config):
    """Build vetting & physical properties summary for an isolated single-transit event."""
    depth = float(ev["depth"])
    dur = float(ev["duration_d"])
    p_nom = float(ev.get("implied_period_nom_d") or 30.0)
    contratio = _safe_float(star_row.get("contratio") if isinstance(star_row, dict) else getattr(star_row, "contratio", 0.0), 0.0)
    if not math.isfinite(contratio) or contratio < 0:
        contratio = 0.0
    dilution_factor = (1.0 + contratio) if pre_lc.needs_dilution_corr else 1.0

    phys = derive_planet_properties(depth, p_nom, star_row, dilution_factor=dilution_factor)
    rp = phys.get("rp_rearth")
    flags = []
    warnings = ["SINGLE_TRANSIT_UNCONFIRMED_PERIOD"]
    if rp is not None and rp > 22.0:
        flags.append("RADIUS_TOO_LARGE_EB")

    snr = float(ev["snr"])
    score = round(max(0.0, min(85.0, 45.0 + min(30.0, (snr - 8.0) * 3.0))), 1)
    if flags:
        disposition = "LIKELY_ECLIPSING_BINARY"
        score = min(score, 30.0)
    else:
        disposition = "SINGLE_TRANSIT_CANDIDATE"

    vet = {
        "n_transits_observed": 1,
        "max_single_event_fraction": 1.0,
        "gap_edge_in_transit_frac": 0.0,
        "odd_depth": None,
        "even_depth": None,
        "odd_even_sigma": None,
        "odd_even_flag": False,
        "secondary_phase": None,
        "secondary_depth": None,
        "secondary_snr": 0.0,
        "v_shape_metric": 0.0,
        "duration_to_circ_ratio": 1.0,
        "sector_depth_p_value": 1.0,
        "sector_depths": [{"sector": ev.get("sector", -1), "depth": depth, "depth_err": depth / max(snr, 1.0), "n_transits": 1}],
        "transit_events": [{
            "epoch": 0,
            "tc_btjd": float(ev["t0_btjd"]),
            "sector": int(ev.get("sector", -1)),
            "n_in": int(ev.get("n_in_transit_pts", 10)),
            "depth": depth,
            "depth_err": depth / max(snr, 1.0),
            "snr": snr,
            "delta_chi2": snr ** 2,
        }],
        "dilution_factor_applied": round(float(dilution_factor), 4),
        "exact_one_count": int(pre_lc.exact_one_count),
        "flags": flags,
        "warnings": warnings,
        "pixel_vet_ran": False,
        "discovery_score": score,
        "disposition": disposition,
        "upcoming_transits_utc": [],
    }
    vet.update(phys)
    return vet

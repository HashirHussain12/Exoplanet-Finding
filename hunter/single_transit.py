"""Single-transit long-period exoplanet search on continuous orbit segments."""

import math
import numpy as np
from astropy.stats import mad_std
from scipy.ndimage import uniform_filter1d

from .utils import estimate_stellar_mass


def _estimate_period_from_duration(duration_d, star_row):
    """
    Estimate implied circular orbital period (min, nominal, max) from a single
    transit's duration T_14 using stellar density rho_* (Seager & Mallen-Ornelas 2003).
    """
    if not (math.isfinite(duration_d) and duration_d > 0):
        return None, None, None
    r_star = star_row.get("rad", 0.5) if isinstance(star_row, dict) else getattr(star_row, "rad", 0.5)
    try:
        r_star = float(r_star)
        if not math.isfinite(r_star) or r_star <= 0:
            r_star = 0.5
    except (TypeError, ValueError):
        r_star = 0.5
    m_star = estimate_stellar_mass(star_row)

    # T_14 ~ (R_* / (pi * a)) * P = 13 hr * (P/365d)^(1/3) * (R_*/M_*^(1/3))
    # => P_days ~ 365.25 * (T_hr / (13.0 * R_* / M_*^(1/3)))^3
    t_hr = duration_d * 24.0
    scale = 13.0 * r_star / (m_star ** (1.0 / 3.0))
    if scale <= 0:
        return None, None, None

    p_nom = 365.25 * ((t_hr / scale) ** 3)
    # Impact parameter b=0.7 shortens duration by sqrt(1-b^2)~0.71 => P can be ~2.8x larger
    p_min = max(10.0, 0.5 * p_nom)
    p_max = 3.0 * p_nom
    return round(float(p_min), 1), round(float(p_nom), 1), round(float(p_max), 1)


def search_single_transits(time, flux, flux_err, star_row, segments, min_snr=9.0):
    """
    Scan continuous orbit segments (after masking periodic detections) with matched
    box-car durations (1.2h to 10h) to uncover isolated long-period exoplanet transits.
    Rejects segment-edge artifacts, step jumps, and short cosmic-ray dropouts.
    """
    if len(time) < 100:
        return []

    durations_hr = [1.5, 2.5, 4.0, 6.0, 8.5]
    if not segments:
        gaps = np.where(np.diff(time) > 0.4)[0]
        bounds = [0] + [int(g + 1) for g in gaps] + [len(time)]
        segments = [{"start_idx": int(a), "end_idx": int(b), "sector": -1} for a, b in zip(bounds[:-1], bounds[1:])]

    events = []
    for seg in segments:
        a, b = seg["start_idx"], seg["end_idx"]
        ts = time[a:b]
        fs = flux[a:b]
        if len(ts) < 120 or (ts[-1] - ts[0]) < 2.0:
            continue

        dt = float(np.nanmedian(np.diff(ts)))
        if not math.isfinite(dt) or dt <= 0:
            continue
        seg_mad = max(float(mad_std(fs - 1.0, ignore_nan=True)), 1e-5)

        best_seg_ev = None
        for d_hr in durations_hr:
            dur_d = d_hr / 24.0
            win = max(5, int(round(dur_d / dt)))
            if win * 4 >= len(fs):
                continue

            # Moving mean depression depth relative to 1.0
            box_mean = uniform_filter1d(fs - 1.0, size=win, mode="nearest")
            snr_curve = (-box_mean) * math.sqrt(win) / seg_mad

            # Require >= 1.5 * duration buffer from segment boundaries
            margin = max(int(round(1.5 * dur_d / dt)), win)
            if margin * 2 >= len(ts):
                continue

            valid_slice = snr_curve[margin:-margin]
            if len(valid_slice) == 0:
                continue
            local_idx = int(np.argmax(valid_slice)) + margin
            peak_snr = float(snr_curve[local_idx])
            if peak_snr < min_snr:
                continue

            t0 = float(ts[local_idx])
            in_win = np.abs(ts - t0) <= (0.5 * dur_d)
            if in_win.sum() < 10:
                continue

            # Compare left vs right out-of-transit baselines to reject step discontinuities
            left_oot = (ts >= t0 - 3.5 * dur_d) & (ts < t0 - 0.75 * dur_d)
            right_oot = (ts > t0 + 0.75 * dur_d) & (ts <= t0 + 3.5 * dur_d)
            if left_oot.sum() < 10 or right_oot.sum() < 10:
                continue

            med_left = float(np.nanmedian(fs[left_oot]))
            med_right = float(np.nanmedian(fs[right_oot]))
            oot_err = seg_mad * math.sqrt(1.0 / left_oot.sum() + 1.0 / right_oot.sum())
            step_sigma = abs(med_left - med_right) / max(oot_err, 1e-6)
            if step_sigma > 2.5:
                continue

            oot_med = 0.5 * (med_left + med_right)
            depth = float(oot_med - np.nanmedian(fs[in_win]))
            if depth <= 0:
                continue

            # Reject asymmetric spikes/dropouts: first half vs second half of transit must agree
            in_t = ts[in_win]
            in_f = fs[in_win]
            first_half = in_f[in_t <= t0]
            second_half = in_f[in_t > t0]
            if len(first_half) < 4 or len(second_half) < 4:
                continue
            d1 = float(oot_med - np.nanmedian(first_half))
            d2 = float(oot_med - np.nanmedian(second_half))
            if min(d1, d2) <= 0 or abs(d1 - d2) > 0.65 * max(d1, d2):
                continue

            # Refine SNR using actual out-of-transit MAD
            actual_snr = depth * math.sqrt(in_win.sum()) / seg_mad
            if actual_snr < min_snr:
                continue

            p_min, p_nom, p_max = _estimate_period_from_duration(dur_d, star_row)
            ev = {
                "signal_type": "SINGLE_TRANSIT",
                "source": "SINGLE_TRANSIT",
                "sector": int(seg.get("sector", -1)),
                "t0_btjd": t0,
                "duration_d": dur_d,
                "depth": depth,
                "snr": float(actual_snr),
                "sde": float(actual_snr),
                "n_in_transit_pts": int(in_win.sum()),
                "step_sigma": round(float(step_sigma), 2),
                "implied_period_min_d": p_min,
                "implied_period_nom_d": p_nom,
                "implied_period_max_d": p_max,
                "period_d": p_nom if p_nom is not None else 30.0,
            }
            if best_seg_ev is None or ev["snr"] > best_seg_ev["snr"]:
                best_seg_ev = ev

        if best_seg_ev is not None:
            events.append(best_seg_ev)

    events.sort(key=lambda x: x["snr"], reverse=True)
    return events[:2]

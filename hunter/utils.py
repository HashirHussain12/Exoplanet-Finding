"""Shared helpers for timeouts, JSON serialization, limb darkening, and exoplanet astrophysics."""

import concurrent.futures
import math
import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.time import Time


def run_with_timeout(fn, timeout_sec, *args, **kwargs):
    """
    Execute fn(*args, **kwargs) in a worker thread with a hard wall-clock timeout.
    Uses executor.shutdown(wait=False) so stalled MAST calls do not block caller exit.
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args, **kwargs)
    try:
        result = future.result(timeout=timeout_sec)
        executor.shutdown(wait=False)
        return result
    except concurrent.futures.TimeoutError:
        executor.shutdown(wait=False)
        raise TimeoutError(f"{getattr(fn, '__name__', 'call')} exceeded {timeout_sec}s timeout")
    except Exception:
        executor.shutdown(wait=False)
        raise


def json_safe(obj):
    """Recursively convert NumPy types/arrays and replace NaN/Inf with None for strict JSON."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def estimate_tess_limb_darkening(teff, logg=4.5):
    """
    Empirical Claret (2017) TESS-bandpass quadratic limb-darkening approximation (u1, u2)
    for main-sequence stars, clamped to physical Kipping triangle bounds.
    """
    try:
        t = float(teff)
    except (TypeError, ValueError):
        t = 3800.0
    if not math.isfinite(t):
        t = 3800.0
    t = max(2500.0, min(8000.0, t))

    try:
        g = float(logg)
        if not math.isfinite(g):
            g = 4.5
    except (TypeError, ValueError):
        g = 4.5
    g = max(3.5, min(5.2, g))

    # Piecewise smooth approximation across Claret (2017) TESS quadratic coefficients
    # M dwarfs (~2800-3800K): u1 ~ 0.15-0.30, u2 ~ 0.40-0.45
    # K dwarfs (~3800-5200K): u1 ~ 0.30-0.44, u2 ~ 0.28-0.40
    # G/F dwarfs (~5200-7000K): u1 ~ 0.25-0.40, u2 ~ 0.24-0.32
    teff_nodes = np.array([2600.0, 3200.0, 3800.0, 4500.0, 5200.0, 5800.0, 6500.0, 7500.0])
    u1_nodes = np.array([0.16, 0.20, 0.27, 0.41, 0.39, 0.32, 0.26, 0.21])
    u2_nodes = np.array([0.46, 0.44, 0.40, 0.30, 0.28, 0.30, 0.32, 0.33])

    u1 = float(np.interp(t, teff_nodes, u1_nodes)) + 0.02 * (g - 4.5)
    u2 = float(np.interp(t, teff_nodes, u2_nodes)) - 0.01 * (g - 4.5)

    # Kipping (2013) physical bounds: u1 + u2 < 1, u1 > 0, u1 + 2*u2 > 0
    u1 = max(0.05, min(0.85, u1))
    u2 = max(-0.10, min(0.80, u2))
    if u1 + u2 >= 0.95:
        scale = 0.94 / (u1 + u2)
        u1 *= scale
        u2 *= scale
    return round(float(u1), 4), round(float(u2), 4)


def _safe_float(val, default=np.nan):
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def estimate_stellar_mass(star_row):
    """Return stellar mass in M_sun, falling back to an empirical M-R relation if missing."""
    m = _safe_float(star_row.get("mass") if isinstance(star_row, dict) else getattr(star_row, "mass", np.nan))
    if math.isfinite(m) and m > 0.05:
        return m
    r = _safe_float(star_row.get("rad") if isinstance(star_row, dict) else getattr(star_row, "rad", np.nan), default=0.5)
    if not math.isfinite(r) or r <= 0.05:
        r = 0.5
    # Empirical low-mass/main-sequence approximation M ~ R^1.05
    return float(max(0.08, min(3.0, r ** 1.05)))


def circular_transit_duration_days(period_d, r_star_rsun, m_star_msun, b=0.0):
    """
    Keplerian circular transit duration T_14 (in days) using exact Kepler's 3rd law.
    """
    if not (math.isfinite(period_d) and period_d > 0):
        return np.nan
    r_star = r_star_rsun if (math.isfinite(r_star_rsun) and r_star_rsun > 0.05) else 0.5
    m_star = m_star_msun if (math.isfinite(m_star_msun) and m_star_msun > 0.05) else (r_star ** 1.05)

    p_sec = period_d * 86400.0
    m_kg = m_star * const.M_sun.value
    r_m = r_star * const.R_sun.value

    a_m = ((const.G.value * m_kg * (p_sec ** 2)) / (4.0 * math.pi ** 2)) ** (1.0 / 3.0)
    a_over_rstar = a_m / r_m
    if a_over_rstar <= 1.0:
        return np.nan

    b_clamped = max(0.0, min(0.99, float(b)))
    inside = max(0.0, 1.0 - b_clamped ** 2)
    sin_arg = min(0.9999, math.sqrt(inside) / a_over_rstar)
    t_dur_days = (period_d / math.pi) * math.asin(sin_arg)
    return float(t_dur_days)


def _estimate_planet_mass_rearth(rp_rearth):
    """Chen & Kipping (2017) simplified probabilistic mass-radius scaling for TSM calculation."""
    if not (math.isfinite(rp_rearth) and rp_rearth > 0):
        return np.nan
    if rp_rearth < 1.23:
        return rp_rearth ** (1.0 / 0.279)
    if rp_rearth < 11.1:
        # Forecaster sub-Neptune/Neptune regime: R ~ M^0.59 => M ~ R^1.70
        return 2.0 * ((rp_rearth / 1.23) ** 1.70)
    return 317.8 * ((rp_rearth / 11.2) ** 0.5)


def derive_planet_properties(depth, period_d, star_row, dilution_factor=1.0, depth_err=None):
    """
    Compute physical planet parameters from transit depth and period:
    Rp (R_earth, R_jup), a (AU), a/R_*, Teq (K), Insolation (S_earth),
    Habitable Zone flags (Kopparapu et al.), and JWST TSM (Kempton et al. 2018).
    """
    def _get(key, default=np.nan):
        if isinstance(star_row, dict):
            return _safe_float(star_row.get(key, default), default)
        return _safe_float(getattr(star_row, key, default), default)

    r_star = _get("rad", np.nan)
    e_rstar = _get("e_rad", np.nan)
    m_star = estimate_stellar_mass(star_row)
    teff = _get("Teff", np.nan)
    lum = _get("lum", np.nan)
    jmag = _get("Jmag", np.nan)

    # Estimate luminosity from R^2 * (Teff/5778)^4 if missing
    if not (math.isfinite(lum) and lum > 0) and math.isfinite(r_star) and math.isfinite(teff):
        lum = (r_star ** 2) * ((teff / 5778.0) ** 4)

    corrected_depth = _safe_float(depth) * max(1.0, _safe_float(dilution_factor, 1.0))
    if not (math.isfinite(corrected_depth) and corrected_depth > 0 and math.isfinite(r_star) and r_star > 0):
        return {
            "corrected_depth": None,
            "rp_rearth": None,
            "rp_rearth_err": None,
            "rp_rjup": None,
            "a_au": None,
            "a_over_rstar": None,
            "teq_k": None,
            "insolation_searth": None,
            "in_hz_optimistic": False,
            "in_hz_conservative": False,
            "tsm_jwst": None,
        }

    rp_over_rs = math.sqrt(corrected_depth)
    r_earth_per_r_sun = (const.R_sun / const.R_earth).value  # ~109.076
    r_earth_per_r_jup = (const.R_jup / const.R_earth).value  # ~11.209

    rp_rearth = rp_over_rs * r_star * r_earth_per_r_sun
    rp_rjup = rp_rearth / r_earth_per_r_jup

    rp_err = None
    rel_err_sq = 0.0
    if depth_err is not None and math.isfinite(_safe_float(depth_err)) and depth > 0:
        rel_err_sq += (0.5 * (_safe_float(depth_err) / depth)) ** 2
    if math.isfinite(e_rstar) and r_star > 0:
        rel_err_sq += (e_rstar / r_star) ** 2
    if rel_err_sq > 0:
        rp_err = rp_rearth * math.sqrt(rel_err_sq)

    a_au = None
    a_over_rstar = None
    teq_k = None
    insolation = None
    in_hz_opt = False
    in_hz_cons = False
    tsm = None

    if math.isfinite(_safe_float(period_d)) and period_d > 0:
        p_yr = period_d / 365.25
        a_au = (m_star * (p_yr ** 2)) ** (1.0 / 3.0)
        a_m = a_au * const.au.value
        a_over_rstar = a_m / (r_star * const.R_sun.value)

        if math.isfinite(teff) and a_over_rstar > 0:
            # Equilibrium temperature assuming Bond albedo A_B = 0.3, full redistribution (f=1/4)
            teq_k = teff * ((1.0 - 0.3) ** 0.25) * math.sqrt(1.0 / (2.0 * a_over_rstar))

        if math.isfinite(lum) and lum > 0 and a_au > 0:
            insolation = lum / (a_au ** 2)
            # Kopparapu et al. (2013/2014) approximate insolation boundaries
            in_hz_opt = 0.25 <= insolation <= 1.78
            in_hz_cons = 0.35 <= insolation <= 1.10

        # Kempton et al. (2018) Transmission Spectroscopy Metric
        if math.isfinite(jmag) and teq_k is not None and teq_k > 0 and rp_rearth < 10.0:
            mp = _estimate_planet_mass_rearth(rp_rearth)
            if rp_rearth < 1.5:
                scale = 0.190
            elif rp_rearth < 2.75:
                scale = 1.26
            elif rp_rearth < 4.0:
                scale = 1.28
            else:
                scale = 1.15
            if mp and mp > 0:
                tsm = scale * ((rp_rearth ** 3) * teq_k / (mp * (r_star ** 2))) * (10.0 ** (-0.2 * jmag))

    return {
        "corrected_depth": float(corrected_depth),
        "rp_rearth": round(float(rp_rearth), 3),
        "rp_rearth_err": round(float(rp_err), 3) if rp_err is not None else None,
        "rp_rjup": round(float(rp_rjup), 4),
        "a_au": round(float(a_au), 5) if a_au is not None else None,
        "a_over_rstar": round(float(a_over_rstar), 2) if a_over_rstar is not None else None,
        "teq_k": round(float(teq_k), 1) if teq_k is not None else None,
        "insolation_searth": round(float(insolation), 3) if insolation is not None else None,
        "in_hz_optimistic": bool(in_hz_opt),
        "in_hz_conservative": bool(in_hz_cons),
        "tsm_jwst": round(float(tsm), 2) if tsm is not None else None,
    }


def predict_upcoming_transits_utc(t0_btjd, period_d, duration_d, n_events=8, start_time=None):
    """
    Convert BTJD (BJD - 2457000.0) ephemeris to upcoming UTC transit ingress, midpoint, and egress times.
    """
    if not (math.isfinite(_safe_float(t0_btjd)) and math.isfinite(_safe_float(period_d)) and period_d > 0):
        return []
    dur = _safe_float(duration_d, 0.08)
    if not math.isfinite(dur) or dur <= 0:
        dur = 0.08

    now_t = start_time if start_time is not None else Time.now()
    now_btjd = float(now_t.tdb.jd - 2457000.0)
    k_start = math.ceil((now_btjd - float(t0_btjd)) / float(period_d))

    events = []
    for i in range(n_events):
        epoch = k_start + i
        mid_btjd = float(t0_btjd) + epoch * float(period_d)
        ing_btjd = mid_btjd - 0.5 * dur
        egr_btjd = mid_btjd + 0.5 * dur

        t_ing = Time(ing_btjd + 2457000.0, format="jd", scale="tdb").utc
        t_mid = Time(mid_btjd + 2457000.0, format="jd", scale="tdb").utc
        t_egr = Time(egr_btjd + 2457000.0, format="jd", scale="tdb").utc
        events.append({
            "epoch": int(epoch),
            "mid_btjd": round(mid_btjd, 5),
            "ingress_utc": t_ing.iso[:19],
            "midpoint_utc": t_mid.iso[:19],
            "egress_utc": t_egr.iso[:19],
        })
    return events

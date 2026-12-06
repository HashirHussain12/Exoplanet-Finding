"""Keplerian autoperiod BLS, trend-subtracted SDE, crash-safe multi-peak/full TLS, and iterative multi-planet masking."""

import logging
import math
import multiprocessing
import os

import numpy as np
from astropy.stats import mad_std
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
from transitleastsquares import transitleastsquares, transit_mask

from .utils import estimate_stellar_mass, estimate_tess_limb_darkening, run_with_timeout

log = logging.getLogger("tess_hunter")


def _count_populated_epochs(time, period, t0, duration):
    """Count distinct transit epochs with >= 4 in-transit data points."""
    if not (math.isfinite(period) and period > 0 and math.isfinite(duration) and duration > 0):
        return 0
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    in_tr = np.abs(phase) <= (0.55 * duration)
    if not in_tr.any():
        return 0
    epochs = np.floor((time[in_tr] - t0) / period + 0.5).astype(int)
    _, counts = np.unique(epochs, return_counts=True)
    return int((counts >= 4).sum())


def _is_harmonic_or_close(p1, p2, tol=0.025):
    """Return True if p1 and p2 are within tol of each other or 2x/3x/0.5x/0.33x harmonics."""
    for mult in (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0):
        if abs(p1 - mult * p2) / max(mult * p2, 1e-6) < tol:
            return True
    return False


def _is_spacecraft_alias(period):
    """True near TESS 13.7d orbital period or its 0.5x / 2x harmonics."""
    return (
        abs(period - 13.7) <= 0.45
        or abs(period - 6.85) <= 0.25
        or abs(period - 27.4) <= 0.90
    )


def _compute_bls_sde(raw_power):
    """Subtract slow periodogram baseline and normalize by MAD to get BLS SDE."""
    if len(raw_power) == 0:
        return np.array([], dtype=float)
    win = min(501, max(31, (len(raw_power) // 10) | 1))
    baseline = median_filter(raw_power, size=win, mode="nearest")
    det_power = raw_power - baseline
    noise_scale = float(mad_std(det_power, ignore_nan=True))
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        noise_scale = 1.0
    return det_power / noise_scale


def _extract_distinct_peaks(time_full, per_grid, raw_power, sde_spec, t_times, durs, depths, min_transits, limit=8):
    """Extract distinct non-harmonic peaks that meet populated transit-epoch counts."""
    cand_order = np.argsort(sde_spec)[::-1]
    peaks = []
    for idx in cand_order[:1500]:
        p = float(per_grid[idx])
        if any(_is_harmonic_or_close(p, pk["period"], tol=0.025) for pk in peaks):
            continue
        t0 = float(t_times[idx])
        dur = float(durs[idx])
        depth = float(depths[idx])
        if not (math.isfinite(depth) and depth > 0):
            continue
        n_obs = _count_populated_epochs(time_full, p, t0, dur)
        if n_obs < min_transits:
            continue
        peaks.append({
            "period": p,
            "t0": t0,
            "duration": dur,
            "depth": depth,
            "power": float(raw_power[idx]),
            "sde": float(sde_spec[idx]),
            "n_transits": n_obs,
            "is_spacecraft_alias": _is_spacecraft_alias(p),
        })
        if len(peaks) >= limit:
            break
    return peaks


def _cap_autoperiod(model, durations, p_min, p_max, freq_factor, max_grid):
    """Call BoxLeastSquares.autoperiod while respecting max_grid cleanly."""
    periods = model.autoperiod(durations, minimum_period=p_min, maximum_period=p_max, frequency_factor=freq_factor)
    if len(periods) > max_grid:
        scale = len(periods) / float(max_grid)
        periods = model.autoperiod(durations, minimum_period=p_min, maximum_period=p_max, frequency_factor=max(freq_factor, freq_factor * scale))
        if len(periods) > max_grid:
            periods = periods[np.linspace(0, len(periods) - 1, max_grid, dtype=int)]
    return periods


def run_keplerian_bls(time, flux, flux_err, star_row, config, segments=None):
    """
    Run phase-coherent BoxLeastSquares. On multi-year baselines (> 180 d), runs a
    two-stage search (dense <=180d cluster coarse scan -> full-baseline +/-2.5% zoom)
    to maintain full phase coherence without multi-year frequency-grid blowup.
    """
    span_days = float(time.max() - time.min())
    min_transits = int(config.get("min_transits_periodic", 2))
    p_min = float(config.get("period_min", 0.5))
    p_max = min(float(config.get("period_max", 30.0)), span_days / max(min_transits, 2) * 0.98)
    if p_max <= p_min * 1.05:
        p_max = max(p_min * 1.2, span_days * 0.48)

    max_allowed_dur = min(0.42, 0.72 * p_min)
    min_dur = min(0.03, 0.4 * max_allowed_dur)
    durations = np.geomspace(min_dur, max_allowed_dur, 8)
    durations = durations[durations < 0.85 * p_min]
    if len(durations) == 0:
        durations = np.linspace(0.015, 0.6 * p_min, 6)

    max_pts_bls = int(config.get("max_points_for_bls", 25_000))
    b_time, b_flux, b_err = _bin_within_segments(time, flux, segments, max_pts_bls, flux_err=flux_err)
    max_grid = int(config.get("bls_max_grid_points", 65_000))

    if span_days <= 180.0:
        model = BoxLeastSquares(b_time, b_flux, dy=b_err)
        periods = _cap_autoperiod(model, durations, p_min, p_max, freq_factor=2.5, max_grid=max_grid)
        bls_res = model.power(periods, durations, objective="snr", oversample=5)
        raw_power = np.asarray(bls_res.power, dtype=float)
        per_grid = np.asarray(bls_res.period, dtype=float)
        t_times = np.asarray(bls_res.transit_time, dtype=float)
        durs = np.asarray(bls_res.duration, dtype=float)
        depths = np.asarray(bls_res.depth, dtype=float)
        sde_spec = _compute_bls_sde(raw_power)
    else:
        # Stage 1: Find densest <= 180d contiguous window in b_time
        starts = np.arange(0, len(b_time), 50)
        ends = np.searchsorted(b_time, b_time[starts] + 180.0, side="right")
        best_win_i = int(np.argmax(ends - starts))
        wa, wb = int(starts[best_win_i]), int(ends[best_win_i])
        wt, wf, wfe = b_time[wa:wb], b_flux[wa:wb], b_err[wa:wb]
        dense_span = float(wt.max() - wt.min()) if len(wt) > 20 else 0.0

        stage1_periods = []
        if dense_span > max(2.2 * p_min, 5.0):
            p_max_dense = min(p_max, dense_span / max(min_transits, 2) * 0.98)
            if p_max_dense > p_min * 1.05:
                m_dense = BoxLeastSquares(wt, wf, dy=wfe)
                p_dense = _cap_autoperiod(m_dense, durations, p_min, p_max_dense, freq_factor=2.5, max_grid=55_000)
                r_dense = m_dense.power(p_dense, durations, objective="snr", oversample=5)
                rp_d = np.asarray(r_dense.power, dtype=float)
                sde_d = _compute_bls_sde(rp_d)
                d_peaks = _extract_distinct_peaks(
                    wt, np.asarray(r_dense.period, dtype=float), rp_d, sde_d,
                    np.asarray(r_dense.transit_time, dtype=float),
                    np.asarray(r_dense.duration, dtype=float),
                    np.asarray(r_dense.depth, dtype=float),
                    min_transits=min_transits, limit=5,
                )
                stage1_periods.extend([pk["period"] for pk in d_peaks])

        # Long-period scan on full baseline if dense window didn't cover up to p_max
        if (dense_span / 2.0) < p_max and p_max > 10.0:
            p_long_lo = max(p_min, max(10.0, dense_span / 2.1))
            if p_max > p_long_lo * 1.05:
                m_full = BoxLeastSquares(b_time, b_flux, dy=b_err)
                p_long = _cap_autoperiod(m_full, durations, p_long_lo, p_max, freq_factor=2.5, max_grid=30_000)
                r_long = m_full.power(p_long, durations, objective="snr", oversample=5)
                rp_l = np.asarray(r_long.power, dtype=float)
                sde_l = _compute_bls_sde(rp_l)
                l_peaks = _extract_distinct_peaks(
                    time, np.asarray(r_long.period, dtype=float), rp_l, sde_l,
                    np.asarray(r_long.transit_time, dtype=float),
                    np.asarray(r_long.duration, dtype=float),
                    np.asarray(r_long.depth, dtype=float),
                    min_transits=min_transits, limit=2,
                )
                for pk in l_peaks:
                    if not any(_is_harmonic_or_close(pk["period"], p0, tol=0.025) for p0 in stage1_periods):
                        stage1_periods.append(pk["period"])

        if not stage1_periods:
            stage1_periods = [min(p_max * 0.5, p_min * 3.0)]

        # Stage 2: Full-baseline fine zoom (+/-2.5%) around top Stage 1 candidate periods
        m_full = BoxLeastSquares(b_time, b_flux, dy=b_err)
        p_chunks, pow_chunks, t0_chunks, dur_chunks, dep_chunks = [], [], [], [], []
        for p_cand in stage1_periods[:5]:
            z_lo = max(p_min, p_cand * 0.975)
            z_hi = min(p_max, p_cand * 1.025)
            if z_hi <= z_lo * 1.002:
                continue
            p_zoom = _cap_autoperiod(m_full, durations, z_lo, z_hi, freq_factor=1.5, max_grid=8_000)
            r_zoom = m_full.power(p_zoom, durations, objective="snr", oversample=5)
            p_chunks.append(np.asarray(r_zoom.period, dtype=float))
            pow_chunks.append(np.asarray(r_zoom.power, dtype=float))
            t0_chunks.append(np.asarray(r_zoom.transit_time, dtype=float))
            dur_chunks.append(np.asarray(r_zoom.duration, dtype=float))
            dep_chunks.append(np.asarray(r_zoom.depth, dtype=float))

        per_grid = np.concatenate(p_chunks)
        raw_power = np.concatenate(pow_chunks)
        t_times = np.concatenate(t0_chunks)
        durs = np.concatenate(dur_chunks)
        depths = np.concatenate(dep_chunks)
        order = np.argsort(per_grid)
        per_grid, raw_power, t_times, durs, depths = (
            per_grid[order], raw_power[order], t_times[order], durs[order], depths[order]
        )
        sde_spec = _compute_bls_sde(raw_power)

    peaks = _extract_distinct_peaks(time, per_grid, raw_power, sde_spec, t_times, durs, depths, min_transits, limit=8)

    # Fallback if strict min_transits yielded nothing
    if not peaks and len(per_grid) > 0:
        best_idx = int(np.argmax(sde_spec))
        peaks.append({
            "period": float(per_grid[best_idx]),
            "t0": float(t_times[best_idx]),
            "duration": float(durs[best_idx]),
            "depth": float(depths[best_idx]),
            "power": float(raw_power[best_idx]),
            "sde": float(sde_spec[best_idx]),
            "n_transits": _count_populated_epochs(
                time, float(per_grid[best_idx]),
                float(t_times[best_idx]),
                float(durs[best_idx]),
            ),
            "is_spacecraft_alias": _is_spacecraft_alias(float(per_grid[best_idx])),
        })

    # Prefer non-spacecraft-alias peaks first unless an alias is overwhelmingly stronger
    non_alias = [pk for pk in peaks if not pk["is_spacecraft_alias"]]
    alias = [pk for pk in peaks if pk["is_spacecraft_alias"]]
    ordered_peaks = (non_alias + alias)[:5]

    return {
        "periods": per_grid,
        "power": raw_power,
        "sde_spectrum": sde_spec,
        "peaks": ordered_peaks,
        "best_peak": ordered_peaks[0] if ordered_peaks else None,
        "grid_size": len(per_grid),
    }


def _bin_within_segments(time, flux, segments, max_points, flux_err=None):
    """
    Downsample long light curves strictly INSIDE continuous segments, never
    averaging points across multi-sector gaps.
    """
    n = len(time)
    if n <= max_points:
        return (time, flux, flux_err) if flux_err is not None else (time, flux)
    bin_factor = int(math.ceil(n / float(max_points)))
    if bin_factor <= 1:
        return (time, flux, flux_err) if flux_err is not None else (time, flux)

    t_out, f_out, fe_out = [], [], []
    if not segments:
        gaps = np.where(np.diff(time) > 0.4)[0]
        bounds = [0] + [int(g + 1) for g in gaps] + [n]
        segments = [{"start_idx": int(a), "end_idx": int(b)} for a, b in zip(bounds[:-1], bounds[1:]) if b > a]

    for seg in segments:
        a, b = seg["start_idx"], seg["end_idx"]
        ts, fs = time[a:b], flux[a:b]
        fes = flux_err[a:b] if flux_err is not None else None
        m = len(ts)
        nb = m // bin_factor
        if nb > 0:
            trimmed = nb * bin_factor
            t_out.append(ts[:trimmed].reshape(nb, bin_factor).mean(axis=1))
            f_out.append(fs[:trimmed].reshape(nb, bin_factor).mean(axis=1))
            if fes is not None:
                fe_out.append(np.sqrt((fes[:trimmed].reshape(nb, bin_factor) ** 2).mean(axis=1)) / math.sqrt(bin_factor))
            if trimmed < m:
                t_out.append(ts[trimmed:])
                f_out.append(fs[trimmed:])
                if fes is not None:
                    fe_out.append(fes[trimmed:])
        else:
            t_out.append(ts)
            f_out.append(fs)
            if fes is not None:
                fe_out.append(fes)

    if flux_err is not None:
        return np.concatenate(t_out), np.concatenate(f_out), np.concatenate(fe_out)
    return np.concatenate(t_out), np.concatenate(f_out)


def _tls_spawn_worker(queue, time, flux, tls_kwargs):
    """Top-level picklable worker for non-daemonic spawn process execution."""
    try:
        model = transitleastsquares(time, flux)
        res = model.power(**tls_kwargs)
        payload = {
            "period": float(res.period),
            "period_uncertainty": float(getattr(res, "period_uncertainty", np.nan)),
            "T0": float(res.T0),
            "duration": float(res.duration),
            "depth": float(res.depth),
            "SDE": float(res.SDE),
            "snr": float(getattr(res, "snr", np.nan)),
            "transit_count": int(getattr(res, "transit_count", -1)),
            "distinct_transit_count": int(getattr(res, "distinct_transit_count", -1)),
            "depth_mean_odd": [float(res.depth_mean_odd[0]), float(res.depth_mean_odd[1])] if hasattr(res, "depth_mean_odd") else None,
            "depth_mean_even": [float(res.depth_mean_even[0]), float(res.depth_mean_even[1])] if hasattr(res, "depth_mean_even") else None,
            "periods": np.asarray(res.periods, dtype=float),
            "power": np.asarray(res.power, dtype=float),
            "model_folded_phase": np.asarray(res.model_folded_phase, dtype=float) if hasattr(res, "model_folded_phase") else None,
            "model_folded_model": np.asarray(res.model_folded_model, dtype=float) if hasattr(res, "model_folded_model") else None,
        }
        queue.put(("ok", payload))
    except Exception as exc:
        queue.put(("err", f"{type(exc).__name__}: {exc}"))


class _TLSResultView:
    """Lightweight attribute wrapper matching transitleastsquares result fields."""

    def __init__(self, payload):
        for k, v in payload.items():
            setattr(self, k, v)


def _execute_tls_safe(time, flux, tls_kwargs, timeout_sec):
    """
    Execute TLS safely with hard wall-clock timeout and Windows multiprocessing safety:
    - Narrow brackets or moderate arrays (<= 45k points): run in-thread with use_threads=1
      (avoids Windows process-spawn overhead and thread/Pool deadlocks; takes ~0.5-4s).
    - Large wide searches: run in a non-daemonic 'spawn' Process with full use_threads,
      cleanly terminating the subprocess if timeout_sec expires.
    """
    p_ratio = tls_kwargs["period_max"] / max(tls_kwargs["period_min"], 1e-4)
    is_small_or_narrow = (len(time) <= 45_000 and p_ratio <= 25.0) or (p_ratio <= 1.35)

    if is_small_or_narrow:
        local_kwargs = dict(tls_kwargs)
        local_kwargs["use_threads"] = 1
        local_kwargs["show_progress_bar"] = False

        def _direct():
            model = transitleastsquares(time, flux)
            return model.power(**local_kwargs)

        return run_with_timeout(_direct, timeout_sec)

    # Non-daemonic spawn subprocess allows internal TLS multiprocessing + hard kill on timeout
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    worker_kwargs = dict(tls_kwargs)
    worker_kwargs["show_progress_bar"] = False
    proc = ctx.Process(target=_tls_spawn_worker, args=(queue, time, flux, worker_kwargs))
    proc.start()
    try:
        status, data = queue.get(timeout=timeout_sec)
        proc.join(timeout=5)
        if status == "ok":
            return _TLSResultView(data)
        raise RuntimeError(data)
    except Exception as exc:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        if "Empty" in type(exc).__name__:
            raise TimeoutError(f"TLS exceeded {timeout_sec}s timeout")
        raise


def run_tls_candidate_search(time, flux, flux_err, star_row, bls_result, config, mode="guided", segments=None):
    """
    Run Transit Least Squares with stellar limb-darkening & radius/mass priors.
    Enforces TLS's physical baseline/n_transits_min boundary so single-sector curves
    never raise 'No periods left in period grid'.
    """
    span_days = float(time.max() - time.min())
    n_transits_min = int(config.get("min_transits_periodic", 2))
    tls_hard_max_p = (span_days / max(n_transits_min, 2)) * 0.96
    p_min_global = float(config.get("period_min", 0.5))

    if tls_hard_max_p <= p_min_global * 1.05:
        log.info("  TLS skipped: baseline too short for periodic minimum transit count.")
        return None

    max_pts = int(config.get("max_points_for_tls", 35_000))
    tls_time, tls_flux = _bin_within_segments(time, flux, segments, max_pts)

    teff = star_row.get("Teff", 3800.0) if isinstance(star_row, dict) else getattr(star_row, "Teff", 3800.0)
    logg = star_row.get("logg", 4.5) if isinstance(star_row, dict) else getattr(star_row, "logg", 4.5)
    u1, u2 = estimate_tess_limb_darkening(teff, logg)

    r_star = star_row.get("rad", 0.5) if isinstance(star_row, dict) else getattr(star_row, "rad", 0.5)
    try:
        r_star = float(r_star)
        if not math.isfinite(r_star) or r_star <= 0:
            r_star = 0.5
    except (TypeError, ValueError):
        r_star = 0.5
    r_star = max(0.10, min(3.5, r_star))

    m_star = estimate_stellar_mass(star_row)
    m_star = max(0.08, min(3.0, m_star))

    # Build period windows to evaluate
    windows = []
    use_full = (mode == "full")
    if use_full or not bls_result or not bls_result.get("peaks"):
        p_hi = min(float(config.get("period_max", 30.0)), tls_hard_max_p)
        if p_hi > p_min_global * 1.03:
            windows.append((p_min_global, p_hi))
    else:
        frac = float(config.get("tls_narrow_fraction", 0.03))
        n_peaks = int(config.get("tls_guided_peaks", 3))
        for pk in bls_result["peaks"][:n_peaks]:
            p_c = pk["period"]
            w_lo = max(p_min_global, p_c * (1.0 - frac))
            w_hi = min(float(config.get("period_max", 30.0)), tls_hard_max_p, p_c * (1.0 + frac))
            if w_hi > w_lo * 1.02:
                windows.append((w_lo, w_hi))

        # If all BLS peaks exceeded tls_hard_max_p (e.g. 1-sector 13.7d peak), run valid full range!
        if not windows and tls_hard_max_p > p_min_global * 1.05:
            windows.append((p_min_global, min(float(config.get("period_max", 30.0)), tls_hard_max_p)))

    best_tls = None
    best_sde = -1.0
    timeout_per_win = float(config.get("tls_timeout_sec", 900)) / max(len(windows), 1)

    for w_lo, w_hi in windows:
        tls_kwargs = {
            "period_min": float(w_lo),
            "period_max": float(w_hi),
            "n_transits_min": n_transits_min,
            "R_star": r_star,
            "M_star": m_star,
            "u": (u1, u2),
            "oversampling_factor": int(config.get("tls_oversampling_factor", 3)),
            "duration_grid_step": float(config.get("tls_duration_grid_step", 1.08)),
            "use_threads": int(config.get("tls_use_threads", min(os.cpu_count() or 4, 8))),
        }
        try:
            res = _execute_tls_safe(tls_time, tls_flux, tls_kwargs, timeout_per_win)
            sde = float(getattr(res, "SDE", 0.0))
            snr = float(getattr(res, "snr", 0.0))
            n_pers = len(getattr(res, "periods", []))
            if math.isfinite(sde) and sde > best_sde:
                best_sde = sde
                best_tls = res
            elif best_tls is None and math.isfinite(snr):
                best_tls = res
            if best_sde >= 9.0 or (n_pers < 800 and math.isfinite(snr) and snr >= 15.0):
                break
        except TimeoutError as e:
            log.warning(f"  TLS window [{w_lo:.2f}, {w_hi:.2f}] timed out ({e})")
        except Exception as e:
            log.warning(f"  TLS window [{w_lo:.2f}, {w_hi:.2f}] failed ({e})")

    return best_tls


def search_multi_planet_candidates(pre_lc, star_row, config, mode=None):
    """
    Iteratively search for up to max_planets_per_star periodic signals, masking each
    detected transit sequence before searching for additional planets.
    """
    max_planets = int(config.get("max_planets_per_star", 2))
    min_next_sde = float(config.get("multiplanet_min_sde", 7.2))
    tls_mode = mode or config.get("tls_mode", "guided")
    if not config.get("tls_narrow_around_bls", True):
        tls_mode = "full"

    cur_t = pre_lc.time.copy()
    cur_f = pre_lc.flux.copy()
    cur_fe = pre_lc.flux_err.copy()
    cur_sec = pre_lc.sector_arr.copy()

    candidates = []
    for idx in range(1, max_planets + 1):
        if len(cur_t) < 100 or (cur_t.max() - cur_t.min()) < 2.0 * config.get("period_min", 0.5):
            break

        # Rebuild segment indices for current masked array
        gaps = np.where(np.diff(cur_t) > 0.4)[0]
        bounds = [0] + [int(g + 1) for g in gaps] + [len(cur_t)]
        cur_segments = [
            {"sector": int(cur_sec[a]), "start_idx": int(a), "end_idx": int(b)}
            for a, b in zip(bounds[:-1], bounds[1:])
            if b - a >= 10
        ]

        bls_out = run_keplerian_bls(cur_t, cur_f, cur_fe, star_row, config, segments=cur_segments)
        best_bls = bls_out["best_peak"]
        if best_bls is None:
            break

        tls_res = None
        if config.get("run_tls", True):
            tls_res = run_tls_candidate_search(
                cur_t, cur_f, cur_fe, star_row, bls_out, config,
                mode=tls_mode, segments=cur_segments,
            )

        if tls_res is not None and math.isfinite(float(tls_res.SDE)) and float(tls_res.SDE) > 0:
            period = float(tls_res.period)
            t0 = float(tls_res.T0)
            duration = float(tls_res.duration)
            depth = float(1.0 - tls_res.depth) if tls_res.depth < 1.0 else float(tls_res.depth)
            tls_sde_val = float(tls_res.SDE)
            n_tls_pers = len(getattr(tls_res, "periods", []))
            # Narrow TLS brackets (<800 periods) depress TLS SDE because peak dominates window std;
            # combine with wide-grid BLS SDE in that regime.
            sde = tls_sde_val if n_tls_pers >= 800 else max(tls_sde_val, float(best_bls["sde"]))
            snr = float(getattr(tls_res, "snr", best_bls["sde"]))
            source = "TLS"
        else:
            period = float(best_bls["period"])
            t0 = float(best_bls["t0"])
            duration = float(best_bls["duration"])
            depth = float(best_bls["depth"])
            sde = float(best_bls["sde"])
            snr = float(best_bls["sde"])
            source = "BLS"

        candidates.append({
            "candidate_index": idx,
            "signal_type": "PERIODIC",
            "source": source,
            "period_d": period,
            "t0_btjd": t0,
            "duration_d": duration,
            "depth": depth,
            "sde": sde,
            "snr": snr,
            "bls_out": bls_out,
            "tls_res": tls_res,
            "bls_period_d": float(best_bls["period"]),
            "bls_t0_btjd": float(best_bls["t0"]),
            "bls_duration_d": float(best_bls["duration"]),
            "bls_depth": float(best_bls["depth"]),
            "bls_power": float(best_bls["power"]),
            "bls_sde": float(best_bls["sde"]),
            "tls_period_d": float(tls_res.period) if tls_res is not None else None,
            "tls_sde": float(tls_res.SDE) if tls_res is not None else None,
            "tls_depth": float(1.0 - tls_res.depth) if (tls_res is not None and tls_res.depth < 1.0) else (float(tls_res.depth) if tls_res is not None else None),
        })

        # Stop multi-planet search if candidate is weak or this is the last requested slot
        if idx >= max_planets or sde < min_next_sde:
            break

        # Mask 1.6x transit duration around detected transits before next planet iteration
        in_tr_mask = transit_mask(cur_t, period, min(period * 0.45, 1.6 * duration), t0)
        keep = ~in_tr_mask
        if keep.sum() < 100:
            break
        cur_t, cur_f, cur_fe, cur_sec = cur_t[keep], cur_f[keep], cur_fe[keep], cur_sec[keep]

    return candidates, cur_t, cur_f, cur_fe

"""High-level single-star analysis pipeline shared by batch search, cone search, and deep dive."""

import logging
import math
import os
from dataclasses import replace

import numpy as np
from transitleastsquares import transit_mask

from .pixel_vetting import run_pixel_vetting
from .preprocess import clean_and_detrend_lightcurves, download_sector_lightcurves
from .reporting import save_candidate_plots, write_vetting_report_md
from .single_transit import search_single_transits
from .transit_search import search_multi_planet_candidates
from .vetting import finalize_vetting_score, vet_periodic_candidate, vet_single_transit_candidate

log = logging.getLogger("tess_hunter")


def analyze_preprocessed_star(tic_id, pre_lc, star_row, config, outdir, tls_mode=None, force_pixel_vet=False, write_reports=True):
    """
    Run multi-planet periodic transit search, single-transit search, 10-point photometric
    vetting, optional pixel-level TPF vetting, plotting, and Markdown reporting on an
    already-downloaded PreprocessedLightCurve. Returns list of result row dicts.
    """
    if pre_lc is None:
        return []

    periodic_cands, rem_t, rem_f, rem_fe = search_multi_planet_candidates(
        pre_lc, star_row, config, mode=tls_mode
    )

    rows = []
    star_dir = os.path.join(outdir, f"TIC_{tic_id}")
    min_pix_sde = float(config.get("pixel_vet_min_sde", 6.8))
    do_pixel = bool(config.get("enable_pixel_vetting", True))

    for cand in periodic_cands:
        # Mask out sibling periodic candidates during vetting so multi-planet transits don't
        # contaminate each other's odd-even or sector-depth checks
        sibling_mask = np.zeros(len(pre_lc.time), dtype=bool)
        for other in periodic_cands:
            if other["candidate_index"] != cand["candidate_index"] and (other.get("sde") or 0.0) >= 6.8:
                sibling_mask |= transit_mask(
                    pre_lc.time,
                    float(other["period_d"]),
                    min(float(other["period_d"]) * 0.45, 1.4 * float(other["duration_d"])),
                    float(other["t0_btjd"]),
                )
        if sibling_mask.any() and (~sibling_mask).sum() >= 100:
            keep = ~sibling_mask
            gaps = np.where(np.diff(pre_lc.time[keep]) > 0.4)[0]
            bounds = [0] + [int(g + 1) for g in gaps] + [int(keep.sum())]
            t_kept = pre_lc.time[keep]
            vet_segs = [
                {"sector": int(pre_lc.sector_arr[keep][a]), "start_idx": int(a), "end_idx": int(b),
                 "t_start": float(t_kept[a]), "t_end": float(t_kept[b - 1]), "n_points": int(b - a)}
                for a, b in zip(bounds[:-1], bounds[1:]) if b > a
            ]
            vet_lc = replace(
                pre_lc,
                time=t_kept,
                flux=pre_lc.flux[keep],
                flux_err=pre_lc.flux_err[keep],
                sector_arr=pre_lc.sector_arr[keep],
                segments=vet_segs,
            )
        else:
            vet_lc = pre_lc

        vet = vet_periodic_candidate(cand, vet_lc, star_row, config)

        # Run pixel vetting if forced (deep dive) or candidate passes glitch checks & SDE threshold
        hard_sys_or_eb = any(
            f in {"SINGLE_EVENT_DOMINATED", "GAP_EDGE_DOMINATED", "ODD_EVEN_MISMATCH", "SECONDARY_ECLIPSE", "RADIUS_TOO_LARGE_EB"}
            for f in vet["flags"]
        )
        pixel_vet = None
        if do_pixel and (force_pixel_vet or (cand["sde"] >= min_pix_sde and not hard_sys_or_eb)):
            log.info(f"  TIC {tic_id} (Cand {cand['candidate_index']}): stage=pixel_vetting")
            pixel_vet = run_pixel_vetting(tic_id, cand, star_row, config)

        vet = finalize_vetting_score(vet, cand, star_row, pixel_vet=pixel_vet)
        cand_dir = os.path.join(star_dir, f"candidate_{cand['candidate_index']}")

        if write_reports:
            save_candidate_plots(
                tic_id, pre_lc, cand, vet, star_row, outdir,
                pixel_vet=pixel_vet, cand_dir=cand_dir,
                copy_legacy_top_level=(cand["candidate_index"] == 1),
            )
            if force_pixel_vet or vet["disposition"] in {
                "TIER_1_STRONG_CANDIDATE", "TIER_2_PROMISING_CANDIDATE", "SINGLE_TRANSIT_CANDIDATE"
            }:
                write_vetting_report_md(tic_id, pre_lc, cand, vet, star_row, outdir, cand_dir=cand_dir)

        row = _build_summary_row(tic_id, pre_lc, cand, vet, star_row)
        rows.append(row)

    # Single-transit search on residual points
    if config.get("enable_single_transit_search", True) and len(rem_t) >= 120:
        # Rebuild segment bounds on residual time array
        gaps = np.where(np.diff(rem_t) > 0.4)[0]
        bounds = [0] + [int(g + 1) for g in gaps] + [len(rem_t)]
        rem_segs = [
            {"sector": int(pre_lc.sector_arr[0]) if len(pre_lc.sector_arr) else -1, "start_idx": int(a), "end_idx": int(b)}
            for a, b in zip(bounds[:-1], bounds[1:])
            if b - a >= 120
        ]
        # Assign sector number from original time matching
        for seg in rem_segs:
            mid_t = rem_t[seg["start_idx"]]
            idx_orig = int(np.searchsorted(pre_lc.time, mid_t))
            idx_orig = min(idx_orig, len(pre_lc.sector_arr) - 1)
            seg["sector"] = int(pre_lc.sector_arr[idx_orig])

        single_evs = search_single_transits(rem_t, rem_f, rem_fe, star_row, rem_segs, min_snr=9.0)
        next_idx = len(periodic_cands) + 1
        for ev in single_evs:
            ev["candidate_index"] = next_idx
            vet_st = vet_single_transit_candidate(ev, pre_lc, star_row, config)
            cand_dir = os.path.join(star_dir, f"candidate_{next_idx}")
            if write_reports:
                save_candidate_plots(
                    tic_id, pre_lc, ev, vet_st, star_row, outdir,
                    pixel_vet=None, cand_dir=cand_dir,
                    copy_legacy_top_level=(next_idx == 1),
                )
                if vet_st["disposition"] == "SINGLE_TRANSIT_CANDIDATE":
                    write_vetting_report_md(tic_id, pre_lc, ev, vet_st, star_row, outdir, cand_dir=cand_dir)
            rows.append(_build_summary_row(tic_id, pre_lc, ev, vet_st, star_row))
            next_idx += 1

    return rows


def analyze_star_from_sectors(tic_id, sector_lcs, star_row, config, outdir, tls_mode=None, force_pixel_vet=False):
    """Preprocess downloaded sector light curves and run full analysis."""
    if not sector_lcs:
        return []
    pre_lc = clean_and_detrend_lightcurves(tic_id, sector_lcs, config)
    if pre_lc is None:
        log.warning(f"  TIC {tic_id}: no usable data left after cleaning.")
        return []
    log.info(
        f"  TIC {tic_id}: clean={len(pre_lc.time)} pts across {len(pre_lc.sector_meta)} sec "
        f"(span={pre_lc.baseline_days:.1f}d, flares={pre_lc.n_flares_clipped}, "
        f"scatter_masked={pre_lc.n_scatter_masked}, exact1={pre_lc.exact_one_count})"
    )
    return analyze_preprocessed_star(
        tic_id, pre_lc, star_row, config, outdir,
        tls_mode=tls_mode, force_pixel_vet=force_pixel_vet,
    )


def analyze_star(tic_id, config, outdir, star_row=None, tls_mode=None, force_pixel_vet=False):
    """Download sectors for TIC <tic_id> and run full analysis pipeline."""
    sector_lcs = download_sector_lightcurves(tic_id, config)
    if not sector_lcs:
        return []
    if star_row is None:
        star_row = {"ID": int(tic_id)}
    return analyze_star_from_sectors(
        tic_id, sector_lcs, star_row, config, outdir,
        tls_mode=tls_mode, force_pixel_vet=force_pixel_vet,
    )


def _build_summary_row(tic_id, pre_lc, cand, vet, star_row):
    """Flatten candidate + vetting + stellar metadata into a CSV-friendly dict."""
    def _g(k):
        val = star_row.get(k) if isinstance(star_row, dict) else getattr(star_row, k, None)
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val

    row = {
        "TIC": int(tic_id),
        "candidate_index": int(cand.get("candidate_index", 1)),
        "signal_type": cand.get("signal_type", "PERIODIC"),
        "source": cand.get("source", "TLS"),
        "disposition": vet.get("disposition"),
        "discovery_score": vet.get("discovery_score"),
        "n_sectors": len(pre_lc.sector_meta),
        "n_points": len(pre_lc.time),
        "baseline_days": round(pre_lc.baseline_days, 3),
        "duty_cycle": round(pre_lc.duty_cycle, 4),
        "flux_origin": pre_lc.flux_origin,
        "period_d": cand.get("period_d"),
        "t0_btjd": cand.get("t0_btjd"),
        "duration_d": cand.get("duration_d"),
        "depth": cand.get("depth"),
        "sde": cand.get("sde"),
        "snr": cand.get("snr"),
        "bls_period_d": cand.get("bls_period_d"),
        "bls_t0_btjd": cand.get("bls_t0_btjd"),
        "bls_duration_d": cand.get("bls_duration_d"),
        "bls_depth": cand.get("bls_depth"),
        "bls_power": cand.get("bls_power"),
        "bls_sde": cand.get("bls_sde"),
        "tls_period_d": cand.get("tls_period_d"),
        "tls_sde": cand.get("tls_sde"),
        "tls_depth": cand.get("tls_depth"),
        "n_transits_observed": vet.get("n_transits_observed"),
        "max_single_event_fraction": vet.get("max_single_event_fraction"),
        "gap_edge_in_transit_frac": vet.get("gap_edge_in_transit_frac"),
        "odd_depth": vet.get("odd_depth"),
        "even_depth": vet.get("even_depth"),
        "odd_even_sigma": vet.get("odd_even_sigma"),
        "odd_even_flag": vet.get("odd_even_flag"),
        "secondary_snr": vet.get("secondary_snr"),
        "v_shape_metric": vet.get("v_shape_metric"),
        "duration_to_circ_ratio": vet.get("duration_to_circ_ratio"),
        "sector_depth_p_value": vet.get("sector_depth_p_value"),
        "centroid_shift_arcsec": vet.get("centroid_shift_arcsec"),
        "centroid_shift_sigma": vet.get("centroid_shift_sigma"),
        "n_beb_capable_neighbors": vet.get("n_beb_capable_neighbors"),
        "rp_rearth": vet.get("rp_rearth"),
        "rp_rjup": vet.get("rp_rjup"),
        "a_au": vet.get("a_au"),
        "teq_k": vet.get("teq_k"),
        "insolation_searth": vet.get("insolation_searth"),
        "in_hz_optimistic": vet.get("in_hz_optimistic"),
        "in_hz_conservative": vet.get("in_hz_conservative"),
        "tsm_jwst": vet.get("tsm_jwst"),
        "rot_period_d": pre_lc.rotation_info.get("rot_period_d"),
        "rot_ls_power": pre_lc.rotation_info.get("rot_ls_power"),
        "n_flares_clipped": pre_lc.n_flares_clipped,
        "n_scatter_masked": pre_lc.n_scatter_masked,
        "exact_one_count": pre_lc.exact_one_count,
        "flags": ";".join(vet.get("flags", [])),
        "warnings": ";".join(vet.get("warnings", [])),
        "Tmag": _g("Tmag"),
        "Jmag": _g("Jmag"),
        "rad": _g("rad"),
        "mass": _g("mass"),
        "Teff": _g("Teff"),
        "contratio": _g("contratio"),
        "ra": _g("ra"),
        "dec": _g("dec"),
        "eclat": _g("eclat"),
        "priority_score": _g("priority_score"),
    }
    return row

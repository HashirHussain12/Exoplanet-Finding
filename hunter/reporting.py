"""9-panel diagnostic vetting sheets, Markdown vetting reports, and interactive HTML discovery dashboard."""

import html as _html
import json
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from .utils import json_safe


def _bin_phase_curve(phase, flux, bins=60, range_lim=(-0.5, 0.5)):
    """Compute median & error-on-median per phase bin for crisp visual overlays."""
    edges = np.linspace(range_lim[0], range_lim[1], bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    meds, errs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (phase >= lo) & (phase < hi)
        if m.sum() >= 3:
            vals = flux[m]
            med = float(np.nanmedian(vals))
            mad = float(np.nanmedian(np.abs(vals - med)) * 1.4826)
            meds.append(med)
            errs.append(mad / math.sqrt(m.sum()))
        else:
            meds.append(np.nan)
            errs.append(np.nan)
    return centers, np.array(meds), np.array(errs)


def save_candidate_plots(tic_id, pre_lc, cand, vet, star_row, outdir, pixel_vet=None, cand_dir=None, copy_legacy_top_level=False):
    """
    Generate the 9-panel vetting_sheet.png plus summary.json and backward-compatible
    top-level plots (flattened_lightcurve.png, bls_periodogram.png, phase_folded.png).
    """
    star_dir = os.path.join(outdir, f"TIC_{tic_id}")
    os.makedirs(star_dir, exist_ok=True)
    if cand_dir is None:
        cand_dir = os.path.join(star_dir, f"candidate_{cand.get('candidate_index', 1)}")
    os.makedirs(cand_dir, exist_ok=True)

    period = float(cand["period_d"])
    t0 = float(cand["t0_btjd"])
    dur = float(cand["duration_d"])
    depth = float(cand["depth"])

    time = pre_lc.time
    flux = pre_lc.flux

    sheet_path = os.path.join(cand_dir, "vetting_sheet.png")
    fig = plt.figure(figsize=(18, 13.5), constrained_layout=True)
    try:
        gs = fig.add_gridspec(3, 3)

        # Panel 1: Raw vs Detrended light curve + predicted transit ticks
        ax1 = fig.add_subplot(gs[0, 0])
        step_raw = max(1, len(pre_lc.raw_time) // 12000)
        step_det = max(1, len(time) // 12000)
        ax1.scatter(pre_lc.raw_time[::step_raw], pre_lc.raw_flux[::step_raw] + 0.015, s=1, color="0.65", alpha=0.5, label="Raw (+0.015)")
        ax1.scatter(time[::step_det], flux[::step_det], s=1, color="#1f2937", alpha=0.7, label="Detrended")
        for ev in vet.get("transit_events", [])[:40]:
            ax1.axvline(ev["tc_btjd"], color="#dc2626", alpha=0.35, linewidth=0.8)
        ax1.set_title(f"Light Curve ({len(pre_lc.sector_meta)} sec, origin={pre_lc.flux_origin})")
        ax1.set_xlabel("Time (BTJD)")
        ax1.set_ylabel("Normalized Flux")
        ax1.legend(loc="upper right", fontsize=7, markerscale=3)

        # Panel 2: BLS & TLS SDE Periodograms + 13.7d spacecraft alias band
        ax2 = fig.add_subplot(gs[0, 1])
        bls_out = cand.get("bls_out")
        if bls_out is not None and len(bls_out.get("periods", [])) > 0:
            ax2.plot(bls_out["periods"], bls_out["sde_spectrum"], color="#3b82f6", lw=0.7, alpha=0.85, label="BLS SDE (detrended)")
        tls_res = cand.get("tls_res")
        if tls_res is not None and getattr(tls_res, "periods", None) is not None:
            ax2.plot(tls_res.periods, tls_res.power, color="#dc2626", lw=0.9, alpha=0.9, label="TLS SDE")
        ax2.axvspan(13.3, 14.1, color="#f59e0b", alpha=0.22, label="13.7d TESS orbit")
        ax2.axvline(period, color="#111827", linestyle="--", lw=1.0, label=f"Best P={period:.4f}d")
        ax2.set_title(f"Periodograms (SDE={cand.get('sde', 0):.2f})")
        ax2.set_xlabel("Period (days)")
        ax2.set_ylabel("SDE")
        ax2.legend(loc="upper right", fontsize=7)

        # Panel 3: Full phase-folded light curve + binned curve
        ax3 = fig.add_subplot(gs[0, 2])
        if cand.get("signal_type") == "SINGLE_TRANSIT":
            win_st = (time >= t0 - 1.5) & (time <= t0 + 1.5)
            ax3.scatter(time[win_st] - t0, flux[win_st], s=4, color="#1f2937", alpha=0.6)
            ax3.set_title("Single-Transit Window (+/- 1.5 d)")
            ax3.set_xlabel("Time - T0 (days)")
        else:
            phase_full = ((time - t0) % period) / period
            phase_full = np.where(phase_full > 0.5, phase_full - 1.0, phase_full)
            step_ph = max(1, len(phase_full) // 15000)
            ax3.scatter(phase_full[::step_ph], flux[::step_ph], s=1.5, color="0.55", alpha=0.35)
            bc, bm, _ = _bin_phase_curve(phase_full, flux, bins=80, range_lim=(-0.5, 0.5))
            ax3.plot(bc, bm, color="#2563eb", lw=1.5, label="Binned")
            ax3.axvline(0.0, color="#dc2626", ls="--", lw=0.8, alpha=0.6)
            if vet.get("secondary_phase") is not None:
                sp = vet["secondary_phase"]
                sp = sp - 1.0 if sp > 0.5 else sp
                ax3.axvline(sp, color="#d97706", ls=":", lw=1.0, label=f"Max sec ({vet.get('secondary_snr', 0):.1f}s)")
            ax3.set_xlim(-0.5, 0.5)
            ax3.set_title("Full Phase Fold (Primary=0.0)")
            ax3.set_xlabel("Orbital Phase")
            ax3.legend(loc="lower right", fontsize=7)
        ax3.set_ylabel("Flux")

        # Panel 4: Zoomed transit fold + model + physical info box
        ax4 = fig.add_subplot(gs[1, 0])
        if cand.get("signal_type") == "SINGLE_TRANSIT":
            z_half = max(0.3, 3.0 * dur)
            dt_t0 = time - t0
            zm = np.abs(dt_t0) <= z_half
            ax4.scatter(dt_t0[zm] * 24.0, flux[zm], s=6, color="0.4", alpha=0.55)
            bc, bm, be = _bin_phase_curve(dt_t0[zm] * 24.0, flux[zm], bins=24, range_lim=(-z_half * 24.0, z_half * 24.0))
            ax4.errorbar(bc, bm, yerr=be, fmt="o-", color="#dc2626", ms=3.5, lw=1.2)
            ax4.set_xlabel("Hours from Mid-Transit")
        else:
            phase_hrs = ((time - t0 + 0.5 * period) % period - 0.5 * period) * 24.0
            z_hrs = max(2.0, 3.0 * dur * 24.0)
            zm = np.abs(phase_hrs) <= z_hrs
            ax4.scatter(phase_hrs[zm], flux[zm], s=4, color="0.45", alpha=0.45)
            bc, bm, be = _bin_phase_curve(phase_hrs[zm], flux[zm], bins=28, range_lim=(-z_hrs, z_hrs))
            ax4.errorbar(bc, bm, yerr=be, fmt="o", color="#1d4ed8", ms=3.5, capsize=1.5, label="Binned")
            if tls_res is not None and getattr(tls_res, "model_folded_phase", None) is not None:
                m_ph = (np.asarray(tls_res.model_folded_phase) - 0.5) * period * 24.0
                m_fl = np.asarray(tls_res.model_folded_model)
                m_zm = np.abs(m_ph) <= z_hrs
                ax4.plot(m_ph[m_zm], m_fl[m_zm], color="#dc2626", lw=1.8, label="TLS model")
            ax4.set_xlim(-z_hrs, z_hrs)
            ax4.set_xlabel("Hours from Mid-Transit")
        info_txt = (
            f"Rp={vet.get('rp_rearth', '?')} Re | Teq={vet.get('teq_k', '?')} K\n"
            f"S={vet.get('insolation_searth', '?')} Se | Score={vet.get('discovery_score', 0)}/100\n"
            f"{vet.get('disposition', '')}"
        )
        ax4.text(0.03, 0.05, info_txt, transform=ax4.transAxes, fontsize=7.5,
                 bbox=dict(boxstyle="round", facecolor="#f8fafc", alpha=0.9, edgecolor="#94a3b8"))
        ax4.set_title("Transit Zoom & Physical Fit")
        ax4.set_ylabel("Flux")

        # Panel 5: Odd vs Even transit depth comparison
        ax5 = fig.add_subplot(gs[1, 1])
        if cand.get("signal_type") == "SINGLE_TRANSIT":
            ax5.text(0.5, 0.5, "Single-Transit Event\n(No Odd/Even Split)", ha="center", va="center", transform=ax5.transAxes)
            ax5.set_title("Odd vs Even Check (N/A)")
        else:
            epoch_arr = np.floor((time - t0) / period + 0.5).astype(int)
            phase_hrs = ((time - t0 + 0.5 * period) % period - 0.5 * period) * 24.0
            z_hrs = max(2.0, 2.8 * dur * 24.0)
            zm = np.abs(phase_hrs) <= z_hrs
            odd_m = zm & (epoch_arr % 2 != 0)
            even_m = zm & (epoch_arr % 2 == 0)
            if odd_m.any():
                bc_o, bm_o, be_o = _bin_phase_curve(phase_hrs[odd_m], flux[odd_m], bins=20, range_lim=(-z_hrs, z_hrs))
                ax5.errorbar(bc_o, bm_o, yerr=be_o, fmt="s-", color="#2563eb", ms=3, lw=1.1, label="Odd")
            if even_m.any():
                bc_e, bm_e, be_e = _bin_phase_curve(phase_hrs[even_m], flux[even_m], bins=20, range_lim=(-z_hrs, z_hrs))
                ax5.errorbar(bc_e, bm_e, yerr=be_e, fmt="o-", color="#ea580c", ms=3, lw=1.1, label="Even")
            ax5.set_xlim(-z_hrs, z_hrs)
            ax5.set_title(f"Odd vs Even (diff = {vet.get('odd_even_sigma', 'N/A')} sigma)")
            ax5.set_xlabel("Hours from Mid-Transit")
            ax5.set_ylabel("Flux")
            ax5.legend(loc="lower right", fontsize=7.5)

        # Panel 6: Secondary eclipse zoom
        ax6 = fig.add_subplot(gs[1, 2])
        if cand.get("signal_type") == "SINGLE_TRANSIT":
            ax6.text(0.5, 0.5, "Single-Transit Event\n(No Secondary Phase)", ha="center", va="center", transform=ax6.transAxes)
            ax6.set_title("Secondary Eclipse Check (N/A)")
        else:
            sec_ph = vet.get("secondary_phase") or 0.5
            ph01 = ((time - t0) % period) / period
            sec_hrs = ((ph01 - sec_ph + 0.5) % 1.0 - 0.5) * period * 24.0
            z_hrs = max(2.0, 3.0 * dur * 24.0)
            zm = np.abs(sec_hrs) <= z_hrs
            ax6.scatter(sec_hrs[zm], flux[zm], s=4, color="0.55", alpha=0.4)
            bc_s, bm_s, be_s = _bin_phase_curve(sec_hrs[zm], flux[zm], bins=20, range_lim=(-z_hrs, z_hrs))
            ax6.errorbar(bc_s, bm_s, yerr=be_s, fmt="o", color="#d97706", ms=3)
            ax6.axvline(0.0, color="#dc2626", ls="--", lw=0.8)
            ax6.set_xlim(-z_hrs, z_hrs)
            ax6.set_title(f"Strongest Sec Dip @ ph={sec_ph:.2f} ({vet.get('secondary_snr', 0):.1f}s)")
            ax6.set_xlabel("Hours from Secondary Phase")
            ax6.set_ylabel("Flux")

        # Panel 7: Individual transit gallery (up to 9 individual transits stacked/offset)
        ax7 = fig.add_subplot(gs[2, 0])
        evs = vet.get("transit_events", [])
        # Show up to 8 highest-SNR or evenly spaced events
        show_evs = evs[:8] if len(evs) <= 8 else [evs[i] for i in np.linspace(0, len(evs) - 1, 8, dtype=int)]
        if show_evs:
            offset_step = max(depth * 2.5, 0.005)
            for idx_ev, ev in enumerate(show_evs):
                tc = ev["tc_btjd"]
                m_ev = np.abs(time - tc) <= max(0.15, 2.0 * dur)
                if m_ev.sum() > 0:
                    y_off = flux[m_ev] - idx_ev * offset_step
                    ax7.scatter((time[m_ev] - tc) * 24.0, y_off, s=6, alpha=0.75)
                    ax7.text(max(0.15, 2.0 * dur) * 24.0 * 0.52, 1.0 - idx_ev * offset_step + 0.1 * offset_step,
                             f"S{ev['sector']} E{ev['epoch']} ({ev['snr']:.1f}s)", fontsize=6.5)
            ax7.axvline(0.0, color="#dc2626", ls=":", lw=0.8)
            ax7.set_title(f"Individual Transit Gallery ({len(evs)} observed)")
            ax7.set_xlabel("Hours from Transit Center")
            ax7.set_ylabel("Flux (offset)")
        else:
            ax7.text(0.5, 0.5, "No populated epochs", ha="center", va="center", transform=ax7.transAxes)
            ax7.set_title("Individual Transit Gallery")

        # Panel 8: Sector-by-sector depth consistency
        ax8 = fig.add_subplot(gs[2, 1])
        sec_depths = vet.get("sector_depths", [])
        if sec_depths:
            xs = np.arange(len(sec_depths))
            ys = [s["depth"] * 1e3 for s in sec_depths]
            yes = [s["depth_err"] * 1e3 for s in sec_depths]
            labels = [f"S{s['sector']}" for s in sec_depths]
            ax8.errorbar(xs, ys, yerr=yes, fmt="o", color="#0f766e", capsize=3)
            ax8.axhline(depth * 1e3, color="#dc2626", ls="--", lw=1.0, label=f"Mean {depth * 1e3:.2f} ppt")
            ax8.set_xticks(xs)
            ax8.set_xticklabels(labels, rotation=45, fontsize=7.5)
            ax8.set_ylabel("Depth (ppt)")
            ax8.set_title(f"Per-Sector Depth (p={vet.get('sector_depth_p_value', 1.0):.3f})")
            ax8.legend(loc="upper right", fontsize=7.5)
        else:
            ax8.text(0.5, 0.5, "No per-sector depths", ha="center", va="center", transform=ax8.transAxes)
            ax8.set_title("Per-Sector Depth Consistency")

        # Panel 9: TPF Difference Image + Centroid + Neighbors OR Vetting Scorecard
        ax9 = fig.add_subplot(gs[2, 2])
        pdata = pixel_vet.get("plot_data") if pixel_vet else None
        if pdata is not None and pdata.get("diff_img") is not None:
            im = ax9.imshow(pdata["diff_img"], origin="lower", cmap="viridis")
            fig.colorbar(im, ax=ax9, fraction=0.046, pad=0.04, label="OOT - In (e-/s)")
            # Highlight aperture boundary
            ap = pdata["ap_mask"]
            for r_i in range(ap.shape[0]):
                for c_i in range(ap.shape[1]):
                    if ap[r_i, c_i]:
                        ax9.add_patch(plt.Rectangle((c_i - 0.5, r_i - 0.5), 1, 1, fill=False, edgecolor="white", lw=0.8, alpha=0.6))
            oc = pdata["oot_centroid"]
            dc = pdata["diff_centroid"]
            ax9.plot(oc[0], oc[1], marker="+", color="cyan", ms=11, mew=2, label="OOT centroid")
            ax9.plot(dc[0], dc[1], marker="x", color="#ef4444", ms=10, mew=2, label="Diff centroid")
            for nb in pdata.get("pix_neighbors", [])[:12]:
                if -0.5 <= nb["px"] <= pdata["diff_img"].shape[1] - 0.5 and -0.5 <= nb["py"] <= pdata["diff_img"].shape[0] - 0.5:
                    col = "#f59e0b" if nb["beb_capable"] else "0.75"
                    ax9.scatter(nb["px"], nb["py"], s=25, facecolors="none", edgecolors=col, lw=1.2)
            ax9.set_title(
                f"TPF Diff S{pdata['sector']} | shift={pixel_vet.get('centroid_shift_arcsec', '?')}\" "
                f"({pixel_vet.get('centroid_shift_sigma', '?')}s)"
            )
            ax9.legend(loc="upper right", fontsize=6.5)
        else:
            ax9.axis("off")
            flags_str = ", ".join(vet.get("flags", [])) or "None"
            warn_str = ", ".join(vet.get("warnings", [])) or "None"
            summary_txt = (
                f"VETTING SCORECARD (Pixel vet skipped/unavailable)\n"
                f"----------------------------------------------\n"
                f"Disposition:   {vet.get('disposition')}\n"
                f"Score:         {vet.get('discovery_score')} / 100\n"
                f"SDE / SNR:     {cand.get('sde', 0):.2f} / {cand.get('snr', 0):.2f}\n"
                f"Observed N_tr: {vet.get('n_transits_observed')}\n"
                f"Single-ev fr:  {vet.get('max_single_event_fraction')}\n"
                f"Gap-edge fr:   {vet.get('gap_edge_in_transit_frac')}\n"
                f"Odd/Even sig:  {vet.get('odd_even_sigma')}\n"
                f"Dur / T_circ:  {vet.get('duration_to_circ_ratio')}\n"
                f"Rot Period:    {pre_lc.rotation_info.get('rot_period_d')} d\n"
                f"Flags:         {flags_str}\n"
                f"Warnings:      {warn_str}\n"
            )
            ax9.text(0.02, 0.95, summary_txt, va="top", family="monospace", fontsize=8.5,
                     bbox=dict(boxstyle="round", facecolor="#f1f5f9", edgecolor="#cbd5e1"))

        fig.suptitle(
            f"TIC {tic_id} (Cand {cand.get('candidate_index', 1)}) | "
            f"P={period:.5f} d | Depth={depth * 100:.3f}% | Rp={vet.get('rp_rearth', '?')} Re | "
            f"{vet.get('disposition')} (Score {vet.get('discovery_score', 0)})",
            fontsize=13, fontweight="bold",
        )
        fig.savefig(sheet_path, dpi=140)
    finally:
        plt.close(fig)

    # Backward-compatible top-level plots for Candidate 1
    if copy_legacy_top_level or cand.get("candidate_index", 1) == 1:
        _save_legacy_individual_plots(tic_id, pre_lc, cand, star_dir)
        shutil.copyfile(sheet_path, os.path.join(star_dir, "vetting_sheet.png"))

    # Write candidate summary.json
    summary_payload = {
        "tic_id": int(tic_id),
        "candidate_index": int(cand.get("candidate_index", 1)),
        "signal_type": cand.get("signal_type", "PERIODIC"),
        "source": cand.get("source", "TLS"),
        "period_days": cand.get("period_d"),
        "t0_btjd": cand.get("t0_btjd"),
        "duration_days": cand.get("duration_d"),
        "depth": cand.get("depth"),
        "sde": cand.get("sde"),
        "snr": cand.get("snr"),
        "star": dict(star_row) if isinstance(star_row, dict) else star_row.to_dict(),
        "preprocessing": {
            "n_sectors": len(pre_lc.sector_meta),
            "sectors": pre_lc.sector_meta,
            "flux_origin": pre_lc.flux_origin,
            "needs_dilution_corr": pre_lc.needs_dilution_corr,
            "median_crowdsap": pre_lc.median_crowdsap,
            "baseline_days": pre_lc.baseline_days,
            "duty_cycle": pre_lc.duty_cycle,
            "n_flares_clipped": pre_lc.n_flares_clipped,
            "n_scatter_masked": pre_lc.n_scatter_masked,
            "n_edge_trimmed": pre_lc.n_edge_trimmed,
            "exact_one_count": pre_lc.exact_one_count,
            "rotation": pre_lc.rotation_info,
        },
        "vetting": vet,
    }
    with open(os.path.join(cand_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(summary_payload), f, indent=2)

    return sheet_path


def _save_legacy_individual_plots(tic_id, pre_lc, cand, star_dir):
    """Save flattened_lightcurve.png, bls_periodogram.png, and phase_folded.png cleanly."""
    fig1, ax1 = plt.subplots(figsize=(11, 3.6))
    try:
        step = max(1, len(pre_lc.time) // 15000)
        ax1.scatter(pre_lc.time[::step], pre_lc.flux[::step], s=1.2, color="#1f2937")
        ax1.set_xlabel("Time (BTJD)")
        ax1.set_ylabel("Normalized Flux")
        ax1.set_title(f"TIC {tic_id} - Detrended Light Curve")
        fig1.tight_layout()
        fig1.savefig(os.path.join(star_dir, "flattened_lightcurve.png"), dpi=120)
    finally:
        plt.close(fig1)

    bls_out = cand.get("bls_out")
    if bls_out is not None and len(bls_out.get("periods", [])) > 0:
        fig2, ax2 = plt.subplots(figsize=(10, 3.6))
        try:
            ax2.plot(bls_out["periods"], bls_out["sde_spectrum"], color="#1d4ed8", lw=0.7)
            ax2.axvline(cand["period_d"], color="#dc2626", ls="--", lw=1.0)
            ax2.set_xlabel("Period (days)")
            ax2.set_ylabel("BLS SDE (detrended)")
            ax2.set_title(f"TIC {tic_id} - BLS Periodogram")
            fig2.tight_layout()
            fig2.savefig(os.path.join(star_dir, "bls_periodogram.png"), dpi=120)
        finally:
            plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(9, 4.2))
    try:
        p = float(cand["period_d"])
        t0 = float(cand["t0_btjd"])
        ph = (pre_lc.time - t0 + 0.5 * p) % p - 0.5 * p
        ph_norm = ph / p
        zm = np.abs(ph_norm) <= 0.3
        ax3.scatter(ph_norm[zm], pre_lc.flux[zm], s=2, color="0.45", alpha=0.5)
        bc, bm, be = _bin_phase_curve(ph_norm[zm], pre_lc.flux[zm], bins=40, range_lim=(-0.3, 0.3))
        ax3.errorbar(bc, bm, yerr=be, fmt="o-", color="#dc2626", ms=3, lw=1.1)
        ax3.set_xlim(-0.3, 0.3)
        ax3.set_xlabel("Orbital Phase")
        ax3.set_ylabel("Normalized Flux")
        ax3.set_title(f"TIC {tic_id} - Phase Fold (P={p:.5f} d)")
        fig3.tight_layout()
        fig3.savefig(os.path.join(star_dir, "phase_folded.png"), dpi=120)
    finally:
        plt.close(fig3)


def write_vetting_report_md(tic_id, pre_lc, cand, vet, star_row, outdir, cand_dir=None):
    """Write an actionable Markdown vetting report for promising or deep-dive candidates."""
    star_dir = os.path.join(outdir, f"TIC_{tic_id}")
    target_dir = cand_dir or star_dir
    os.makedirs(target_dir, exist_ok=True)
    report_path = os.path.join(target_dir, "vetting_report.md")

    def _g(k, fmt=None):
        val = star_row.get(k) if isinstance(star_row, dict) else getattr(star_row, k, None)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "N/A"
        return fmt.format(val) if fmt else str(val)

    flags = vet.get("flags", [])
    warnings = vet.get("warnings", [])

    def _status(check_flags):
        if any(f in flags for f in check_flags):
            return "FAIL"
        if any(w in warnings for w in check_flags):
            return "WARN"
        return "PASS"

    lines = [
        f"# Candidate Vetting Report: TIC {tic_id} (Candidate {cand.get('candidate_index', 1)})",
        "",
        f"- **Disposition:** `{vet.get('disposition')}`",
        f"- **Discovery Score:** `{vet.get('discovery_score', 0)} / 100`",
        f"- **Signal Type / Source:** `{cand.get('signal_type', 'PERIODIC')}` via `{cand.get('source', 'TLS')}`",
        f"- **ExoFOP-TESS Link:** https://exofop.ipac.caltech.edu/tess/target.php?id={tic_id}",
        "",
        "## 1. Host Star Properties (TIC v8)",
        "| Property | Value |",
        "|---|---|",
        f"| Tmag / Jmag | {_g('Tmag', '{:.2f}')} / {_g('Jmag', '{:.2f}')} |",
        f"| Radius / Mass | {_g('rad', '{:.3f}')} R_sun / {_g('mass', '{:.3f}')} M_sun |",
        f"| Teff / logg | {_g('Teff', '{:.0f}')} K / {_g('logg', '{:.2f}')} |",
        f"| TIC Contratio / Distance | {_g('contratio', '{:.3f}')} / {_g('d', '{:.1f}')} pc |",
        f"| Sectors / Origin | {len(pre_lc.sector_meta)} ({pre_lc.baseline_days:.1f} d span, {pre_lc.flux_origin}) |",
        f"| Rotation Estimate | {pre_lc.rotation_info.get('rot_period_d')} d (LS power {pre_lc.rotation_info.get('rot_ls_power')}) |",
        "",
        "## 2. Candidate Planet & Habitability Metrics",
        "| Parameter | Value |",
        "|---|---|",
        f"| Orbital Period | {cand.get('period_d'):.6f} d |",
        f"| Epoch T0 | {cand.get('t0_btjd'):.5f} BTJD |",
        f"| Transit Duration / Depth | {cand.get('duration_d', 0) * 24:.2f} hr / {cand.get('depth', 0) * 100:.4f}% |",
        f"| SDE / SNR | {cand.get('sde', 0):.2f} / {cand.get('snr', 0):.2f} |",
        f"| Planet Radius | {vet.get('rp_rearth')} R_earth ({vet.get('rp_rjup')} R_jup) |",
        f"| Semi-Major Axis / Teq | {vet.get('a_au')} AU / {vet.get('teq_k')} K |",
        f"| Insolation Flux | {vet.get('insolation_searth')} S_earth |",
        f"| Habitable Zone (Opt / Cons) | {vet.get('in_hz_optimistic')} / {vet.get('in_hz_conservative')} |",
        f"| JWST TSM | {vet.get('tsm_jwst')} |",
        "",
        "## 3. Automated Vetting Checklist",
        "| Check | Result | Metric / Notes |",
        "|---|---|---|",
        f"| Multi-Transit Repeatability | {_status(['SINGLE_EVENT_DOMINATED'])} | N_obs={vet.get('n_transits_observed')}, max_single_frac={vet.get('max_single_event_fraction')} |",
        f"| Gap-Edge / Scatter Avoidance | {_status(['GAP_EDGE_DOMINATED', 'GAP_EDGE_PARTIAL'])} | gap_edge_frac={vet.get('gap_edge_in_transit_frac')}, scatter_masked={pre_lc.n_scatter_masked} |",
        f"| Odd-Even Depth Consistency | {_status(['ODD_EVEN_MISMATCH'])} | odd_even_sigma={vet.get('odd_even_sigma')} |",
        f"| Secondary Eclipse Absence | {_status(['SECONDARY_ECLIPSE'])} | max_sec_snr={vet.get('secondary_snr')} @ phase={vet.get('secondary_phase')} |",
        f"| Physical Radius / V-Shape | {_status(['RADIUS_TOO_LARGE_EB', 'INFLATED_OR_GRAZING', 'V_SHAPED_TRANSIT'])} | Rp={vet.get('rp_rearth')} Re, v_shape={vet.get('v_shape_metric')} |",
        f"| Keplerian Duration Ratio | {_status(['DURATION_ANOMALY'])} | T_obs / T_circ = {vet.get('duration_to_circ_ratio')} |",
        f"| Rotation & Orbit Alias | {_status(['SPACECRAFT_ALIAS_RISK', 'NEAR_SPACECRAFT_PERIOD', 'ROTATION_ALIAS'])} | rot_P={pre_lc.rotation_info.get('rot_period_d')} d |",
        f"| Sector Depth Consistency | {_status(['SECTOR_DEPTH_MISMATCH'])} | chi2 p-val={vet.get('sector_depth_p_value')} |",
        f"| Pixel Centroid & Neighbors | {_status(['CENTROID_OFFSET_BEB', 'APERTURE_DEPTH_INCREASE_BEB', 'BEB_CAPABLE_NEIGHBOR'])} | shift={vet.get('centroid_shift_arcsec')}\" ({vet.get('centroid_shift_sigma')}s), BEB_neighbors={vet.get('n_beb_capable_neighbors')} |",
        "",
    ]

    upcoming = vet.get("upcoming_transits_utc", [])
    if upcoming:
        lines.extend([
            "## 4. Upcoming Predicted Transit Windows (UTC)",
            "| Epoch | Ingress (UTC) | Midpoint (UTC) | Egress (UTC) |",
            "|---|---|---|---|",
        ])
        for u_ev in upcoming:
            lines.append(f"| {u_ev['epoch']} | {u_ev['ingress_utc']} | {u_ev['midpoint_utc']} | {u_ev['egress_utc']} |")
        lines.append("")

    lines.extend([
        "## 5. Next Steps Toward Discovery Validation",
        "1. Open the ExoFOP-TESS target page above and check **Notes**, **Imaging**, **Spectroscopy**, and **CTOI** tabs to verify no unpublished CTOI exists.",
        "2. Visually inspect `vetting_sheet.png` (specifically the Individual Transit Gallery and TPF Difference Image).",
        "3. Run `TRICERATOPS` statistical validation (false-positive probability FPP < 0.015) using the TPF and neighbor table.",
        "4. If FPP < 0.015 and pixel centroid is clean, prepare a Community TOI (CTOI) submission on ExoFOP-TESS or schedule ground-based follow-up using the UTC windows above.",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    if cand.get("candidate_index", 1) == 1 and target_dir != star_dir:
        shutil.copyfile(report_path, os.path.join(star_dir, "vetting_report.md"))
    return report_path


def generate_discovery_dashboard(outdir, master_df):
    """
    Generate a self-contained interactive HTML discovery dashboard at <outdir>/discovery_dashboard.html.
    Safely handles legacy CSV rows missing newer vetting columns.
    """
    os.makedirs(outdir, exist_ok=True)
    dash_path = os.path.join(outdir, "discovery_dashboard.html")

    if master_df is None or master_df.empty:
        rows = []
    else:
        df = master_df.copy()
        if "discovery_score" in df.columns:
            sort_cols = [c for c in ("discovery_score", "tls_sde", "sde", "bls_power") if c in df.columns]
            df = df.sort_values(by=sort_cols, ascending=False, na_position="last")
        rows = json_safe(df.to_dict(orient="records"))

    total_stars = len({r.get("TIC") for r in rows if r.get("TIC") is not None})
    tier1 = sum(1 for r in rows if r.get("disposition") == "TIER_1_STRONG_CANDIDATE")
    tier2 = sum(1 for r in rows if r.get("disposition") == "TIER_2_PROMISING_CANDIDATE")
    single_tr = sum(1 for r in rows if r.get("disposition") == "SINGLE_TRANSIT_CANDIDATE")
    hz_count = sum(1 for r in rows if r.get("in_hz_optimistic") is True and str(r.get("disposition", "")).startswith(("TIER_", "SINGLE_")))

    # Attach relative vetting_sheet path if present on disk
    for r in rows:
        tic = r.get("TIC")
        cidx = r.get("candidate_index", 1) or 1
        rel_cand = f"TIC_{tic}/candidate_{int(cidx)}/vetting_sheet.png"
        rel_top = f"TIC_{tic}/vetting_sheet.png"
        rel_legacy = f"TIC_{tic}/phase_folded.png"
        if os.path.exists(os.path.join(outdir, rel_cand)):
            r["_img"] = rel_cand
        elif os.path.exists(os.path.join(outdir, rel_top)):
            r["_img"] = rel_top
        elif os.path.exists(os.path.join(outdir, rel_legacy)):
            r["_img"] = rel_legacy
        else:
            r["_img"] = ""

    data_json = json.dumps(rows)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TESS Exoplanet Discovery Dashboard</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1f2937; --text: #e5e7eb;
    --muted: #9ca3af; --accent: #38bdf8; --good: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 1.6rem; }}
  .subtitle {{ color: var(--muted); margin-bottom: 20px; font-size: 0.92rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .val {{ font-size: 1.7rem; font-weight: 700; color: var(--accent); }}
  .kpi .lbl {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; align-items: center; }}
  input[type="search"] {{ background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 8px 12px; border-radius: 8px; min-width: 240px; }}
  .pill {{ background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 7px 12px; border-radius: 999px; cursor: pointer; font-size: 0.82rem; }}
  .pill.active {{ background: #0284c7; border-color: #38bdf8; color: white; }}
  .table-wrap {{ overflow-x: auto; background: var(--card); border: 1px solid var(--border); border-radius: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ cursor: pointer; color: var(--muted); font-weight: 600; background: #0f172a; user-select: none; }}
  th:hover {{ color: var(--text); }}
  tr:hover {{ background: #1e293b66; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; display: inline-block; }}
  .b-tier1 {{ background: #14532d; color: #86efac; }}
  .b-tier2 {{ background: #1e3a8a; color: #93c5fd; }}
  .b-single {{ background: #4c1d95; color: #ddd6fe; }}
  .b-fp {{ background: #7f1d1d; color: #fca5a5; }}
  .b-sub {{ background: #374151; color: #d1d5db; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .btn {{ background: #1e293b; border: 1px solid #334155; color: var(--text); padding: 4px 9px; border-radius: 6px; cursor: pointer; font-size: 0.78rem; }}
  .btn:hover {{ background: #334155; }}
  .modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.82); z-index: 50; align-items: center; justify-content: center; padding: 24px; }}
  .modal.open {{ display: flex; }}
  .modal-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; max-width: 94vw; max-height: 92vh; overflow: auto; padding: 16px; }}
  .modal-card img {{ max-width: 100%; height: auto; border-radius: 6px; }}
</style>
</head>
<body>
  <h1>TESS Exoplanet Discovery Dashboard</h1>
  <div class="subtitle">Interactive candidate ranking, vetting diagnostics, and ExoFOP-TESS follow-up triage</div>

  <div class="kpis">
    <div class="kpi"><div class="val">{total_stars}</div><div class="lbl">Unique Stars Analyzed</div></div>
    <div class="kpi"><div class="val" style="color:#22c55e">{tier1}</div><div class="lbl">Tier 1 Strong Candidates</div></div>
    <div class="kpi"><div class="val" style="color:#60a5fa">{tier2}</div><div class="lbl">Tier 2 Promising</div></div>
    <div class="kpi"><div class="val" style="color:#c084fc">{single_tr}</div><div class="lbl">Single-Transit Events</div></div>
    <div class="kpi"><div class="val" style="color:#f59e0b">{hz_count}</div><div class="lbl">Habitable Zone Candidates</div></div>
  </div>

  <div class="controls">
    <input id="searchBox" type="search" placeholder="Filter by TIC ID, disposition, flags..." />
    <button class="pill active" data-filter="ALL">All ({len(rows)})</button>
    <button class="pill" data-filter="CANDIDATES">Tier 1 &amp; 2 ({tier1 + tier2})</button>
    <button class="pill" data-filter="SINGLE">Single Transits ({single_tr})</button>
    <button class="pill" data-filter="HZ">Habitable Zone ({hz_count})</button>
    <button class="pill" data-filter="FP">Rejected / FP</button>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th data-col="TIC">TIC</th>
          <th data-col="discovery_score">Score</th>
          <th data-col="disposition">Disposition</th>
          <th data-col="period_d">Period (d)</th>
          <th data-col="sde">SDE</th>
          <th data-col="rp_rearth">Rp (Re)</th>
          <th data-col="teq_k">Teq (K)</th>
          <th data-col="Tmag">Tmag</th>
          <th data-col="n_sectors">Sectors</th>
          <th data-col="n_transits_observed">N_tr</th>
          <th>Vetting Flags</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>

  <div id="modal" class="modal" onclick="if(event.target===this)this.classList.remove('open')">
    <div class="modal-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <strong id="modalTitle">Vetting Sheet</strong>
        <button class="btn" onclick="document.getElementById('modal').classList.remove('open')">Close</button>
      </div>
      <img id="modalImg" src="" alt="Vetting Sheet" />
    </div>
  </div>

<script>
const ROWS = {data_json};
let activeFilter = "ALL";
let sortCol = "discovery_score";
let sortDesc = true;

function badgeClass(d) {{
  if (!d) return "b-sub";
  if (d === "TIER_1_STRONG_CANDIDATE") return "b-tier1";
  if (d === "TIER_2_PROMISING_CANDIDATE") return "b-tier2";
  if (d === "SINGLE_TRANSIT_CANDIDATE") return "b-single";
  if (d.startsWith("LIKELY_") || d.startsWith("SYSTEMATIC") || d.startsWith("STELLAR")) return "b-fp";
  return "b-sub";
}}

function fmt(v, dec=2) {{
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  if (typeof v === "number") return v.toFixed(dec);
  return String(v);
}}

function openPreview(tic, img) {{
  document.getElementById("modalTitle").textContent = "TIC " + tic + " Diagnostic Vetting Sheet";
  document.getElementById("modalImg").src = img;
  document.getElementById("modal").classList.add("open");
}}

function render() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  let filtered = ROWS.filter(r => {{
    const d = r.disposition || "";
    if (activeFilter === "CANDIDATES" && !d.startsWith("TIER_")) return false;
    if (activeFilter === "SINGLE" && d !== "SINGLE_TRANSIT_CANDIDATE") return false;
    if (activeFilter === "HZ" && !(r.in_hz_optimistic === true && (d.startsWith("TIER_") || d === "SINGLE_TRANSIT_CANDIDATE"))) return false;
    if (activeFilter === "FP" && !(d.startsWith("LIKELY_") || d.startsWith("SYSTEMATIC") || d.startsWith("STELLAR"))) return false;
    if (!q) return true;
    const hay = `${{r.TIC}} ${{d}} ${{r.flags || ""}} ${{r.warnings || ""}}`.toLowerCase();
    return hay.includes(q);
  }});

  filtered.sort((a, b) => {{
    const va = a[sortCol] ?? a["tls_sde"] ?? a["bls_power"] ?? -Infinity;
    const vb = b[sortCol] ?? b["tls_sde"] ?? b["bls_power"] ?? -Infinity;
    if (va < vb) return sortDesc ? 1 : -1;
    if (va > vb) return sortDesc ? -1 : 1;
    return 0;
  }});

  const tbody = document.getElementById("tbody");
  tbody.innerHTML = filtered.map(r => {{
    const p = r.period_d ?? r.tls_period_d ?? r.bls_period_d;
    const sde = r.sde ?? r.tls_sde ?? r.bls_sde;
    const d = r.disposition || "LEGACY_RUN";
    const flags = [r.flags, r.warnings].filter(Boolean).join(" | ") || "-";
    const imgBtn = r._img ? `<button class="btn" onclick="openPreview(${{r.TIC}}, '${{r._img}}')">Plot</button>` : "";
    const exofop = `<a class="btn" target="_blank" href="https://exofop.ipac.caltech.edu/tess/target.php?id=${{r.TIC}}">ExoFOP</a>`;
    return `<tr>
      <td><strong>TIC ${{r.TIC}}</strong></td>
      <td>${{fmt(r.discovery_score, 1)}}</td>
      <td><span class="badge ${{badgeClass(d)}}">${{d}}</span></td>
      <td>${{fmt(p, 4)}}</td>
      <td>${{fmt(sde, 2)}}</td>
      <td>${{fmt(r.rp_rearth, 2)}}</td>
      <td>${{fmt(r.teq_k, 0)}}</td>
      <td>${{fmt(r.Tmag, 2)}}</td>
      <td>${{r.n_sectors ?? "-"}}</td>
      <td>${{r.n_transits_observed ?? "-"}}</td>
      <td style="max-width:240px;overflow:hidden;text-overflow:ellipsis;" title="${{flags}}">${{flags}}</td>
      <td>${{imgBtn}} ${{exofop}}</td>
    </tr>`;
  }}).join("");
}}

document.querySelectorAll(".pill").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    render();
  }});
}});
document.getElementById("searchBox").addEventListener("input", render);
document.querySelectorAll("th[data-col]").forEach(th => {{
  th.addEventListener("click", () => {{
    const c = th.dataset.col;
    if (sortCol === c) sortDesc = !sortDesc;
    else {{ sortCol = c; sortDesc = true; }}
    render();
  }});
}});
render();
</script>
</body>
</html>
"""
    with open(dash_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return dash_path

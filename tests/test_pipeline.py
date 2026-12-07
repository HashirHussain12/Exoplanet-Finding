"""Automated integration and unit tests for the TESS Exoplanet Hunter v2.0 suite."""

import math
import os
import shutil

import numpy as np
import pandas as pd

from hunter.catalog import _apply_shard_filter
from hunter.config import build_config
from hunter.pipeline import analyze_preprocessed_star
from hunter.preprocess import clean_and_detrend_lightcurves
from hunter.reporting import generate_discovery_dashboard
from hunter.single_transit import search_single_transits
from hunter.transit_search import run_keplerian_bls, run_tls_candidate_search
from kaggle.merge_state import merge_directories
from tess_exoplanet_hunter import _parse_shard_spec, update_master_summary


def _make_sector_arrays(t_start, t_end, cadence_min=2.0, noise_ppm=450.0, rot_p=8.2, rot_amp=0.0012, seed=0):
    rng = np.random.default_rng(seed)
    dt = cadence_min / (24.0 * 60.0)
    t = np.arange(t_start, t_end, dt)
    # Remove a realistic 0.8d mid-sector downlink gap
    mid = 0.5 * (t_start + t_end)
    keep = (t < mid - 0.4) | (t > mid + 0.4)
    t = t[keep]
    rot = rot_amp * np.sin(2.0 * np.pi * t / rot_p + 0.3)
    flux = 1.0 + rot + rng.normal(0.0, noise_ppm * 1e-6, size=len(t))
    err = np.full_like(flux, noise_ppm * 1e-6)
    return t, flux, err


def _inject_box_transit(time, flux, period, t0, duration, depth):
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    # Smooth ingress/egress trapezoid (15% ingress/egress each) for realistic U-shape
    abs_p = np.abs(phase)
    half_d = 0.5 * duration
    flat_half = 0.35 * duration
    in_flat = abs_p <= flat_half
    in_wing = (abs_p > flat_half) & (abs_p <= half_d)
    flux[in_flat] -= depth
    if in_wing.any():
        frac = 1.0 - (abs_p[in_wing] - flat_half) / max(half_d - flat_half, 1e-6)
        flux[in_wing] -= depth * frac


def test_multiplanet_rocky_injection_and_recovery(tmp_path):
    """Test 1: 4-sector gapped M-dwarf with rotation, flares, scatter burst, and 2 rocky planets."""
    rng = np.random.default_rng(101)
    r_star = 0.35
    star_row = {
        "ID": 900001, "Tmag": 11.0, "Jmag": 8.6, "rad": r_star, "mass": 0.34,
        "Teff": 3400.0, "lum": 0.015, "contratio": 0.01, "ra": 90.0, "dec": -66.5,
    }
    p1, t0_1, dur_1, rp1_true = 3.412, 1501.4, 0.075, 1.45
    p2, t0_2, dur_2, rp2_true = 9.185, 1504.2, 0.105, 1.85
    depth1 = ((rp1_true / 109.076) / r_star) ** 2
    depth2 = ((rp2_true / 109.076) / r_star) ** 2

    sector_ranges = [(1500.0, 1526.0), (1528.0, 1554.0), (1556.0, 1582.0), (1584.0, 1610.0)]
    sector_lcs = []
    for idx, (s0, s1) in enumerate(sector_ranges):
        t, f, fe = _make_sector_arrays(s0, s1, noise_ppm=420.0, rot_p=8.2, rot_amp=0.0012, seed=10 + idx)
        _inject_box_transit(t, f, p1, t0_1, dur_1, depth1)
        _inject_box_transit(t, f, p2, t0_2, dur_2, depth2)

        # Inject upward M-dwarf flares
        flare_idx = rng.choice(len(t), size=4, replace=False)
        f[flare_idx] += 0.03

        # Inject an orbit-edge scatter burst in sector 1
        if idx == 0:
            edge = t < (s0 + 0.15)
            f[edge] += rng.normal(0.0, 0.008, size=int(edge.sum()))

        sector_lcs.append({
            "sector": idx + 1, "author": "SPOC", "flux_origin": "PDCSAP",
            "needs_dilution_corr": False, "crowdsap": 0.99, "cadence_sec": 120.0,
            "time": t, "flux": f, "flux_err": fe,
        })

    cfg = build_config("mdwarf_rocky", {
        "output_dir": str(tmp_path),
        "max_planets_per_star": 2,
        "enable_pixel_vetting": False,
        "enable_single_transit_search": False,
        "period_max": 20.0,
    })
    pre_lc = clean_and_detrend_lightcurves(900001, sector_lcs, cfg)
    assert pre_lc is not None
    assert pre_lc.exact_one_count <= 2
    assert pre_lc.n_flares_clipped >= 4
    assert pre_lc.n_edge_trimmed > 0

    rows = analyze_preprocessed_star(900001, pre_lc, star_row, cfg, str(tmp_path), write_reports=True)
    assert len(rows) == 2

    recovered_periods = sorted([r["period_d"] for r in rows])
    assert abs(recovered_periods[0] - p1) / p1 < 0.002
    assert abs(recovered_periods[1] - p2) / p2 < 0.002

    for r in rows:
        true_rp = rp1_true if abs(r["period_d"] - p1) < 0.1 else rp2_true
        assert abs(r["rp_rearth"] - true_rp) / true_rp < 0.18
        assert r["disposition"] in {"TIER_1_STRONG_CANDIDATE", "TIER_2_PROMISING_CANDIDATE"}

    assert os.path.exists(tmp_path / "TIC_900001" / "candidate_1" / "vetting_sheet.png")
    assert os.path.exists(tmp_path / "TIC_900001" / "candidate_1" / "vetting_report.md")


def test_eclipsing_binary_rejection(tmp_path):
    """Test 2: Alternating 1.2% / 0.4% eclipsing binary must be rejected as LIKELY_ECLIPSING_BINARY."""
    star_row = {"ID": 900002, "Tmag": 10.5, "rad": 0.65, "mass": 0.65, "Teff": 4200.0, "contratio": 0.0}
    sector_lcs = []
    p_half = 3.20
    t0 = 1601.0
    dur = 0.11

    for idx, (s0, s1) in enumerate([(1600.0, 1626.0), (1628.0, 1654.0)]):
        t, f, fe = _make_sector_arrays(s0, s1, noise_ppm=400.0, rot_p=11.0, rot_amp=0.0005, seed=20 + idx)
        # Odd epochs = 1.2% primary, Even epochs = 0.4% secondary
        k_min = int(math.floor((s0 - t0) / p_half)) - 1
        k_max = int(math.ceil((s1 - t0) / p_half)) + 1
        for k in range(k_min, k_max + 1):
            tc = t0 + k * p_half
            depth = 0.012 if (k % 2 != 0) else 0.004
            m = np.abs(t - tc) <= (0.5 * dur)
            f[m] -= depth
        sector_lcs.append({
            "sector": idx + 1, "author": "SPOC", "flux_origin": "PDCSAP",
            "needs_dilution_corr": False, "crowdsap": 1.0, "cadence_sec": 120.0,
            "time": t, "flux": f, "flux_err": fe,
        })

    cfg = build_config("mdwarf_rocky", {
        "output_dir": str(tmp_path),
        "max_planets_per_star": 1,
        "enable_pixel_vetting": False,
        "enable_single_transit_search": False,
        "period_max": 12.0,
    })
    pre_lc = clean_and_detrend_lightcurves(900002, sector_lcs, cfg)
    rows = analyze_preprocessed_star(900002, pre_lc, star_row, cfg, str(tmp_path), write_reports=False)
    assert len(rows) == 1
    r = rows[0]
    assert r["disposition"] == "LIKELY_ECLIPSING_BINARY"
    assert ("ODD_EVEN_MISMATCH" in r["flags"]) or ("SECONDARY_ECLIPSE" in r["flags"])


def test_tic270415707_scatter_burst_false_alarm_rejection(tmp_path):
    """Test 3: Sparse 1,090-day 4-sector curve with a single orbit-edge scatter burst is rejected."""
    rng = np.random.default_rng(270415)
    star_row = {"ID": 270415707, "Tmag": 10.2, "rad": 0.58, "mass": 0.58, "Teff": 4000.0, "contratio": 0.02}
    # Mimic sectors 4, 31, 42, 43 spanning ~1090 days
    sector_windows = [(1411.0, 1437.0), (2144.0, 2170.0), (2447.0, 2473.0), (2474.0, 2500.0)]
    sector_lcs = []
    for idx, (s0, s1) in enumerate(sector_windows):
        t, f, fe = _make_sector_arrays(s0, s1, noise_ppm=550.0, rot_p=9.5, rot_amp=0.0008, seed=30 + idx)
        if idx == 1:
            # High-jitter scatter burst + 1% dip near BTJD 2156 (orbit gap edge)
            burst = (t >= 2155.8) & (t <= 2156.4)
            f[burst] += rng.normal(-0.005, 0.009, size=int(burst.sum()))
            dip = (t >= 2156.05) & (t <= 2156.10)
            f[dip] -= 0.010
        sector_lcs.append({
            "sector": [4, 31, 42, 43][idx], "author": "SPOC", "flux_origin": "PDCSAP",
            "needs_dilution_corr": False, "crowdsap": 0.98, "cadence_sec": 120.0,
            "time": t, "flux": f, "flux_err": fe,
        })

    cfg = build_config("mdwarf_rocky", {
        "output_dir": str(tmp_path),
        "max_planets_per_star": 1,
        "enable_pixel_vetting": False,
        "enable_single_transit_search": True,
        "period_max": 20.0,
    })
    pre_lc = clean_and_detrend_lightcurves(270415707, sector_lcs, cfg)
    assert pre_lc is not None
    assert pre_lc.exact_one_count <= 2
    assert pre_lc.n_scatter_masked > 0

    rows = analyze_preprocessed_star(270415707, pre_lc, star_row, cfg, str(tmp_path), write_reports=False)
    for r in rows:
        assert not r["disposition"].startswith("TIER_"), f"False alarm promoted: {r}"


def test_single_transit_long_period_recovery():
    """Test 4: Isolated 5.5-hour 0.35% U-shaped transit is recovered by single-transit detector."""
    star_row = {"ID": 900004, "Tmag": 10.6, "rad": 0.55, "mass": 0.55, "Teff": 3950.0, "contratio": 0.0}
    t, f, fe = _make_sector_arrays(1800.0, 1826.0, noise_ppm=400.0, rot_p=12.0, rot_amp=0.0004, seed=40)
    t0_true = 1819.5
    dur_true = 5.5 / 24.0
    _inject_box_transit(t, f, period=100.0, t0=t0_true, duration=dur_true, depth=0.0035)

    cfg = build_config("mdwarf_rocky")
    pre_lc = clean_and_detrend_lightcurves(900004, [{
        "sector": 1, "author": "SPOC", "flux_origin": "PDCSAP",
        "needs_dilution_corr": False, "crowdsap": 1.0, "cadence_sec": 120.0,
        "time": t, "flux": f, "flux_err": fe,
    }], cfg)

    events = search_single_transits(pre_lc.time, pre_lc.flux, pre_lc.flux_err, star_row, pre_lc.segments, min_snr=9.0)
    assert len(events) >= 1
    best = events[0]
    assert abs(best["t0_btjd"] - t0_true) < 0.03
    assert best["implied_period_nom_d"] is not None and best["implied_period_nom_d"] > 10.0


def test_single_sector_tls_boundary_and_dashboard_compat(tmp_path):
    """Test 5: 1-sector 26d curve with 13.8d BLS peak never crashes TLS; dashboard ingests legacy CSV."""
    star_row = {"ID": 900005, "Tmag": 10.8, "rad": 0.50, "mass": 0.50, "Teff": 3800.0, "contratio": 0.0}
    t, f, fe = _make_sector_arrays(1900.0, 1926.0, noise_ppm=500.0, rot_p=13.8, rot_amp=0.001, seed=50)
    cfg = build_config("mdwarf_rocky", {
        "output_dir": str(tmp_path),
        "period_min": 0.5,
        "period_max": 15.0,
        "min_transits_periodic": 2,
    })
    pre_lc = clean_and_detrend_lightcurves(900005, [{
        "sector": 1, "author": "SPOC", "flux_origin": "PDCSAP",
        "needs_dilution_corr": False, "crowdsap": 1.0, "cadence_sec": 120.0,
        "time": t, "flux": f, "flux_err": fe,
    }], cfg)

    # Force a synthetic BLS peak at 13.8d (which exceeds 26d / 2 = 13d) and ensure TLS does NOT crash
    bls_out = run_keplerian_bls(pre_lc.time, pre_lc.flux, pre_lc.flux_err, star_row, cfg)
    bls_out["peaks"] = [{"period": 13.8, "t0": 1901.0, "duration": 0.1, "depth": 0.001, "power": 100.0, "sde": 5.0, "n_transits": 2, "is_spacecraft_alias": True}]
    tls_res = run_tls_candidate_search(pre_lc.time, pre_lc.flux, pre_lc.flux_err, star_row, bls_out, cfg, mode="guided", segments=pre_lc.segments)
    assert tls_res is not None
    assert tls_res.period <= (pre_lc.time.max() - pre_lc.time.min()) / 2.0

    # Verify update_master_summary and dashboard generation on real legacy CSV schema
    legacy_csv = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tess_results", "search_summary_all.csv")
    if os.path.exists(legacy_csv):
        shutil.copyfile(legacy_csv, tmp_path / "search_summary_all.csv")
        new_row = pd.DataFrame([{"TIC": 900005, "candidate_index": 1, "disposition": "SUBTHRESHOLD_NO_SIGNAL", "discovery_score": 20.0, "sde": 4.2, "period_d": 3.1}])
        merged = update_master_summary(str(tmp_path), new_row)
        assert 900005 in set(merged["TIC"].astype(int))
        assert len(merged) >= 20
        dash_path = generate_discovery_dashboard(str(tmp_path), merged)
        assert os.path.exists(dash_path)
        dash_html = open(dash_path, "r", encoding="utf-8").read()
        assert '"TIC": 900005' in dash_html


def test_deterministic_sharding_non_overlapping():
    """Test 6: Shards 0/4..3/4 partition any TIC pool with zero overlap and full coverage."""
    assert _parse_shard_spec("2/4") == (2, 4)
    tic_ids = list(range(100000, 100040))
    df = pd.DataFrame({"ID": tic_ids, "Tmag": [10.5] * len(tic_ids)})

    seen_sets = []
    for idx in range(4):
        part = _apply_shard_filter(df, shard_index=idx, shard_total=4)
        ids = set(part["ID"].astype(int))
        assert len(ids) == 10
        seen_sets.append(ids)

    # Pairwise disjoint and union equals full pool
    for i in range(4):
        for j in range(i + 1, 4):
            assert seen_sets[i].isdisjoint(seen_sets[j])
    assert set().union(*seen_sets) == set(tic_ids)


def test_kaggle_merge_state_preserves_seed_and_deduplicates(tmp_path):
    """Test 7: merge_directories unions analyzed TICs and deduplicates worker summaries."""
    import json

    seed_dir = tmp_path / "seed"
    w0_dir = tmp_path / "worker_0" / "tess_results"
    w1_dir = tmp_path / "worker_1" / "tess_results"
    out_dir = tmp_path / "merged"
    for d in (seed_dir, w0_dir, w1_dir):
        d.mkdir(parents=True)

    (seed_dir / "analyzed_tics.json").write_text(json.dumps([1001, 1002]), encoding="utf-8")
    pd.DataFrame([
        {"TIC": 1001, "candidate_index": 1, "disposition": "SUBTHRESHOLD_NO_SIGNAL", "discovery_score": 15.0},
    ]).to_csv(seed_dir / "search_summary_all.csv", index=False)

    (w0_dir / "analyzed_tics.json").write_text(json.dumps([1001, 1004]), encoding="utf-8")
    pd.DataFrame([
        {"TIC": 1004, "candidate_index": 1, "disposition": "TIER_1_STRONG_CANDIDATE", "discovery_score": 88.0, "sde": 11.2, "period_d": 4.5},
    ]).to_csv(w0_dir / "search_summary_all.csv", index=False)

    (w1_dir / "analyzed_tics.json").write_text(json.dumps([1002, 1005]), encoding="utf-8")
    pd.DataFrame([
        {"TIC": 1005, "candidate_index": 1, "disposition": "TIER_2_PROMISING_CANDIDATE", "discovery_score": 65.0, "sde": 8.1, "period_d": 9.2},
    ]).to_csv(w1_dir / "search_summary_all.csv", index=False)

    tics, merged_df = merge_directories(
        [seed_dir, tmp_path / "worker_0", tmp_path / "worker_1"],
        out_dir,
        rebuild_dashboard=True,
        summary_md=True,
    )
    assert tics == [1001, 1002, 1004, 1005]
    assert set(merged_df["TIC"].astype(int)) == {1001, 1004, 1005}
    assert (out_dir / "analyzed_tics.json").exists()
    assert (out_dir / "search_summary_all.csv").exists()
    assert (out_dir / "discovery_dashboard.html").exists()
    md_text = (out_dir / "TOP_CANDIDATES.md").read_text(encoding="utf-8")
    assert "1004" in md_text and "TIER_1_STRONG_CANDIDATE" in md_text

# TESS Exoplanet Hunter v2.0

A research-grade, end-to-end TESS exoplanet discovery and vetting suite designed to uncover genuine uncatalogued transiting exoplanets (including multi-planet systems and long-period single transits) while automatically rejecting eclipsing binaries, background blends, stellar rotation aliases, and spacecraft systematics.

---

## 1. Environment Setup

Create/activate the Python 3.11 virtual environment (`.venv`):

```powershell
# Using the pre-configured .venv in this project:
& ".\.venv\Scripts\python.exe" -m pytest tests/test_pipeline.py -v
```

If setting up from scratch on another machine:

```powershell
python -m venv .venv
& ".\.venv\Scripts\pip.exe" install -r requirements.txt
```

---

## 2. Quick Start Commands

### Batch Discovery Survey (with Survey Presets)
```powershell
# Default prime discovery niche: cool K/M dwarfs (Tmag 9.5-13.5)
& ".\.venv\Scripts\python.exe" tess_exoplanet_hunter.py --preset mdwarf_rocky --max-stars 30

# Multi-year Continuous Viewing Zone survey (12-40+ sectors, periods up to 60 days)
& ".\.venv\Scripts\python.exe" tess_exoplanet_hunter.py --preset cvz_multi_sector --max-stars 25

# FFI-only unexplored dwarfs (TESS-SPOC / QLP light curves)
& ".\.venv\Scripts\python.exe" tess_exoplanet_hunter.py --preset ffi_unexplored --max-stars 25
```

### Targeted Star Analysis & Validation
```powershell
# Analyze specific TIC IDs (use --allow-known to benchmark on known TOIs/planets)
& ".\.venv\Scripts\python.exe" tess_exoplanet_hunter.py --tics 307210830 --allow-known --out-dir tess_results/validation_runs

# Full-resolution single-star deep dive (all sectors, full-range TLS, up to 3 planets + pixel vetting)
& ".\.venv\Scripts\python.exe" tess_deep_dive.py 270415707 --max-planets 3
```

### Sky-Region Cone Search
```powershell
# Defaults to TESS Southern Continuous Viewing Zone (RA 90.0, Dec -66.56)
& ".\.venv\Scripts\python.exe" exoplanet_search.py --ra 90.0 --dec -66.56 --radius-deg 3.0 --max-stars 10
```

### Rebuild Interactive Discovery Dashboard & Self-Test
```powershell
& ".\.venv\Scripts\python.exe" tess_exoplanet_hunter.py --rebuild-dashboard
& ".\.venv\Scripts\python.exe" tess_exoplanet_hunter.py --test-injection
```

---

## 3. Survey Presets

| Preset | Target Focus | Key Criteria |
|---|---|---|
| `mdwarf_rocky` | Rocky & habitable-zone planets around cool dwarfs | `Tmag 9.5-13.5`, `rad 0.12-0.55`, `Teff 2700-3950`, `LUMCLASS=DWARF` |
| `cvz_multi_sector` | Long-period & small planets in TESS CVZs | `|eclat| >= 52 deg`, `P up to 60 d` |
| `ffi_unexplored` | Fainter stars lacking 2-min SPOC targets | `Tmag 11-14`, prefers `TESS-SPOC` & `QLP` |
| `bright_warm` | Warm Neptunes & single transits around bright stars | `Tmag 8-11.5`, `P 8-60 d` |
| `legacy_bright` | Original v1 criteria for continuity | `Tmag 8-11`, `rad 0.1-0.8`, `Teff 3000-5200` |

---

## 4. Understanding the Output & Vetting Dispositions

Results are saved incrementally to `tess_results/`:
- `discovery_dashboard.html` — Open in any browser to sort, filter, and preview 9-panel vetting sheets.
- `search_summary_all.csv` / `search_summary.csv` — Master & per-run tables with physical parameters (`rp_rearth`, `teq_k`, `insolation_searth`, `in_hz_optimistic`, `tsm_jwst`) and vetting scores.
- `TIC_<id>/candidate_<k>/vetting_sheet.png` — 9-panel diagnostic sheet (raw vs. detrended flux, BLS/TLS SDE periodograms with 13.7d alias band, full fold, transit zoom + model, odd/even fold, secondary eclipse zoom, individual transit gallery, per-sector depth consistency, and TPF difference image + centroid + neighbor stars).
- `TIC_<id>/candidate_<k>/vetting_report.md` — Detailed Markdown vetting summary + upcoming UTC transit windows.

### Dispositions
- `TIER_1_STRONG_CANDIDATE` — Score >= 75, SDE >= 8.5, >= 3 transits, $R_p < 15\,R_\oplus$, zero hard FP flags. **Highest discovery priority.**
- `TIER_2_PROMISING_CANDIDATE` — Score 55–74, SDE >= 7.0, >= 2 transits, at most minor warnings.
- `SINGLE_TRANSIT_CANDIDATE` — Isolated high-SNR (>= 9.0) long-period transit event.
- `LIKELY_ECLIPSING_BINARY` — Fails odd/even (> 3 sigma), shows a secondary eclipse, or implies $R_p > 22\,R_\oplus$.
- `LIKELY_BACKGROUND_EB` — Fails TPF centroid shift (> 7" at > 3 sigma), halo/core aperture ratio, or sector depth consistency.
- `STELLAR_ROTATION_FP` / `SYSTEMATIC_OR_ALIAS` / `SUBTHRESHOLD_NO_SIGNAL` — Rejected noise, flares, orbit-edge bursts, or 13.7d spacecraft aliases.

---

## 5. Playbook: Turning a Tier 1 Candidate into a Real Exoplanet Discovery

1. **Confirm Novelty on ExoFOP-TESS**: Click the `ExoFOP` link in `discovery_dashboard.html` (`https://exofop.ipac.caltech.edu/tess/target.php?id=<TIC>`). Check **TOIs**, **CTOIs**, **Notes**, **Imaging**, and **Spectroscopy** to ensure it hasn't already been submitted as a Community TOI.
2. **Inspect the 9-Panel `vetting_sheet.png`**: Verify that all transits in the **Individual Transit Gallery** look consistent, the **TPF Difference Image** centroid sits directly on the target star (not on a yellow neighbor circle), and the **Per-Sector Depth** stays flat across sectors.
3. **Run Statistical Validation (`TRICERATOPS`)**: Use the `triceratops` package on the candidate's phase-folded curve, TPF aperture, and stellar parameters to compute the False Positive Probability (FPP). Candidates with `FPP < 0.015` are strong planetary validation targets.
4. **Submit or Collaborate**:
   - Post/check the target on **Planet Hunters TESS** (Zooniverse) or submit a **CTOI** on **ExoFOP-TESS** (free account) with your ephemeris (`P`, `T0`, `duration`, `depth`) and `vetting_report.md`.
   - Use the **Upcoming Predicted Transit Windows (UTC)** table in `vetting_report.md` to coordinate ground-based follow-up photometry (e.g., LCOGT / amateur 14"+ telescopes) or archival RV checks.

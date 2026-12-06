# Vetting Report: TIC 270415707

**Author:** Muhammad Hashir Hussain
**Data:** NASA TESS SPOC 2-minute cadence, sectors 4, 31, 42, 43
**Date:** October 2026
**Status:** Flagged by batch BLS search, not confirmed by deep-dive analysis. Treated as a probable false positive pending the checks in Section 7.

---

## 1. Summary

My batch pipeline flagged TIC 270415707 with a strong Box Least Squares (BLS) peak near 13.8 days. I then ran my single-star deep-dive tool on all four available sectors. The deep dive produced no candidates, and several features of the batch result suggest the signal comes from instrumental systematics and sparse sampling rather than repeated transits. This report documents that reasoning, including what I have not yet verified.

## 2. Data

- Four TESS sectors (4, 31, 42, 43) at 2-minute cadence, about 15,700 to 16,900 points per sector.
- The sectors form three separate observing windows (42 and 43 are back-to-back) spread over about 1,090 days. Total coverage is roughly 100 days, a duty cycle of about 9%.

![Deep-dive full light curve](figures/deep_dive_full_light_curve.png)

![Deep-dive per-sector light curves](figures/deep_dive_per_sector.png)

The per-sector curves show slow trends, flux offsets, and bursts of scatter near the orbit gaps (around BTJD 2156 in S31, 2457 in S42, 2484 in S43). These are consistent with instrumental effects such as scattered light or pointing jitter.

## 3. Methods

- Light curves retrieved from MAST with `lightkurve`, flattened to remove slow trends.
- Batch search: BLS over a 0.5 to 15 day period range.
- Deep dive: `astropy.timeseries.BoxLeastSquares` on a wide period grid (up to 100 days), per-sector inspection, and cross-sector comparison.

## 4. Batch result

![Batch BLS periodogram](figures/batch_bls_periodogram.png)

- Highest peak at about 13.8 days (power about 630), with a nearest competing peak near 14.3 days (power about 430). Periods and powers here are read from the plot.
- The periodogram shows a dense comb of peaks on a rising baseline, which is typical of aliasing from gappy data.

![Batch phase fold](figures/batch_phase_folded.png)

- Folding at the peak period shows a dip about 0.5 to 1% deep and roughly 0.02 to 0.03 days (30 to 45 minutes) wide.

## 5. Deep-dive result

![Deep-dive BLS periodogram](figures/deep_dive_bls_periodogram.png)

- The deep-dive summary lists no candidates.
- The best period in the wide search (68.95 days) is marked informational. The periodogram shows many near-equal-height peaks (about 30, 38, 50.5, 69, 76, 84 days), the expected pattern for sparse sampling rather than a real signal.
- BLS power plateaus at an identical value across many periods above about 55 days, which is the power-ceiling issue I am investigating.

## 6. Assessment

| Observation | Interpretation |
|---|---|
| Batch peak sits among a comb of aliases on a rising baseline | Peak is not clearly separated from alias structure |
| Dip in the phase fold contains only about 30 to 40 points; a 30 to 45 minute event at 2-minute cadence is about 15 to 22 points | Roughly 1 to 2 events contribute, though up to about 7 transits could fall in the data at 13.8 days |
| Deepest folded points (about 0.9895) match the deepest point in the flattened curve near BTJD 2156, inside the S31 scatter burst | Suggests the dip may come from a systematic (to be verified) |
| Flattened light curve shows almost no data in the S42/S43 window apart from one streak near 2457 | The batch run may have used only part of the data |
| Dense horizontal line at exactly 1.0000 across the whole fold | Many points may have been set to 1.0 (for example NaN fill or a failed flatten) |
| Deep dive finds no candidates | Signal not reproduced under a more careful analysis |

## 7. Next checks

- List every transit time (t0 + n × P) and plot each event's data separately, noting which sector and quality flags each belongs to.
- Check whether in-transit points fall inside the scatter-burst regions.
- Count how many points equal exactly 1.0 after flattening.
- Confirm which sectors and time ranges the batch run actually used.
- Compare odd and even transit depths and run TLS on the narrowed period range.
- Mask the scatter bursts and the S4 anomaly interval, flatten each sector separately, and repeat the search.

## 8. Limitations

- Photometry only. No centroid analysis, contamination check, or follow-up spectroscopy.
- Values quoted from plots are approximate.
- Sparse coverage limits what any period search can confirm for this star.

## 9. Acknowledgments

Code developed with AI assistance (Claude) for implementation and debugging. Target selection, vetting, and all conclusions are my own.

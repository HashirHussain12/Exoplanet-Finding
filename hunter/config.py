"""Configuration, survey presets, and bounded catalog-widening rules."""

import copy
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "tess_results")

WIDEN_BOUNDS = {
    "Tmag": (6.0, 15.0),
    "rad": (0.08, 1.5),
    "Teff": (2400.0, 6500.0),
    "mass": (0.08, 1.5),
}

SURVEY_PRESETS = {
    "mdwarf_rocky": {
        "description": "Cool K/M dwarfs (Tmag 9.5-13.5) optimal for rocky & habitable-zone transits.",
        "star_criteria": {
            "objType": "STAR",
            "Tmag": [9.5, 13.5],
            "rad": [0.12, 0.55],
            "Teff": [2700, 3950],
            "LUMCLASS": "DWARF",
        },
        "authors_priority": ["SPOC", "TESS-SPOC", "QLP"],
        "period_min": 0.5,
        "period_max": 30.0,
    },
    "cvz_multi_sector": {
        "description": "High ecliptic latitude (|eclat| >= 52 deg) multi-year Continuous Viewing Zone stars.",
        "star_criteria": {
            "objType": "STAR",
            "Tmag": [9.0, 12.8],
            "rad": [0.15, 0.85],
            "Teff": [2800, 5600],
            "LUMCLASS": "DWARF",
        },
        "min_abs_eclat": 52.0,
        "authors_priority": ["SPOC", "TESS-SPOC", "QLP"],
        "period_min": 0.5,
        "period_max": 60.0,
    },
    "ffi_unexplored": {
        "description": "Fainter dwarfs (Tmag 11-14) targeting TESS-SPOC/QLP FFI light curves without 2-min SPOC.",
        "star_criteria": {
            "objType": "STAR",
            "Tmag": [11.0, 14.0],
            "rad": [0.12, 0.60],
            "Teff": [2800, 4200],
            "LUMCLASS": "DWARF",
        },
        "authors_priority": ["TESS-SPOC", "QLP", "SPOC"],
        "period_min": 0.5,
        "period_max": 25.0,
    },
    "bright_warm": {
        "description": "Bright solar/K stars (Tmag 8-11.5) hunting warm Neptunes and long-period single transits.",
        "star_criteria": {
            "objType": "STAR",
            "Tmag": [8.0, 11.5],
            "rad": [0.4, 1.1],
            "Teff": [3800, 6000],
            "LUMCLASS": "DWARF",
        },
        "authors_priority": ["SPOC", "TESS-SPOC", "QLP"],
        "period_min": 8.0,
        "period_max": 60.0,
    },
    "legacy_bright": {
        "description": "Original bright K/M dwarf criteria (Tmag 8-11, rad 0.1-0.8, Teff 3000-5200).",
        "star_criteria": {
            "objType": "STAR",
            "Tmag": [8, 11],
            "rad": [0.1, 0.8],
            "Teff": [3000, 5200],
        },
        "authors_priority": ["SPOC", "TESS-SPOC", "QLP"],
        "period_min": 0.5,
        "period_max": 25.0,
    },
}

DEFAULT_CONFIG = {
    "preset": "mdwarf_rocky",
    "star_criteria": copy.deepcopy(SURVEY_PRESETS["mdwarf_rocky"]["star_criteria"]),
    "min_abs_eclat": None,
    "max_candidate_stars": 40,
    "catalog_pool_size": 500,
    "sort_catalog_by": "Tmag",
    "skip_previously_analyzed": True,
    "shard_index": 0,
    "shard_total": 1,
    "max_widen_attempts": 4,
    "widen_step_fraction": 0.25,
    "use_priority_ranking": True,
    "max_contratio": 0.25,
    "catalog_cache_ttl_hours": 24.0,

    # Download / preprocessing settings
    "author": "SPOC",
    "authors_priority": ["SPOC", "TESS-SPOC", "QLP"],
    "quality_bitmask": "hard",
    "max_sectors_per_star": 18,
    "search_timeout_sec": 180,
    "download_timeout_sec": 300,
    "flare_clip_sigma": 4.0,
    "detrend_window_days": 1.5,

    # Transit search settings
    "period_min": 0.5,
    "period_max": 30.0,
    "period_samples": 10000,
    "bls_max_grid_points": 65_000,
    "max_points_for_bls": 25_000,
    "min_transits_periodic": 2,
    "run_tls": True,
    "tls_mode": "guided",         # "guided" (multi-peak brackets) or "full"
    "tls_guided_peaks": 3,
    "tls_narrow_around_bls": True,
    "tls_narrow_fraction": 0.03,
    "max_points_for_tls": 35_000,
    "tls_timeout_sec": 900,
    "tls_oversampling_factor": 3,
    "tls_duration_grid_step": 1.08,
    "tls_use_threads": min(os.cpu_count() or 4, 8),
    "max_planets_per_star": 2,
    "multiplanet_min_sde": 7.2,
    "enable_single_transit_search": True,

    # Vetting settings
    "enable_pixel_vetting": True,
    "pixel_vet_min_sde": 6.8,
    "pixel_vet_max_sectors": 2,

    # Storage paths
    "output_dir": _DEFAULT_OUTPUT_DIR,
    "mast_cache_dir": os.path.join(_DEFAULT_OUTPUT_DIR, "mast_cache"),
}


def build_config(preset=None, overrides=None):
    """Build a complete configuration dictionary from DEFAULT_CONFIG, an optional preset, and overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    chosen_preset = preset or cfg.get("preset")
    if chosen_preset:
        if chosen_preset not in SURVEY_PRESETS:
            valid = ", ".join(sorted(SURVEY_PRESETS))
            raise ValueError(f"Unknown preset '{chosen_preset}'. Valid presets: {valid}")
        preset_data = copy.deepcopy(SURVEY_PRESETS[chosen_preset])
        preset_data.pop("description", None)
        cfg.update(preset_data)
        cfg["preset"] = chosen_preset

    if overrides:
        for k, v in overrides.items():
            if k == "star_criteria" and isinstance(v, dict):
                cfg["star_criteria"] = copy.deepcopy(v)
            elif v is not None:
                cfg[k] = copy.deepcopy(v)

    # Keep mast_cache_dir synchronized with output_dir unless explicitly overridden
    if not (overrides and overrides.get("mast_cache_dir")):
        cfg["mast_cache_dir"] = os.path.join(cfg["output_dir"], "mast_cache")

    return cfg

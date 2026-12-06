"""Generate parallel, non-overlapping Kaggle worker notebooks and metadata files."""

import json
from pathlib import Path

REPO_URL = "https://github.com/HashirHussain12/Exoplanet-Finding.git"

WORKERS = [
    {"index": 0, "preset": "mdwarf_rocky", "max_stars": 100},
    {"index": 1, "preset": "cvz_multi_sector", "max_stars": 80},
    {"index": 2, "preset": "ffi_unexplored", "max_stars": 100},
    {"index": 3, "preset": "bright_warm", "max_stars": 100},
]


def _make_notebook(index, total, preset, max_stars):
    setup_code = [
        "import os, shutil, subprocess, sys\n",
        "\n",
        "REPO_DIR = '/tmp/exoplanet_repo'\n",
        "if os.path.exists(REPO_DIR):\n",
        "    shutil.rmtree(REPO_DIR)\n",
        f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', REPO_DIR], check=True)\n",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'astroquery', 'lightkurve', 'transitleastsquares', 'tqdm'], check=True)\n",
    ]

    seed_code = [
        "import glob, os, shutil\n",
        "\n",
        "OUT_DIR = '/kaggle/working/tess_results'\n",
        "os.makedirs(OUT_DIR, exist_ok=True)\n",
        "\n",
        "for fname in ['analyzed_tics.json', 'search_summary_all.csv']:\n",
        "    matches = sorted(glob.glob(f'/kaggle/input/**/{fname}', recursive=True))\n",
        "    if matches:\n",
        "        shutil.copy2(matches[0], os.path.join(OUT_DIR, fname))\n",
        "        print(f'Restored {fname} from {matches[0]}')\n",
        "    else:\n",
        "        seed_fallback = os.path.join('/tmp/exoplanet_repo/kaggle/seed_state', fname)\n",
        "        if os.path.exists(seed_fallback):\n",
        "            shutil.copy2(seed_fallback, os.path.join(OUT_DIR, fname))\n",
        "            print(f'Restored {fname} from repo seed_state')\n",
    ]

    run_code = [
        "import subprocess, sys\n",
        "\n",
        "cmd = [\n",
        "    sys.executable,\n",
        "    '/tmp/exoplanet_repo/tess_exoplanet_hunter.py',\n",
        f"    '--preset', '{preset}',\n",
        f"    '--shard', '{index}/{total}',\n",
        f"    '--max-stars', '{max_stars}',\n",
        "    '--out-dir', '/kaggle/working/tess_results',\n",
        "]\n",
        "print('Running:', ' '.join(cmd))\n",
        "subprocess.run(cmd, cwd='/tmp/exoplanet_repo', check=True)\n",
    ]

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# TESS Hunter Worker {index}/{total} (`{preset}`)\n",
                    "Automated cloud worker scanning a deterministic TIC shard with zero overlap.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": setup_code,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": seed_code,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": run_code,
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def generate_all(out_root=None):
    base = Path(out_root) if out_root else Path(__file__).resolve().parent / "workers"
    total = len(WORKERS)
    for w in WORKERS:
        idx = w["index"]
        wdir = base / f"worker_{idx}"
        wdir.mkdir(parents=True, exist_ok=True)

        nb_name = f"worker_{idx}.ipynb"
        nb_data = _make_notebook(idx, total, w["preset"], w["max_stars"])
        (wdir / nb_name).write_text(json.dumps(nb_data, indent=2), encoding="utf-8")

        meta = {
            "id": f"__KAGGLE_USERNAME__/tess-hunter-worker-{idx}",
            "title": f"TESS Hunter Worker {idx}",
            "code_file": nb_name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": ["__KAGGLE_USERNAME__/tess-master-state"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (wdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated {total} Kaggle worker notebook(s) in {base}")


if __name__ == "__main__":
    generate_all()

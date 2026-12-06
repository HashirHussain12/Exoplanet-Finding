"""
Merge analyzed_tics.json and search_summary_all.csv across a master state directory
and one or more Kaggle worker output directories, deduplicating by (TIC, candidate_index).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _collect_analyzed_tics(dirs):
    """Union all TIC IDs from analyzed_tics.json files and TIC_<id> subdirectories."""
    tics = set()
    for d in dirs:
        root = Path(d)
        if not root.exists():
            continue
        for json_path in root.rglob("analyzed_tics.json"):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                for item in data:
                    tics.add(int(item))
            except Exception as e:
                print(f"Warning: could not read {json_path}: {e}")
        for sub in root.rglob("TIC_*"):
            if sub.is_dir():
                try:
                    tics.add(int(sub.name[len("TIC_"):]))
                except ValueError:
                    continue
    return sorted(tics)


def _collect_summary_rows(dirs):
    """Concatenate and deduplicate search_summary_all.csv / search_summary.csv files."""
    frames = []
    for d in dirs:
        root = Path(d)
        if not root.exists():
            continue
        # Prefer search_summary_all.csv if both exist in the same folder
        seen_parents = set()
        for csv_name in ("search_summary_all.csv", "search_summary.csv"):
            for csv_path in sorted(root.rglob(csv_name)):
                if csv_path.parent in seen_parents and csv_name == "search_summary.csv":
                    continue
                seen_parents.add(csv_path.parent)
                try:
                    df = pd.read_csv(csv_path)
                    if not df.empty and "TIC" in df.columns:
                        frames.append(df)
                except Exception as e:
                    print(f"Warning: could not read {csv_path}: {e}")

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["TIC"]).copy()
    combined["TIC"] = combined["TIC"].astype(int)
    if "candidate_index" not in combined.columns:
        combined["candidate_index"] = 1
    combined["candidate_index"] = combined["candidate_index"].fillna(1).astype(int)

    # Keep the row with the most non-null fields (and latest if tied)
    combined["_nnz"] = combined.notna().sum(axis=1)
    combined = combined.sort_values(["TIC", "candidate_index", "_nnz"], kind="mergesort")
    combined = combined.drop_duplicates(subset=["TIC", "candidate_index"], keep="last")
    combined = combined.drop(columns=["_nnz"]).sort_values(["TIC", "candidate_index"]).reset_index(drop=True)
    return combined


def merge_directories(input_dirs, out_dir, rebuild_dashboard=False):
    """Merge TIC tracking and summary CSVs from input_dirs into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tics = _collect_analyzed_tics(input_dirs)
    merged_df = _collect_summary_rows(input_dirs)
    if not merged_df.empty:
        tics = sorted(set(tics) | set(merged_df["TIC"].astype(int)))

    tics_path = out_path / "analyzed_tics.json"
    tics_path.write_text(json.dumps(tics), encoding="utf-8")

    csv_path = out_path / "search_summary_all.csv"
    if not merged_df.empty:
        merged_df.to_csv(csv_path, index=False)

    if rebuild_dashboard and not merged_df.empty:
        from hunter.reporting import generate_discovery_dashboard
        generate_discovery_dashboard(str(out_path), merged_df)

    print(f"Merged {len(tics)} analyzed TIC(s) and {len(merged_df)} candidate row(s) -> {out_path}")
    return tics, merged_df


def main():
    parser = argparse.ArgumentParser(description="Merge parallel Kaggle TESS Hunter outputs")
    parser.add_argument("--inputs", nargs="+", required=True, help="Directories to merge")
    parser.add_argument("--out-dir", required=True, help="Output directory for merged master files")
    parser.add_argument("--rebuild-dashboard", action="store_true", help="Also build discovery_dashboard.html")
    args = parser.parse_args()
    merge_directories(args.inputs, args.out_dir, rebuild_dashboard=args.rebuild_dashboard)


if __name__ == "__main__":
    main()

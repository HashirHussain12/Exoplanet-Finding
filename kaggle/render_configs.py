"""Render Kaggle username placeholder across dataset and worker metadata files."""

import argparse
from pathlib import Path


def render_username(kaggle_root, username):
    """Replace __KAGGLE_USERNAME__ in all *-metadata.json files under kaggle_root."""
    root = Path(kaggle_root)
    clean_user = username.strip()
    if not clean_user:
        raise ValueError("Kaggle username cannot be empty.")

    updated = []
    for meta_path in sorted(root.rglob("*-metadata.json")):
        text = meta_path.read_text(encoding="utf-8")
        if "__KAGGLE_USERNAME__" in text:
            meta_path.write_text(text.replace("__KAGGLE_USERNAME__", clean_user), encoding="utf-8")
            updated.append(meta_path)
    return updated


def main():
    parser = argparse.ArgumentParser(description="Render Kaggle metadata files with your Kaggle username")
    parser.add_argument("--username", required=True, help="Your Kaggle username")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent), help="Kaggle folder path")
    args = parser.parse_args()
    paths = render_username(args.root, args.username)
    print(f"Updated {len(paths)} metadata file(s) for user '{args.username}'.")


if __name__ == "__main__":
    main()

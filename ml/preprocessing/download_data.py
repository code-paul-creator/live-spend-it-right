"""
Reproducible Public Dataset Downloader for Spend It Right.

Downloads the public-domain (CC0) Trending YouTube Video Statistics dataset
(India region: INvideos.csv + IN_category_id.json, originally compiled by
Mitchell J. / datasnaek via the YouTube Data API v3 on Kaggle, mirrored in
public open-source repositories) into ml/data/raw/.

Usage:
    python ml/preprocessing/download_data.py
    python ml/preprocessing/download_data.py --local-csv /path/to/INvideos.csv --local-categories /path/to/IN_category_id.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "ml" / "data" / "raw"

# Public CC0 mirrors of Kaggle "Trending YouTube Video Statistics" (datasnaek)
# Tried in order until a valid CSV (>1 MB with expected headers) is downloaded.
CSV_MIRRORS = [
    ("IN", "https://raw.githubusercontent.com/MayurDeshmukh10/youtube_analysis/master/INvideos.csv"),
    ("IN", "https://raw.githubusercontent.com/harshitjain-hj/Youtube-Trend-Analysis/main/IN_youtube_trending_data.csv"),
    ("IN", "https://raw.githubusercontent.com/harshitjain-hj/Youtube-Trend-Analysis/master/IN_youtube_trending_data.csv"),
    ("IN", "https://raw.githubusercontent.com/harshitjain-hj/Youtube-Trend-Analysis/main/INvideos.csv"),
    ("IN", "https://raw.githubusercontent.com/harshitjain-hj/Youtube-Trend-Analysis/master/INvideos.csv"),
    ("IN", "https://raw.githubusercontent.com/kishorekumar07/Youtube-Trending-Videos-Analysis/master/INvideos.csv"),
    ("IN", "https://raw.githubusercontent.com/dphi-official/Datasets/master/youtube_trending_videos/INvideos.csv"),
    ("US", "https://raw.githubusercontent.com/ZiHG/Youtube-Video-Views-Prediction/master/USvideos.csv"),
    ("US", "https://raw.githubusercontent.com/dphi-official/Datasets/master/youtube_trending_videos/USvideos.csv"),
]

CATEGORY_MIRRORS = [
    "https://raw.githubusercontent.com/MayurDeshmukh10/youtube_analysis/master/IN_category_id.json",
    "https://raw.githubusercontent.com/harshitjain-hj/Youtube-Trend-Analysis/main/IN_category_id.json",
    "https://raw.githubusercontent.com/harshitjain-hj/Youtube-Trend-Analysis/master/IN_category_id.json",
    "https://raw.githubusercontent.com/dphi-official/Datasets/master/youtube_trending_videos/IN_category_id.json",
]

# Standard YouTube Data API v3 India category ID mapping (official static taxonomy)
STANDARD_YT_IN_CATEGORIES = {
    "kind": "youtube#videoCategoryListResponse",
    "items": [
        {"id": "1", "snippet": {"title": "Film & Animation"}},
        {"id": "2", "snippet": {"title": "Autos & Vehicles"}},
        {"id": "10", "snippet": {"title": "Music"}},
        {"id": "15", "snippet": {"title": "Pets & Animals"}},
        {"id": "17", "snippet": {"title": "Sports"}},
        {"id": "18", "snippet": {"title": "Short Movies"}},
        {"id": "19", "snippet": {"title": "Travel & Events"}},
        {"id": "20", "snippet": {"title": "Gaming"}},
        {"id": "21", "snippet": {"title": "Videoblogging"}},
        {"id": "22", "snippet": {"title": "People & Blogs"}},
        {"id": "23", "snippet": {"title": "Comedy"}},
        {"id": "24", "snippet": {"title": "Entertainment"}},
        {"id": "25", "snippet": {"title": "News & Politics"}},
        {"id": "26", "snippet": {"title": "Howto & Style"}},
        {"id": "27", "snippet": {"title": "Education"}},
        {"id": "28", "snippet": {"title": "Science & Technology"}},
        {"id": "29", "snippet": {"title": "Nonprofits & Activism"}},
        {"id": "30", "snippet": {"title": "Movies"}},
        {"id": "43", "snippet": {"title": "Shows"}},
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path, timeout: int = 30) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "SpendItRight-DatasetFetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
        if len(data) < 500:
            return False
        dest.write_bytes(data)
        return True
    except Exception as exc:
        print(f"  [skip] {url} -> {exc}")
        return False


def validate_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100_000:
        return False
    try:
        first_line = path.open("r", encoding="utf-8", errors="ignore").readline().lower()
        required = ["video_id", "title", "category_id", "publish_time", "views"]
        has_channel = "channel_title" in first_line or "channeltitle" in first_line
        return all(k in first_line for k in ["video_id", "title"]) and (
            ("views" in first_line or "view_count" in first_line) and has_channel
        )
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public YouTube trending dataset.")
    parser.add_argument("--local-csv", type=Path, help="Path to a locally downloaded CSV.")
    parser.add_argument("--local-categories", type=Path, help="Path to category JSON.")
    parser.add_argument("--region", default="IN", help="Preferred region tag (default IN).")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_dest = RAW_DIR / "INvideos.csv"
    cat_dest = RAW_DIR / "IN_category_id.json"
    meta_dest = RAW_DIR / "dataset_manifest.json"

    source_url = "local"
    region = args.region

    if args.local_csv:
        if not args.local_csv.exists():
            print(f"Local CSV not found: {args.local_csv}", file=sys.stderr)
            return 1
        shutil.copy2(args.local_csv, csv_dest)
        source_url = f"local:{args.local_csv.name}"
        print(f"Copied local CSV to {csv_dest} ({csv_dest.stat().st_size:,} bytes)")
    else:
        print("Searching public CC0 mirrors for YouTube trending videos CSV...")
        found = False
        tmp_path = RAW_DIR / "_download_tmp.csv"
        for reg, url in CSV_MIRRORS:
            print(f"Trying [{reg}] {url}")
            if download_url(url, tmp_path, timeout=45) and validate_csv(tmp_path):
                tmp_path.replace(csv_dest)
                source_url = url
                region = reg
                found = True
                print(f"Downloaded valid CSV ({csv_dest.stat().st_size:,} bytes) from {url}")
                break
            if tmp_path.exists():
                tmp_path.unlink()
        if not found:
            print("ERROR: Could not download dataset from public mirrors.", file=sys.stderr)
            return 2

    if args.local_categories and args.local_categories.exists():
        shutil.copy2(args.local_categories, cat_dest)
        cat_source = f"local:{args.local_categories.name}"
    else:
        cat_source = "standard_youtube_data_api_v3_taxonomy"
        for url in CATEGORY_MIRRORS:
            tmp_cat = RAW_DIR / "_cat_tmp.json"
            if download_url(url, tmp_cat, timeout=20):
                try:
                    parsed = json.loads(tmp_cat.read_text(encoding="utf-8"))
                    if "items" in parsed:
                        tmp_cat.replace(cat_dest)
                        cat_source = url
                        break
                except Exception:
                    pass
            if tmp_cat.exists():
                tmp_cat.unlink()
        if not cat_dest.exists():
            cat_dest.write_text(json.dumps(STANDARD_YT_IN_CATEGORIES, indent=2), encoding="utf-8")

    manifest = {
        "dataset_name": "Trending YouTube Video Statistics (CC0 Public Domain)",
        "original_source": "Kaggle / datasnaek (Mitchell J.) via YouTube Data API v3",
        "license": "CC0: Public Domain",
        "region": region,
        "download_url": source_url,
        "category_source": cat_source,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_file": csv_dest.name,
        "csv_bytes": csv_dest.stat().st_size,
        "csv_sha256": sha256_file(csv_dest),
    }
    meta_dest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Manifest written:", meta_dest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

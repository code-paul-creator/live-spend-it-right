# Data Sources & Provenance

## Primary Dataset

| Field | Value |
|---|---|
| **Dataset Name** | Trending YouTube Video Statistics (India Region) |
| **Original Source** | Kaggle (`datasnaek/youtube-new`, compiled by Mitchell J. via YouTube Data API v3) |
| **Download Mirror Used** | `https://raw.githubusercontent.com/MayurDeshmukh10/youtube_analysis/master/INvideos.csv` |
| **License** | CC0: Public Domain |
| **Downloaded At** | `2026-12-27T18:17:30Z` |
| **Raw File Size** | 59,600,439 bytes (`INvideos.csv`) |
| **SHA-256 Checksum** | `008313f3feb80dc94cbd3112437dfc9b4ab6a5c7bd5c892ab3c85e6582137b29` |
| **Date Range Observed** | `2017-05-28` to `2018-06-13` |

## Preprocessing Summary

- **Raw rows:** 37,352 daily trending snapshots
- **Duplicate video snapshots removed:** 20,519 (retained latest cumulative snapshot per unique `video_id` as realized outcome; `snapshot_age_hours` and `trending_snapshot_count` strictly excluded from ML features)
- **Final unique posts:** 16,304
- **Unique anonymized creators:** 1,421 (`CR-0001` through `CR-1421`, deterministic salted SHA-256 ordering; no raw channel names or `video_id` retained in processed files or app)
- **Creators with ≥3 / ≥5 / ≥10 posts:** 914 / 690 / 427
- **Missing values before cleaning:** `description`: 561 rows (filled with empty string)

## Available vs. Missing Fields

- **Available (observed):** `publish_time`, `trending_date`, `category_id` (mapped to official YouTube Data API v3 taxonomy), `title`, `tags`, `description` (converted to safe pre-pub metadata & topic tags), `comments_disabled`, `ratings_disabled`, `views`, `likes`, `dislikes`, `comment_count`.
- **Missing (disclosed explicitly):**
  - Subscriber / follower counts (not present in CSV; no post-publication leakage possible)
  - Share counts & video duration
  - Actual commercial creator rate cards (simulated INR pricing bands are explicitly labeled `is_simulated_price: true`)
  - Live post-2018 data (Reels/Shorts formats and modern engagement norms differ)

## Reproducibility

```bash
python ml/preprocessing/download_data.py
python ml/preprocessing/preprocess.py
```

Raw large CSV files are excluded from Git via `.gitignore`; `dataset_manifest.json` and `download_data.py` allow exact reproduction.

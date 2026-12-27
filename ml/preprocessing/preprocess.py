"""
Data Cleaning, Anonymization, and Preprocessing Pipeline for Spend It Right.

Reads raw public YouTube India Trending CSV + category JSON from ml/data/raw/,
removes duplicates, validates dates/metrics, anonymizes all creator identities
to deterministic opaque IDs (CR-0001...), classifies content topics using
pre-publication text (title + tags + description + category), and writes
anonymized processed data to ml/data/processed/.

No real creator names, handles, or contact details are saved in processed output.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "ml" / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "ml" / "data" / "processed"

TOPIC_KEYWORDS: List[Tuple[str, List[str]]] = [
    ("Skincare & Beauty", ["skin", "skincare", "sunscreen", "spf", "glow", "makeup", "beauty", "hair", "serum", "moisturizer", "routine", "cosmetic", "derma", "acne", "grooming", "fashion", "outfit", "style", "haul", "grwm", "lookbook"]),
    ("College & Education", ["college", "student", "exam", "study", "hostel", "campus", "university", "jee", "neet", "upsc", "class", "lecture", "tutorial", "learn", "course", "career", "tips", "hack", "book", "science", "math", "english", "explained", "school", "notes"]),
    ("Fitness & Wellness", ["fitness", "workout", "gym", "yoga", "health", "diet", "weight", "protein", "run", "running", "wellness", "mental", "meditation", "summer", "hydration", "exercise", "nutrition", "body", "sport"]),
    ("Travel & Lifestyle", ["travel", "trip", "vlog", "daily", "morning", "day in", "beach", "mountain", "goa", "manali", "vacation", "tour", "explore", "adventure", "lifestyle", "weekend", "outdoor", "summer", "holiday", "city", "hotel", "resort"]),
    ("Comedy & Relatable", ["comedy", "funny", "prank", "roast", "sketch", "meme", "parody", "standup", "stand up", "jokes", "laugh", "relatable", "vine", "types of", "expectation", "reality", "bakchodi", "masti"]),
    ("Tech & Gadgets", ["unboxing", "review", "phone", "smartphone", "iphone", "android", "laptop", "gadget", "tech", "camera", "app", "software", "specs", "comparison", "gaming", "pc", "headphones", "earbuds", "5g", "battery"]),
    ("Food & Cooking", ["recipe", "food", "cooking", "street food", "kitchen", "eat", "mukbang", "taste", "biryani", "cake", "dessert", "breakfast", "lunch", "dinner", "chai", "coffee", "restaurant", "spicy", "challenge"]),
    ("Music & Dance", ["song", "music", "official video", "lyrics", "dance", "choreography", "cover", "singer", "rap", "dj", "remix", "album", "audio", "teaser", "punjabi", "bollywood", "mv", "track"]),
    ("Sports & Cricket", ["cricket", "ipl", "match", "highlights", "football", "fifa", "virat", "dhoni", "rohit", "wicket", "goal", "batting", "bowling", "stadium", "tournament", "world cup", "kabaddi", "badminton"]),
    ("Entertainment & Cinema", ["trailer", "teaser", "movie", "film", "episode", "full episode", "serial", "promo", "web series", "interview", "celebrity", "star", "bigg boss", "kapil", "drama", "scene", "netflix", "hotstar"]),
    ("News & Current Affairs", ["news", "breaking", "live", "modi", "election", "politics", "debate", "report", "exclusive", "latest news", "headlines", "india", "pakistan", "budget", "police", "court", "update"]),
    ("Autos & Bikes", ["car", "bike", "motorcycle", "royal enfield", "ktm", "suv", "mileage", "test drive", "auto", "engine", "modified", "rider", "motovlog"]),
]

CATEGORY_DEFAULT_TOPIC: Dict[str, str] = {
    "Film & Animation": "Entertainment & Cinema",
    "Autos & Vehicles": "Autos & Bikes",
    "Music": "Music & Dance",
    "Pets & Animals": "Travel & Lifestyle",
    "Sports": "Sports & Cricket",
    "Travel & Events": "Travel & Lifestyle",
    "Gaming": "Tech & Gadgets",
    "People & Blogs": "Travel & Lifestyle",
    "Comedy": "Comedy & Relatable",
    "Entertainment": "Entertainment & Cinema",
    "News & Politics": "News & Current Affairs",
    "Howto & Style": "Skincare & Beauty",
    "Education": "College & Education",
    "Science & Technology": "Tech & Gadgets",
    "Nonprofits & Activism": "College & Education",
    "Shows": "Entertainment & Cinema",
    "Movies": "Entertainment & Cinema",
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASHTAG_PATTERN = re.compile(r"#\w+")


def load_category_map(path: Path) -> Dict[int, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    mapping: Dict[int, str] = {}
    for item in data.get("items", []):
        try:
            mapping[int(item["id"])] = item["snippet"]["title"]
        except (KeyError, ValueError, TypeError):
            continue
    return mapping


def parse_trending_date(series: pd.Series) -> pd.Series:
    sample = str(series.dropna().iloc[0]) if not series.dropna().empty else ""
    if re.match(r"^\d{2}\.\d{2}\.\d{2}$", sample):
        # Classic Kaggle YouTube format: YY.DD.MM
        return pd.to_datetime(series, format="%y.%d.%m", errors="coerce", utc=True)
    return pd.to_datetime(series, errors="coerce", utc=True)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "channelTitle": "channel_title",
        "categoryId": "category_id",
        "publishedAt": "publish_time",
        "view_count": "views",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def classify_topic(title: str, tags: str, description: str, category_name: str) -> Tuple[str, float]:
    """Rule-based transparent topic classifier using pre-publication text only."""
    text = f"{title} {title} {tags} {description[:300]}".lower()
    best_topic = CATEGORY_DEFAULT_TOPIC.get(category_name, "Entertainment & Cinema")
    best_hits = 0
    for topic, keywords in TOPIC_KEYWORDS:
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    confidence = min(0.95, 0.45 + 0.12 * best_hits) if best_hits > 0 else 0.40
    return best_topic, round(confidence, 3)


def anonymize_channel_id(raw_name: str, rank_map: Dict[str, str]) -> str:
    if raw_name not in rank_map:
        # Stable opaque IDs using ordered rank after sorting hashed names
        raise KeyError(raw_name)
    return rank_map[raw_name]


def count_tags(tag_str: str) -> int:
    if not isinstance(tag_str, str) or not tag_str.strip() or tag_str.strip().lower() in ("[none]", "none"):
        return 0
    parts = [p.strip() for p in tag_str.split("|") if p.strip() and p.strip().lower() != "[none]"]
    return len(parts)


def preprocess_dataset(csv_path: Path | None = None, cat_path: Path | None = None) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = csv_path or (RAW_DIR / "INvideos.csv")
    cat_path = cat_path or (RAW_DIR / "IN_category_id.json")

    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {csv_path}. Run download_data.py first.")

    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace", low_memory=False)
    df = normalize_columns(df)
    raw_rows = int(len(df))

    cat_map = load_category_map(cat_path)
    missing_before = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}

    # Ensure required columns exist
    for col, default in [
        ("tags", "[none]"),
        ("description", ""),
        ("dislikes", 0),
        ("comments_disabled", False),
        ("ratings_disabled", False),
        ("video_error_or_removed", False),
    ]:
        if col not in df.columns:
            df[col] = default

    # Drop error/removed or null core fields
    df["video_id"] = df["video_id"].astype(str).str.strip()
    df = df[~df["video_id"].isin(["#NAME?", "#VALUE!", "", "nan"])]
    df["channel_title"] = df["channel_title"].astype(str).str.strip()
    df = df[df["channel_title"].str.len() > 0]
    df["video_error_or_removed"] = df["video_error_or_removed"].astype(str).str.lower().isin(["true", "1"])
    df = df[~df["video_error_or_removed"]]

    df["publish_time_dt"] = pd.to_datetime(df["publish_time"], errors="coerce", utc=True)
    df["trending_date_dt"] = parse_trending_date(df["trending_date"]) if "trending_date" in df.columns else df["publish_time_dt"]

    df = df.dropna(subset=["publish_time_dt"])
    for num_col in ["views", "likes", "dislikes", "comment_count", "category_id"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0)
    df = df[df["views"] > 0]
    df = df[(df["likes"] >= 0) & (df["comment_count"] >= 0)]

    # Track how many days each video trended before deduplicating
    snap_counts = df.groupby("video_id").size().rename("trending_snapshot_count")

    # Sort so latest snapshot is retained as realized post outcome
    df = df.sort_values(["video_id", "trending_date_dt", "views"], ascending=[True, True, True])
    before_dedup = int(len(df))
    df = df.drop_duplicates(subset=["video_id"], keep="last").copy()
    duplicates_removed = before_dedup - int(len(df))

    df = df.merge(snap_counts, on="video_id", how="left")

    # Compute snapshot age (hours between publish and last trending snapshot)
    # Disclosed in evaluation as an observation-window variable (NOT used as prediction feature!)
    snapshot_end = df["trending_date_dt"] + pd.Timedelta(hours=23, minutes=59)
    df["snapshot_age_hours"] = ((snapshot_end - df["publish_time_dt"]).dt.total_seconds() / 3600.0).clip(lower=1.0)

    # Category name mapping
    df["category_id"] = df["category_id"].astype(int)
    df["category_name"] = df["category_id"].map(cat_map).fillna("Other")

    # Flags for disabled interactions (important for Campaign Auditor!)
    df["comments_disabled"] = df["comments_disabled"].astype(str).str.lower().isin(["true", "1"])
    df["ratings_disabled"] = df["ratings_disabled"].astype(str).str.lower().isin(["true", "1"])

    # Clean text fields (used ONLY for feature extraction / topic classification, then dropped or kept minimally)
    titles = df["title"].fillna("").astype(str)
    tags = df["tags"].fillna("").astype(str)
    descs = df["description"].fillna("").astype(str)

    # Deterministic anonymization of creator identities (salted SHA-256 ordering -> CR-0001...)
    unique_channels = sorted(
        df["channel_title"].unique().tolist(),
        key=lambda name: hashlib.sha256(f"spend-it-right-2027::{name}".encode("utf-8")).hexdigest(),
    )
    channel_to_id = {ch: f"CR-{idx + 1:04d}" for idx, ch in enumerate(unique_channels)}
    df["creator_id"] = df["channel_title"].map(channel_to_id)

    # Deterministic anonymized post_id
    df["post_id"] = df["video_id"].apply(
        lambda vid: "P-" + hashlib.sha256(f"post::{vid}".encode("utf-8")).hexdigest()[:10].upper()
    )

    # Pre-publication text features (safe before publish!)
    df["title_len"] = titles.str.len()
    df["title_word_count"] = titles.str.split().str.len().fillna(0).astype(int)
    df["title_caps_ratio"] = titles.apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(sum(1 for c in s if c.isalpha()), 1)
    ).round(4)
    df["title_has_question"] = titles.str.contains(r"\?", regex=True).astype(int)
    df["title_has_exclam"] = titles.str.contains(r"!", regex=True).astype(int)
    df["title_has_number"] = titles.str.contains(r"\d", regex=True).astype(int)
    df["title_has_pipe"] = titles.str.contains(r"\|", regex=True).astype(int)
    df["title_has_brackets"] = titles.str.contains(r"[\[\]\(\)]", regex=True).astype(int)
    df["title_non_ascii_ratio"] = titles.apply(
        lambda s: sum(1 for c in s if ord(c) > 127) / max(len(s), 1)
    ).round(4)
    df["tag_count"] = tags.apply(count_tags).astype(int)
    df["desc_len"] = descs.str.len().clip(upper=5000).astype(int)
    df["desc_has_links"] = descs.apply(lambda s: 1 if URL_PATTERN.search(s) else 0).astype(int)
    df["desc_hashtag_count"] = descs.apply(lambda s: len(HASHTAG_PATTERN.findall(s))).astype(int)

    # Pre-publication topic classification
    topics_and_conf = [
        classify_topic(t, tg, d, c)
        for t, tg, d, c in zip(titles, tags, descs, df["category_name"])
    ]
    df["topic"] = [x[0] for x in topics_and_conf]
    df["topic_confidence"] = [x[1] for x in topics_and_conf]

    # Store concise anonymized topic keyword summary (no raw channel names or links!)
    df["title_length_bucket"] = pd.cut(
        df["title_len"], bins=[-1, 35, 65, 95, 1000], labels=["short", "medium", "long", "very_long"]
    ).astype(str)

    # Convert publish_time to IST (+05:30) for India publishing rhythm
    ist_dt = df["publish_time_dt"].dt.tz_convert("Asia/Kolkata")
    df["publish_time"] = df["publish_time_dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["publish_date"] = ist_dt.dt.strftime("%Y-%m-%d")
    df["publish_hour_ist"] = ist_dt.dt.hour.astype(int)
    df["publish_dow"] = ist_dt.dt.dayofweek.astype(int)
    df["publish_is_weekend"] = (df["publish_dow"] >= 5).astype(int)
    df["publish_month"] = ist_dt.dt.month.astype(int)
    df["publish_year_week"] = ist_dt.dt.strftime("%Y-W%W")

    # Realized post outcomes (TARGETS — never leaked as current-post features!)
    df["views"] = df["views"].astype(int)
    df["likes"] = df["likes"].astype(int)
    df["dislikes"] = df["dislikes"].astype(int)
    df["comment_count"] = df["comment_count"].astype(int)
    df["engagement"] = (df["likes"] + df["comment_count"]).astype(int)
    df["engagement_rate"] = (df["engagement"] / df["views"].clip(lower=1)).round(6)
    df["like_rate"] = (df["likes"] / df["views"].clip(lower=1)).round(6)
    df["comment_rate"] = (df["comment_count"] / df["views"].clip(lower=1)).round(6)
    df["dislike_ratio"] = (df["dislikes"] / (df["likes"] + df["dislikes"]).clip(lower=1)).round(6)

    # Keep only anonymized columns (drop channel_title, video_id, thumbnail_link, raw description, raw title!)
    # Retain clean keyword flags (e.g., whether title mentions student/summer/brand-safe markers) without PII.
    combined_lower = (titles + " " + tags).str.lower()
    df["is_brand_safe_risk_text"] = combined_lower.str.contains(
        r"\b(scam|leak|controversy|arrest|murder|violence|abuse|adult|nsfw|gambling|betting|alcohol|smoking)\b",
        regex=True,
    ).astype(int)
    df["mentions_student_youth"] = combined_lower.str.contains(
        r"\b(college|student|campus|exam|hostel|study|teen|youth|university|school)\b",
        regex=True,
    ).astype(int)
    df["mentions_summer_skin"] = combined_lower.str.contains(
        r"\b(summer|sun|sunscreen|skin|skincare|tan|glow|sweat|beach|heat|spf|hydration)\b",
        regex=True,
    ).astype(int)
    df["is_sponsored_hint"] = (titles + " " + descs.str.slice(0, 400)).str.lower().str.contains(
        r"\b(#ad|sponsored|paid partnership|in collaboration with|promo code|use code)\b",
        regex=True,
    ).astype(int)

    # Sort chronologically by publish_time
    df = df.sort_values(["publish_time_dt", "post_id"]).reset_index(drop=True)

    keep_cols = [
        "post_id",
        "creator_id",
        "publish_time",
        "publish_date",
        "publish_year_week",
        "publish_hour_ist",
        "publish_dow",
        "publish_is_weekend",
        "publish_month",
        "category_id",
        "category_name",
        "topic",
        "topic_confidence",
        "title_len",
        "title_word_count",
        "title_caps_ratio",
        "title_has_question",
        "title_has_exclam",
        "title_has_number",
        "title_has_pipe",
        "title_has_brackets",
        "title_non_ascii_ratio",
        "title_length_bucket",
        "tag_count",
        "desc_len",
        "desc_has_links",
        "desc_hashtag_count",
        "is_brand_safe_risk_text",
        "mentions_student_youth",
        "mentions_summer_skin",
        "is_sponsored_hint",
        "comments_disabled",
        "ratings_disabled",
        "trending_snapshot_count",
        "snapshot_age_hours",
        "views",
        "likes",
        "dislikes",
        "comment_count",
        "engagement",
        "engagement_rate",
        "like_rate",
        "comment_rate",
        "dislike_ratio",
    ]
    out_df = df[keep_cols].copy()
    out_path = PROCESSED_DIR / "posts_anonymized.csv"
    out_df.to_csv(out_path, index=False)

    creator_counts = out_df.groupby("creator_id").size()
    report = {
        "raw_rows": raw_rows,
        "after_validity_filter_rows": before_dedup,
        "duplicates_removed": duplicates_removed,
        "final_unique_posts": int(len(out_df)),
        "unique_creators": int(out_df["creator_id"].nunique()),
        "creators_with_3plus_posts": int((creator_counts >= 3).sum()),
        "creators_with_5plus_posts": int((creator_counts >= 5).sum()),
        "creators_with_10plus_posts": int((creator_counts >= 10).sum()),
        "date_min": str(out_df["publish_date"].min()),
        "date_max": str(out_df["publish_date"].max()),
        "median_views": int(out_df["views"].median()),
        "mean_views": int(out_df["views"].mean()),
        "median_engagement": int(out_df["engagement"].median()),
        "median_engagement_rate": round(float(out_df["engagement_rate"].median()), 5),
        "median_snapshot_age_hours": round(float(out_df["snapshot_age_hours"].median()), 1),
        "missing_values_before_cleaning": missing_before,
        "category_distribution": out_df["category_name"].value_counts().to_dict(),
        "topic_distribution": out_df["topic"].value_counts().to_dict(),
        "anonymized": True,
        "raw_channel_names_retained": False,
        "disclosed_limitations": [
            "Dataset covers historical YouTube India trending videos (selection bias toward posts that reached the trending tab).",
            "Subscriber/follower counts are not included in the public CSV, so creator tiers and commercial INR pricing are explicitly labeled simulated assumptions.",
            "Observed views/likes/comments represent cumulative counts at the trending snapshot (median snapshot age recorded), not instantaneous post-launch counts.",
            "Shares and watch duration are unavailable in this public dataset.",
            "Historical data dates from 2017–2018; platform formats (Shorts/Reels) and engagement norms have evolved since then.",
        ],
    }
    report_path = PROCESSED_DIR / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = preprocess_dataset()
    print(json.dumps(rep, indent=2))

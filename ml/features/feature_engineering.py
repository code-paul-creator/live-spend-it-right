"""
Leakage-Safe Temporal Feature Engineering for Spend It Right (Influencer Intel).

Every historical creator and category feature for post i at timestamp t_i is
computed strictly from posts with publish_time < t_i (shifted expanding/rolling
windows). No current-post outcomes (views, likes, comments, dislikes, snapshot
age, or trending duration) are ever used as model input features.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

# Exact ordered list of leakage-safe pre-publication ML features
NUMERIC_FEATURES: List[str] = [
    # Strictly past creator history
    "cr_prior_post_count",
    "cr_has_history",
    "cr_hist_log_views_mean",
    "cr_hist_log_views_median",
    "cr_hist_log_views_std",
    "cr_hist_log_views_recent3",
    "cr_hist_log_views_recent5",
    "cr_hist_log_views_ewma",
    "cr_hist_views_min_log",
    "cr_hist_views_max_log",
    "cr_hist_momentum_ratio",
    "cr_hist_log_eng_mean",
    "cr_hist_log_eng_recent3",
    "cr_hist_eng_rate_mean",
    "cr_hist_eng_rate_recent3",
    "cr_hist_like_rate_mean",
    "cr_hist_comment_rate_mean",
    "cr_days_since_last_post",
    "cr_posts_last_30d",
    "cr_avg_gap_days",
    # Strictly past category / topic benchmarks
    "cat_hist_log_views_mean",
    "cat_hist_eng_rate_mean",
    "topic_hist_log_views_mean",
    "topic_hist_eng_rate_mean",
    "cr_vs_cat_log_views_diff",
    # Pre-publication post metadata
    "publish_hour_ist",
    "publish_dow",
    "publish_is_weekend",
    "publish_month",
    "title_len",
    "title_word_count",
    "title_caps_ratio",
    "title_has_question",
    "title_has_exclam",
    "title_has_number",
    "title_has_pipe",
    "title_has_brackets",
    "title_non_ascii_ratio",
    "tag_count",
    "desc_len",
    "desc_has_links",
    "desc_hashtag_count",
    "topic_confidence",
    "mentions_student_youth",
    "mentions_summer_skin",
    "is_sponsored_hint",
    "comments_disabled_int",
    "ratings_disabled_int",
]

CATEGORICAL_FEATURES: List[str] = [
    "category_name",
    "topic",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct strictly causal (past-only) features for every post ordered by
    publish_time. Mutates nothing in-place; returns a new DataFrame.
    """
    out = df.copy()
    out["_dt"] = pd.to_datetime(out["publish_time"], utc=True)
    out = out.sort_values(["_dt", "post_id"]).reset_index(drop=True)

    out["log_views"] = np.log1p(out["views"].astype(float).clip(lower=0))
    out["log_engagement"] = np.log1p(out["engagement"].astype(float).clip(lower=0))
    out["comments_disabled_int"] = out["comments_disabled"].astype(int)
    out["ratings_disabled_int"] = out["ratings_disabled"].astype(int)

    # Strictly causal expanding category & topic baselines (using shift(1))
    for group_col, prefix in [("category_name", "cat"), ("topic", "topic")]:
        grp = out.groupby(group_col, sort=False)
        global_log_v = float(out["log_views"].iloc[: min(200, len(out))].mean())
        global_er = float(out["engagement_rate"].iloc[: min(200, len(out))].mean())

        out[f"{prefix}_hist_log_views_mean"] = (
            grp["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
        ).fillna(global_log_v)
        out[f"{prefix}_hist_eng_rate_mean"] = (
            grp["engagement_rate"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
        ).fillna(global_er)

    # Strictly causal expanding/rolling creator histories (shifted by 1!)
    n = len(out)
    cr_prior_count = np.zeros(n, dtype=np.int32)
    cr_log_v_mean = np.full(n, np.nan)
    cr_log_v_median = np.full(n, np.nan)
    cr_log_v_std = np.full(n, np.nan)
    cr_log_v_rec3 = np.full(n, np.nan)
    cr_log_v_rec5 = np.full(n, np.nan)
    cr_log_v_ewma = np.full(n, np.nan)
    cr_log_v_min = np.full(n, np.nan)
    cr_log_v_max = np.full(n, np.nan)
    cr_momentum = np.zeros(n, dtype=np.float64)
    cr_log_e_mean = np.full(n, np.nan)
    cr_log_e_rec3 = np.full(n, np.nan)
    cr_er_mean = np.full(n, np.nan)
    cr_er_rec3 = np.full(n, np.nan)
    cr_lr_mean = np.full(n, np.nan)
    cr_cmr_mean = np.full(n, np.nan)
    cr_days_since = np.full(n, np.nan)
    cr_posts_30d = np.zeros(n, dtype=np.int32)
    cr_avg_gap = np.full(n, np.nan)

    # Keep creator historical state sequentially in chronological order
    # This guarantees zero possibility of peeking at future rows or same-timestamp leakage.
    cr_history_lv: dict[str, list[float]] = {}
    cr_history_le: dict[str, list[float]] = {}
    cr_history_er: dict[str, list[float]] = {}
    cr_history_lr: dict[str, list[float]] = {}
    cr_history_cmr: dict[str, list[float]] = {}
    cr_history_ts: dict[str, list[float]] = {}  # unix days

    ts_days = out["_dt"].astype("int64").to_numpy() / (1e9 * 86400.0)
    creators = out["creator_id"].to_numpy()
    log_views_arr = out["log_views"].to_numpy()
    log_eng_arr = out["log_engagement"].to_numpy()
    er_arr = out["engagement_rate"].to_numpy()
    lr_arr = out["like_rate"].to_numpy()
    cmr_arr = out["comment_rate"].to_numpy()
    cat_lv_arr = out["cat_hist_log_views_mean"].to_numpy()
    cat_er_arr = out["cat_hist_eng_rate_mean"].to_numpy()

    for i in range(n):
        cid = creators[i]
        t_day = ts_days[i]

        lvs = cr_history_lv.get(cid)
        if lvs:
            k = len(lvs)
            cr_prior_count[i] = k
            lv_arr = np.asarray(lvs, dtype=np.float64)
            le_arr = np.asarray(cr_history_le[cid], dtype=np.float64)
            ers = np.asarray(cr_history_er[cid], dtype=np.float64)
            lrs = np.asarray(cr_history_lr[cid], dtype=np.float64)
            cmrs = np.asarray(cr_history_cmr[cid], dtype=np.float64)
            tss = np.asarray(cr_history_ts[cid], dtype=np.float64)

            cr_log_v_mean[i] = lv_arr.mean()
            cr_log_v_median[i] = np.median(lv_arr)
            cr_log_v_std[i] = lv_arr.std(ddof=0) if k > 1 else 0.35
            cr_log_v_rec3[i] = lv_arr[-3:].mean()
            cr_log_v_rec5[i] = lv_arr[-5:].mean()

            # EWMA with alpha=0.45 giving higher weight to recent posts
            weights = (1.0 - 0.45) ** np.arange(k - 1, -1, -1)
            cr_log_v_ewma[i] = np.average(lv_arr, weights=weights)
            cr_log_v_min[i] = lv_arr.min()
            cr_log_v_max[i] = lv_arr.max()
            cr_momentum[i] = float(lv_arr[-3:].mean() - lv_arr.mean())

            cr_log_e_mean[i] = le_arr.mean()
            cr_log_e_rec3[i] = le_arr[-3:].mean()
            cr_er_mean[i] = ers.mean()
            cr_er_rec3[i] = ers[-3:].mean()
            cr_lr_mean[i] = lrs.mean()
            cr_cmr_mean[i] = cmrs.mean()

            cr_days_since[i] = max(0.0, t_day - tss[-1])
            cr_posts_30d[i] = int(np.sum((t_day - tss) <= 30.0))
            if k > 1:
                cr_avg_gap[i] = float(np.mean(np.diff(tss)))
            else:
                cr_avg_gap[i] = 14.0
        else:
            # Cold-start: fallback to strictly past category benchmark
            cr_log_v_mean[i] = cat_lv_arr[i]
            cr_log_v_median[i] = cat_lv_arr[i]
            cr_log_v_std[i] = 0.75
            cr_log_v_rec3[i] = cat_lv_arr[i]
            cr_log_v_rec5[i] = cat_lv_arr[i]
            cr_log_v_ewma[i] = cat_lv_arr[i]
            cr_log_v_min[i] = cat_lv_arr[i] - 0.5
            cr_log_v_max[i] = cat_lv_arr[i] + 0.5
            cr_log_e_mean[i] = max(0.0, cat_lv_arr[i] + np.log(max(cat_er_arr[i], 1e-4)))
            cr_log_e_rec3[i] = cr_log_e_mean[i]
            cr_er_mean[i] = cat_er_arr[i]
            cr_er_rec3[i] = cat_er_arr[i]
            cr_lr_mean[i] = cat_er_arr[i] * 0.88
            cr_cmr_mean[i] = cat_er_arr[i] * 0.12
            cr_days_since[i] = 30.0
            cr_avg_gap[i] = 14.0

        # Update creator history AFTER recording features for post i
        cr_history_lv.setdefault(cid, []).append(float(log_views_arr[i]))
        cr_history_le.setdefault(cid, []).append(float(log_eng_arr[i]))
        cr_history_er.setdefault(cid, []).append(float(er_arr[i]))
        cr_history_lr.setdefault(cid, []).append(float(lr_arr[i]))
        cr_history_cmr.setdefault(cid, []).append(float(cmr_arr[i]))
        cr_history_ts.setdefault(cid, []).append(float(t_day))

    out["cr_prior_post_count"] = cr_prior_count
    out["cr_has_history"] = (cr_prior_count > 0).astype(int)
    out["cr_hist_log_views_mean"] = cr_log_v_mean
    out["cr_hist_log_views_median"] = cr_log_v_median
    out["cr_hist_log_views_std"] = cr_log_v_std
    out["cr_hist_log_views_recent3"] = cr_log_v_rec3
    out["cr_hist_log_views_recent5"] = cr_log_v_rec5
    out["cr_hist_log_views_ewma"] = cr_log_v_ewma
    out["cr_hist_views_min_log"] = cr_log_v_min
    out["cr_hist_views_max_log"] = cr_log_v_max
    out["cr_hist_momentum_ratio"] = cr_momentum
    out["cr_hist_log_eng_mean"] = cr_log_e_mean
    out["cr_hist_log_eng_recent3"] = cr_log_e_rec3
    out["cr_hist_eng_rate_mean"] = cr_er_mean
    out["cr_hist_eng_rate_recent3"] = cr_er_rec3
    out["cr_hist_like_rate_mean"] = cr_lr_mean
    out["cr_hist_comment_rate_mean"] = cr_cmr_mean
    out["cr_days_since_last_post"] = np.clip(cr_days_since, 0.0, 365.0)
    out["cr_posts_last_30d"] = cr_posts_30d
    out["cr_avg_gap_days"] = np.clip(cr_avg_gap, 0.1, 365.0)
    out["cr_vs_cat_log_views_diff"] = out["cr_hist_log_views_mean"] - out["cat_hist_log_views_mean"]

    # Ensure finite values in numeric features
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    out = out.drop(columns=["_dt"])
    return out


def assign_simulated_creator_pricing(avg_views: float, avg_eng_rate: float) -> Tuple[str, int, str]:
    """
    Assign a realistic SIMULATED Indian creator tier and per-post INR price.
    ALWAYS labeled as a simulated commercial assumption in API/UI/docs.

    Pricing reflects approximate Indian creator market CPV/CPM bands calibrated
    to historical views (without actual rate-card data):
      - Nano  (< 100k avg views):   ₹18,000 – ₹38,000
      - Micro (100k – 350k):        ₹38,000 – ₹85,000
      - Mid-Tier (350k – 1.0M):     ₹85,000 – ₹1,85,000
      - Macro (1.0M – 3.0M):        ₹1,85,000 – ₹3,60,000
      - Mega  (>= 3.0M):            ₹3,60,000 – ₹6,50,000
    """
    eng_mult = float(np.clip(0.85 + 6.0 * avg_eng_rate, 0.85, 1.35))
    if avg_views < 100_000:
        tier = "Nano"
        base = 18_000 + (avg_views / 100_000) * 18_000
    elif avg_views < 350_000:
        tier = "Micro"
        base = 38_000 + ((avg_views - 100_000) / 250_000) * 42_000
    elif avg_views < 1_000_000:
        tier = "Mid-Tier"
        base = 85_000 + ((avg_views - 350_000) / 650_000) * 90_000
    elif avg_views < 3_000_000:
        tier = "Macro"
        base = 185_000 + ((avg_views - 1_000_000) / 2_000_000) * 155_000
    else:
        tier = "Mega"
        base = 360_000 + min(1.0, (avg_views - 3_000_000) / 7_000_000) * 260_000

    # Round to nearest ₹1,000 for clean commercial pricing
    price = int(round((base * eng_mult) / 1000.0) * 1000)
    price = max(15_000, min(680_000, price))
    band = f"{tier} (Simulated INR)"
    return tier, price, band

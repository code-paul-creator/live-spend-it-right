# Model Card — Influencer Intel (`influencer-intel-v1.0`)

## Model Overview

- **Task:** Predict next-post **views** (`log1p(views)`) and **engagement** (`log1p(likes + comment_count)`) for anonymized creators before publication, with calibrated **80% prediction intervals** and exact feature attributions.
- **Architecture:**
  - Point prediction (views): Weighted ensemble **`0.45 × LightGBM + 0.55 × XGBoost`** (weights selected strictly on the chronological calibration split, never test).
  - Point prediction (engagement): Weighted ensemble **`0.50 × LightGBM + 0.50 × XGBoost`**.
  - Uncertainty intervals: Quantile LightGBM (`q10`, `q90`) calibrated with **Mondrian Split Conformalized Quantile Regression (CQR)** stratified by creator history depth (`0`, `1–4`, `5+` prior posts).
  - Explainability: Exact native **TreeSHAP** (`pred_contrib=True`) on LightGBM for both global feature importance and per-creator prediction drivers.

## Leakage-Safe Feature Set (49 Features)

- **Strictly causal creator history** (`publish_time < post_i.publish_time`): prior post count, historical log-views mean/median/std/min/max, EWMA (`α=0.45`), recent-3 & recent-5 averages, momentum ratio, engagement/like/comment rates, days since last post, 30-day cadence, average gap.
- **Strictly causal category & topic benchmarks:** expanding past means for `category_name` and `topic`.
- **Pre-publication post metadata:** IST publish hour, day of week, weekend, month, title length/word/caps/punctuation features, tag count, description length/links/hashtags, keyword flags, disabled-interaction history.
- **Excluded forbidden columns (verified by unit test):** `views`, `likes`, `dislikes`, `comment_count`, `engagement`, `engagement_rate`, `like_rate`, `comment_rate`, `dislike_ratio`, `snapshot_age_hours`, `trending_snapshot_count`.

## Intended Use & Ethical Boundaries

- Designed to assist non-technical marketing managers in comparing creator expectations, uncertainty, and cost efficiency before committing campaign budgets.
- **Not** intended for automated contracting, real payment execution, or public fraud accusation. Campaign Auditor flags are statistical review indicators only.

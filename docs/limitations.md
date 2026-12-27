# Limitations & Honest Disclosures

1. **Historical Dataset Age:** The public CC0 YouTube India trending dataset covers `2017-05-28` to `2018-06-13`. Short-form video formats (Shorts, Reels) and modern creator economics have evolved significantly since 2018.
2. **Trending Selection Bias:** All posts in the dataset reached YouTube's India trending tab, so model performance reflects trending-eligible creators rather than the entire long tail of small accounts.
3. **Simulated Commercial Pricing & Tiers:** Public datasets do not contain real creator rate cards or historical follower counts. All creator tiers (`Nano`–`Mega`) and per-post INR fees are **simulated commercial assumptions** derived strictly from pre-publication historical views & engagement rates.
4. **Observation Window:** Cumulative views/likes/comments were captured at the latest trending snapshot (`median age: 60.1 hours`). Snapshot age and trending duration are strictly excluded from ML features to prevent leakage.
5. **Anomaly ≠ Fraud:** Statistical anomalies flagged by Isolation Forest or z-score checks reflect unusual variance or spikes worth human editorial review. They are **never** proof of fake followers or bots.
6. **Non-Causal Backtesting:** Out-of-sample backtesting shows historical allocation efficiency on organic posts, **not** causal lift from paid sponsorships.
7. **Live LLM Baseline:** External LLM API calls (`run_llm_baseline.py`) are not executed in the offline build environment because no API key is configured. Deterministic intent parsing and grounded templated explanations ensure zero hallucinations.
8. **Missing Platform Signals:** Watch duration, share counts, audience demographics, and follower-growth curves require private creator API permissions and are unavailable in public CSVs.

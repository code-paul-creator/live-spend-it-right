# Evaluation Report — Four Mandatory Validation Tests

All metrics below are computed directly by `ml/training/train_models.py` on **unseen future posts** (`ml/artifacts/evaluation_report.json`). Zero metrics are estimated or fabricated.

## Test 1 — Temporal Holdout (Leakage-Safe)

| Split | Date Range | Posts | Purpose |
|---|---|---:|---|
| Train (65%) | `2017-05-28` → `2018-03-16` | 10,597 | Fit point & quantile regressors |
| Calibration (15%) | `2018-03-16` → `2018-04-24` | 2,446 | Ensemble blend weights & Split CQR calibration |
| **Test Holdout (20%)** | `2018-04-24` → `2018-06-13` | **3,261** | Final out-of-sample evaluation (3,160 returning, 101 cold-start) |

**Leakage Audit:** `PASSED`. Zero post-publication features (`views`, `likes`, `dislikes`, `comment_count`, `snapshot_age_hours`, `trending_snapshot_count`) are included in `ALL_FEATURES`.

### Ensemble Performance on Unseen Future Posts

| Subset | N | MAE (views) | RMSE (views) | R² (raw) | MAE (log) | RMSE (log) | R² (log) | Median APE | WAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All Test Posts (Views) | 3,261 | 504,350 | 1,847,853 | 0.2382 | 0.6179 | 0.8374 | 0.5965 | 42.5% | 62.1% |
| Returning Creators (Views) | 3,160 | 486,649 | 1,791,398 | 0.2581 | 0.5987 | 0.8084 | 0.6172 | 41.4% | 60.8% |

## Test 2 — Baseline Comparison (Views, Identical Temporal Holdout)

### All Test Posts (`n = 3,261`)

| Model | MAE (views) | RMSE (views) | R² (raw) | MAE (log) | RMSE (log) | R² (log) | Median APE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Category+Topic Heuristic (Proxy Baseline B) | 664,996 | 2,165,530 | -0.0463 | 0.9472 | 1.2280 | 0.1323 | 64.3% |
| Creator Recent-3 Avg (Baseline A) | 513,556 | 1,775,180 | 0.2969 | 0.6509 | 0.9079 | 0.5257 | 43.2% |
| Creator All-Hist Avg | 504,293 | **1,763,561** | **0.3061** | 0.6541 | 0.8828 | 0.5516 | 44.8% |
| Ridge Linear Regression | 516,536 | 1,842,484 | 0.2426 | 0.6408 | 0.8525 | 0.5818 | 45.1% |
| LightGBM (`lgb_views`) | **503,841** | 1,838,308 | 0.2460 | 0.6181 | **0.8364** | **0.5974** | 42.7% |
| XGBoost (`xgb_views`) | 505,954 | 1,854,434 | 0.2327 | 0.6215 | 0.8429 | 0.5912 | 42.9% |
| **Spend It Right Ensemble** | 504,350 | 1,847,853 | 0.2382 | **0.6179** | 0.8374 | 0.5965 | **42.5%** |

### Returning Creators Only (`n = 3,160`)

- **Spend It Right Ensemble** beats Creator Recent-3 Avg on **log-RMSE (`0.8084` vs `0.8831`, −8.5%)**, **log-R² (`0.6172` vs `0.5432`, +0.074)**, **log-MAE (`0.5987` vs `0.6322`)**, **raw MAE (`486,649` vs `495,921`)**, **Median APE (`41.4%` vs `42.2%`)**, and **WAPE (`60.8%` vs `62.0%`)**.
- **Honest Trade-Off:** Raw-view RMSE favors simple historical averages (`1.71M` vs `1.79M`) because log-space loss optimizes multiplicative accuracy across Nano–Mega creators rather than chasing rare 20M+ viral spikes.
- **LLM Baseline Status (`Test 2B`):** `NOT_RUN_NO_API_KEY`. No external LLM API key is configured in the build environment. Rather than fabricating LLM guesses, we provide the ready-to-run script `ml/evaluation/run_llm_baseline.py`.

## Test 3 — Uncertainty Calibration (80% Prediction Interval)

Method: **Split Conformalized Quantile Regression (CQR)** on LightGBM `q10`/`q90`.

- **Views Global CQR 80% Actual Coverage:** **`79.91%`** (target `80.0%` — calibrated within **0.09 pp**)
- **Engagement Global CQR 80% Actual Coverage:** **`81.48%`** (target `80.0%`)

| History Depth Bucket | N (Test) | Global CQR Coverage | Mondrian CQR Coverage | Avg Width (log) |
|---|---:|---:|---:|---:|
| Cold-start (`0` prior posts) | 101 | 79.21% | 84.16% | 3.748 |
| Emerging (`1–4` prior posts) | 400 | 77.75% | 81.75% | 2.557 |
| Established (`5+` prior posts) | 2,760 | 80.25% | 79.35% | 1.760 |

Intervals naturally widen for cold-start creators (`3.75` log width) and tighten by more than **2×** for established creators (`1.76` log width).

## Test 4 — Historical Budget Plan Backtest (`₹10L` & `₹6L`)

Evaluated strictly on the **465 returning creators** (`≥2` prior posts) using each creator's first unseen post in the future test window, identical simulated INR pricing derived strictly from pre-test history, and HiGHS MILP optimization.

| Budget | Strategy | Allocated (INR) | Creators | Actual Views | Actual Eng. | Eng. Rate | Actual CPM | Actual CPE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **₹10L** | **Spend It Right (ML + CQR)** | ₹10,00,000 | 4 | 7.16M | **357,725** | **5.00%** | ₹139.62 | **₹2.80** |
| ₹10L | Most-Followed Proxy (Hist. Views) | ₹9,99,000 | 3 | **16.19M** | 249,830 | 1.54% | **₹61.69** | ₹4.00 |
| ₹10L | Random Selection (50-run avg) | ₹9,94,800 | — | 10.48M | 272,917 | 2.60% | ₹94.93 | ₹3.65 |
| **₹6L** | **Spend It Right (ML + CQR)** | ₹6,00,000 | — | — | **+79.3% vs proxy** | — | +72.2% vs proxy | **−44.5% vs proxy** |

**Key Takeaway (Honest Trade-Off):** On ₹10L, the ML+CQR engagement-weighted objective delivered **+43.2% more actual engagement**, **3.2× higher engagement rate (5.00% vs 1.54%)**, and **−30.0% lower CPE (₹2.80 vs ₹4.00)** — while trading off raw passive views (`−55.8%`) compared to buying giant movie-trailer/music channels.

> **Causal Disclaimer:** Historical backtesting measures out-of-sample allocation efficiency on past organic trending posts. It is **NOT** proof of causal paid-campaign lift or guaranteed brand ROI.

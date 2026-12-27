# ML Pipeline (`ml/`)

Reproducible pipeline for **Spend It Right — Influencer Intel**.

## Directory Map

- `preprocessing/download_data.py` — Downloads public CC0 YouTube India dataset (`INvideos.csv` + checksum manifest).
- `preprocessing/preprocess.py` — Deduplicates snapshots, cleans nulls, extracts safe pre-publication text/topic features, and anonymizes all creators to `CR-XXXX`.
- `features/feature_engineering.py` — Builds 49 strictly causal (past-only) temporal features and simulated INR pricing bands.
- `training/train_models.py` — Runs strict chronological 65/15/20 train/cal/test split, trains LightGBM, XGBoost, Ridge, Quantile LightGBM + Mondrian Split CQR 80% intervals, computes exact TreeSHAP values, executes all 4 validation tests, and saves artifacts to `ml/artifacts/`.
- `evaluation/run_llm_baseline.py` — Optional script to run a real LLM prediction baseline (requires `OPENAI_API_KEY`).

## Run End-to-End

```bash
python ml/preprocessing/download_data.py
python ml/preprocessing/preprocess.py
python ml/training/train_models.py
```

Key saved outputs:
- `ml/artifacts/influencer_intel_bundle.joblib`
- `ml/artifacts/evaluation_report.json`

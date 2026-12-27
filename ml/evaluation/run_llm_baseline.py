"""
Optional Live LLM Baseline Evaluation Script (Test 2B).

Evaluates an environment-configured LLM (OpenAI / Gemini / Anthropic) on the
exact same temporal holdout sample using ONLY pre-publication creator metadata
(no future metrics) so it can be compared honestly against the trained ML model
and creator recent-average baseline.

Run manually when an API key is configured:
    OPENAI_API_KEY=... python ml/evaluation/run_llm_baseline.py --sample-size 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_PATH = ROOT_DIR / "ml" / "data" / "processed" / "posts_features.csv"
REPORT_PATH = ROOT_DIR / "ml" / "artifacts" / "evaluation_report.json"


def build_prompt(row: pd.Series) -> str:
    hist_v = int(round(np.expm1(float(row["cr_hist_log_views_mean"]))))
    rec3_v = int(round(np.expm1(float(row["cr_hist_log_views_recent3"]))))
    return (
        "Predict the expected view count for an upcoming YouTube India video using ONLY pre-publication history.\n"
        f"- Category: {row['category_name']}\n"
        f"- Topic: {row['topic']}\n"
        f"- Creator prior posts: {int(row['cr_prior_post_count'])}\n"
        f"- Creator historical avg views: {hist_v:,}\n"
        f"- Creator last-3 avg views: {rec3_v:,}\n"
        f"- Creator avg engagement rate: {float(row['cr_hist_eng_rate_mean']) * 100:.2f}%\n"
        f"- Publish hour (IST): {int(row['publish_hour_ist'])}, Weekend: {int(row['publish_is_weekend'])}\n"
        f"- Title length: {int(row['title_len'])} chars, Tags: {int(row['tag_count'])}\n"
        "Respond with ONLY a single integer representing predicted views."
    )


def call_openai(prompt: str, api_key: str, model: str) -> float | None:
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 20,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    digits = re.sub(r"[^\d]", "", text)
    return float(digits) if digits else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=50)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("OPENAI_API_KEY is not set. Exiting without fabricating LLM results.")
        return 0

    df = pd.read_csv(PROCESSED_PATH)
    test_df = df.iloc[int(len(df) * 0.80) :].copy()
    sample = test_df.sample(n=min(args.sample_size, len(test_df)), random_state=42)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    y_true, y_pred = [], []
    for _, row in sample.iterrows():
        pred = call_openai(build_prompt(row), api_key, model)
        if pred is not None and pred > 0:
            y_true.append(float(row["views"]))
            y_pred.append(pred)

    if len(y_true) < 5:
        print("Insufficient valid LLM predictions.")
        return 1

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    llm_res = {
        "status": "COMPLETED",
        "provider": "openai",
        "model": model,
        "n_evaluated": int(len(yt)),
        "mae": round(float(mean_absolute_error(yt, yp)), 1),
        "rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 1),
        "r2": round(float(r2_score(yt, yp)), 4),
        "mae_log": round(float(mean_absolute_error(np.log1p(yt), np.log1p(yp))), 4),
        "rmse_log": round(float(np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(yp)))), 4),
        "r2_log": round(float(r2_score(np.log1p(yt), np.log1p(yp))), 4),
    }
    print(json.dumps(llm_res, indent=2))
    if REPORT_PATH.exists():
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        rep["test_2_baseline_comparison"]["llm_baseline_status"] = llm_res
        REPORT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

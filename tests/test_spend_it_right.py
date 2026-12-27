"""Comprehensive automated test suite for Spend It Right."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.app.main import app
from backend.app.services.copilot import parse_inr_budget, understand_campaign_brief
from ml.features.feature_engineering import ALL_FEATURES
from ml.training.train_models import FORBIDDEN_LEAKAGE_COLS

PROCESSED_CSV = ROOT_DIR / "ml" / "data" / "processed" / "posts_anonymized.csv"
EVAL_JSON = ROOT_DIR / "ml" / "artifacts" / "evaluation_report.json"


def test_processed_dataset_is_anonymized_and_clean():
    assert PROCESSED_CSV.exists()
    df = pd.read_csv(PROCESSED_CSV)
    assert len(df) > 10_000
    assert "channel_title" not in df.columns
    assert "video_id" not in df.columns
    assert df["creator_id"].str.match(r"^CR-\d{4}$").all()
    assert (df["views"] > 0).all()


def test_no_future_leakage_in_ml_features():
    leaked = set(ALL_FEATURES).intersection(FORBIDDEN_LEAKAGE_COLS)
    assert not leaked, f"Found forbidden leakage features: {leaked}"


def test_evaluation_report_contains_all_four_tests():
    rep = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert rep["leakage_audit"]["passed"] is True
    assert "test_1_temporal_holdout" in rep
    assert "test_2_baseline_comparison" in rep
    assert "test_3_uncertainty_calibration" in rep
    assert "test_4_budget_backtest" in rep
    # Honest 80% calibration check
    cov = rep["test_3_uncertainty_calibration"]["views_cqr_actual_coverage"]
    assert 0.72 <= cov <= 0.88, f"Unexpected CQR coverage: {cov}"


def test_inr_budget_parser():
    assert parse_inr_budget("We have ₹10 lakh") == 1_000_000
    assert parse_inr_budget("Cut the budget to ₹6,00,000.") == 600_000
    assert parse_inr_budget("Set budget to 1.5 crore") == 15_000_000
    assert parse_inr_budget("We have 8.5L") == 850_000


def test_understand_campaign_brief():
    parsed = understand_campaign_brief(
        "We are launching a sunscreen for college students. We have ₹10 lakh. We want awareness and authentic reach."
    )
    assert parsed["budget_inr"] == 1_000_000
    assert parsed["product_category"] == "Skincare & Beauty"
    assert "College & Education" in parsed["target_topics"]


def test_end_to_end_api_demo_workflow():
    with TestClient(app) as client:
        # Health & model metadata
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        mi = client.get("/api/model/info")
        assert mi.status_code == 200
        assert mi.json()["preprocessing_summary"]["anonymized"] is True

        ev = client.get("/api/evaluation/report")
        assert ev.status_code == 200
        assert "test_4_budget_backtest" in ev.json()

        # Step 1–6: Generate ₹10L sunscreen plan
        gen = client.post(
            "/api/campaign/generate-plan",
            json={
                "brief": "We are launching a sunscreen for college students. We have ₹10 lakh. We want strong awareness, authentic content, and good reach among college students."
            },
        )
        assert gen.status_code == 200
        cmp = gen.json()
        cid = cmp["id"]
        p10 = cmp["active_plan"]
        assert p10["allocated_inr"] <= 1_000_000
        assert p10["allocated_inr"] > 0
        assert len(p10["selected_creators"]) >= 3
        for cr in p10["selected_creators"]:
            assert cr["predicted_views"] > 0
            assert cr["predicted_views_low_80"] <= cr["predicted_views"] <= cr["predicted_views_high_80"]
            assert cr["is_simulated_price"] is True
            assert cr["creator_id"].startswith("CR-")

        # Auditor disagreement check
        assert len(p10["disagreements"]) >= 1

        # Step 8: "Why not this creator?"
        c_why = client.post("/api/campaign/chat", json={"campaign_id": cid, "message": "Why not this creator?"})
        assert c_why.status_code == 200
        assert "CR-" in c_why.json()["reply"]

        # Step 9–10: "Cut the budget to ₹6,00,000."
        c_cut = client.post("/api/campaign/chat", json={"campaign_id": cid, "message": "Cut the budget to ₹6,00,000."})
        assert c_cut.status_code == 200
        p6 = c_cut.json()["campaign"]["active_plan"]
        assert p6["budget_inr"] == 600_000
        assert p6["allocated_inr"] <= 600_000
        assert p6["allocated_inr"] < p10["allocated_inr"]

        # Additional NL constraint tests
        c_small = client.post("/api/campaign/chat", json={"campaign_id": cid, "message": "Increase our focus on smaller creators."})
        assert c_small.status_code == 200
        assert c_small.json()["campaign"]["constraints"]["prefer_smaller_creators"] is True

        c_safe = client.post("/api/campaign/chat", json={"campaign_id": cid, "message": "Show me a lower-risk alternative."})
        assert c_safe.status_code == 200
        assert c_safe.json()["campaign"]["constraints"]["objective_mode"] == "lower_risk"

        # Step 11: Approve
        app_res = client.post("/api/campaign/approve", json={"campaign_id": cid})
        assert app_res.status_code == 200
        assert app_res.json()["status"] == "approved"

        # Step 12: Export PDF
        pdf_res = client.get(f"/api/campaign/export?campaign_id={cid}")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content[:4] == b"%PDF"

        # Specialist agent standalone endpoints
        ts = client.post("/api/agents/trend-scout", json={"target_topics": ["College & Education", "Skincare & Beauty"]})
        assert ts.status_code == 200
        assert ts.json()["total_topics_analyzed"] >= 8

        ii = client.post("/api/agents/influencer-intel", json={"limit": 10})
        assert ii.status_code == 200
        assert len(ii.json()["predictions"]) == 10

        au = client.post("/api/agents/campaign-auditor", json={"limit": 10})
        assert au.status_code == 200
        assert au.json()["high_risk_count"] >= 1

        # Invalid budget rejected cleanly
        bad = client.post("/api/optimizer/allocate", json={"budget_inr": 500})
        assert bad.status_code == 422

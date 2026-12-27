"""
Spend It Right — FastAPI Backend Application.

Serves the trained LightGBM+XGBoost Influencer Intel model, Trend Scout
time-series agent, Campaign Auditor Isolation Forest agent, HiGHS MILP budget
optimizer, conversational campaign co-pilot, persistent SQLite/PostgreSQL
campaign storage, PDF report export, and full 4-test ML evaluation reports.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
load_dotenv(ROOT_DIR / ".env")

from backend.app.agents.campaign_auditor import CampaignAuditorAgent
from backend.app.agents.influencer_intel import InfluencerIntelAgent
from backend.app.agents.trend_scout import TrendScoutAgent
from backend.app.database.db import (
    CampaignMessageRecord,
    CampaignRecord,
    PlanVersionRecord,
    get_db,
    init_db,
    utcnow,
)
from backend.app.optimizer.decision_engine import (
    DEFAULT_CONSTRAINTS,
    DEFAULT_WEIGHTS,
    DecisionEngine,
)
from backend.app.schemas.api_schemas import (
    ApproveRequest,
    CampaignAuditorRequest,
    ChatRequest,
    GeneratePlanRequest,
    InfluencerIntelRequest,
    OptimizerAllocateRequest,
    TrendScoutRequest,
    UnderstandRequest,
    UpdatePlanRequest,
)
from backend.app.services.copilot import (
    format_creator_explanation,
    format_replan_summary,
    interpret_chat_instruction,
    maybe_polish_with_llm,
    understand_campaign_brief,
)
from backend.app.services.pdf_export import generate_campaign_pdf

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("spend-it-right")

PROCESSED_FEATURES_PATH = ROOT_DIR / "ml" / "data" / "processed" / "posts_features.csv"
EVAL_REPORT_PATH = ROOT_DIR / "ml" / "artifacts" / "evaluation_report.json"
PREPROC_REPORT_PATH = ROOT_DIR / "ml" / "data" / "processed" / "preprocessing_report.json"
MANIFEST_PATH = ROOT_DIR / "ml" / "data" / "raw" / "dataset_manifest.json"


class AppState:
    posts_df: pd.DataFrame | None = None
    trend_scout: TrendScoutAgent | None = None
    influencer_intel: InfluencerIntelAgent | None = None
    campaign_auditor: CampaignAuditorAgent | None = None
    decision_engine: DecisionEngine | None = None
    eval_report: dict = {}
    preproc_report: dict = {}
    manifest: dict = {}
    ready: bool = False


state = AppState()


def load_ml_services() -> None:
    if state.ready:
        return
    logger.info("Initializing Spend It Right ML models & specialist agents...")
    init_db()
    if not PROCESSED_FEATURES_PATH.exists():
        raise RuntimeError(f"Processed dataset missing at {PROCESSED_FEATURES_PATH}. Run preprocessing and training first.")
    df = pd.read_csv(PROCESSED_FEATURES_PATH)
    state.posts_df = df
    state.trend_scout = TrendScoutAgent(df)
    state.influencer_intel = InfluencerIntelAgent(df)
    state.campaign_auditor = CampaignAuditorAgent(df)
    state.decision_engine = DecisionEngine(
        state.trend_scout, state.influencer_intel, state.campaign_auditor
    )
    if EVAL_REPORT_PATH.exists():
        state.eval_report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    if PREPROC_REPORT_PATH.exists():
        state.preproc_report = json.loads(PREPROC_REPORT_PATH.read_text(encoding="utf-8"))
    if MANIFEST_PATH.exists():
        state.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    state.ready = True
    logger.info(
        "Ready: %d unique posts, %d creators, model=%s",
        len(df),
        df["creator_id"].nunique(),
        state.eval_report.get("model_version", "unknown"),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_ml_services()
    yield


app = FastAPI(
    title="Spend It Right — AI Campaign Co-Pilot API",
    version="1.0.0",
    description=(
        "Production API for EnCode × Live2.ai Industry Challenge 2027. "
        "Combines a real trained LightGBM+XGBoost ensemble (Split CQR 80% intervals & TreeSHAP), "
        "Trend Scout time-series forecasting, Campaign Auditor anomaly detection (Isolation Forest), "
        "and HiGHS MILP budget optimization."
    ),
    lifespan=lifespan,
)

cors_origins = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_ready() -> None:
    if not state.ready:
        load_ml_services()


def _serialize_campaign(rec: CampaignRecord, db: Session) -> dict:
    msgs = (
        db.query(CampaignMessageRecord)
        .filter(CampaignMessageRecord.campaign_id == rec.id)
        .order_by(CampaignMessageRecord.id.asc())
        .all()
    )
    versions = (
        db.query(PlanVersionRecord)
        .filter(PlanVersionRecord.campaign_id == rec.id)
        .order_by(PlanVersionRecord.version_num.desc())
        .all()
    )
    return {
        "id": rec.id,
        "title": rec.title,
        "brief": rec.brief,
        "budget_inr": rec.budget_inr,
        "objective": rec.objective,
        "product_category": rec.product_category,
        "target_audience": rec.target_audience,
        "status": rec.status,
        "parsed_intent": json.loads(rec.parsed_intent_json),
        "constraints": json.loads(rec.constraints_json),
        "weights": json.loads(rec.weights_json),
        "active_plan": json.loads(rec.active_plan_json) if rec.active_plan_json else None,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
        "updated_at": rec.updated_at.isoformat() if rec.updated_at else None,
        "approved_at": rec.approved_at.isoformat() if rec.approved_at else None,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "metadata": json.loads(m.metadata_json) if m.metadata_json else None,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in msgs
        ],
        "versions": [
            {
                "version_num": v.version_num,
                "budget_inr": v.budget_inr,
                "change_reason": v.change_reason,
                "summary": json.loads(v.plan_json).get("summary", {}),
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in versions
        ],
    }


def _recompute_manual_allocation(plan: dict, manual_posts: dict[str, int], budget_inr: int) -> dict:
    """Apply manager's direct post-count overrides cleanly without exceeding budget."""
    new_selected = []
    total_alloc = 0
    total_v = total_lo_v = total_hi_v = 0
    total_e = total_lo_e = total_hi_e = 0

    all_by_id = {c["creator_id"]: c for c in plan.get("selected_creators", [])}
    for cid, count in manual_posts.items():
        if count <= 0:
            continue
        c = all_by_id.get(cid)
        if not c:
            continue
        count = min(3, int(count))
        spend = int(c["sim_price_inr"] * count)
        if total_alloc + spend > budget_inr:
            raise HTTPException(
                status_code=400,
                detail=f"Manual edit exceeds campaign budget (₹{budget_inr:,}). Reduce allocations first.",
            )
        mult_sum = sum(1.0 if k == 0 else (0.90 if k == 1 else 0.82) for k in range(count))
        pv = int(round(c["predicted_views"] * mult_sum))
        lo_v = int(round(c["predicted_views_low_80"] * mult_sum))
        hi_v = int(round(c["predicted_views_high_80"] * mult_sum))
        pe = int(round(c["predicted_engagement"] * mult_sum))
        lo_e = int(round(c["predicted_engagement_low_80"] * mult_sum))
        hi_e = int(round(c["predicted_engagement_high_80"] * mult_sum))
        total_alloc += spend
        total_v += pv
        total_lo_v += lo_v
        total_hi_v += hi_v
        total_e += pe
        total_lo_e += lo_e
        total_hi_e += hi_e
        updated = dict(c)
        updated["posts_allocated"] = count
        updated["allocated_inr"] = spend
        updated["budget_share_pct"] = round((spend / max(budget_inr, 1)) * 100.0, 1)
        updated["expected_total_views"] = pv
        updated["expected_views_low_80"] = lo_v
        updated["expected_views_high_80"] = hi_v
        updated["expected_total_engagement"] = pe
        updated["expected_engagement_low_80"] = lo_e
        updated["expected_engagement_high_80"] = hi_e
        new_selected.append(updated)

    new_plan = dict(plan)
    new_plan["selected_creators"] = new_selected
    new_plan["allocated_inr"] = total_alloc
    new_plan["unallocated_inr"] = budget_inr - total_alloc
    s = dict(plan.get("summary", {}))
    s.update(
        {
            "budget_inr": budget_inr,
            "allocated_inr": total_alloc,
            "unallocated_inr": budget_inr - total_alloc,
            "utilization_pct": round((total_alloc / max(budget_inr, 1)) * 100.0, 1),
            "creators_selected": len(new_selected),
            "total_deliverables_posts": int(sum(x["posts_allocated"] for x in new_selected)),
            "total_predicted_views": total_v,
            "total_views_low_80": total_lo_v,
            "total_views_high_80": total_hi_v,
            "total_predicted_engagement": total_e,
            "total_engagement_low_80": total_lo_e,
            "total_engagement_high_80": total_hi_e,
            "blended_engagement_rate": round(total_e / max(total_v, 1), 5),
            "estimated_cpv_inr": round(total_alloc / max(total_v, 1), 4),
            "estimated_cpm_inr": round((total_alloc / max(total_v, 1)) * 1000.0, 2),
            "estimated_cpe_inr": round(total_alloc / max(total_e, 1), 2),
        }
    )
    new_plan["summary"] = s
    return new_plan


# ---------------------------------------------------------------------------
# Health & Metadata
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check():
    _require_ready()
    return {
        "status": "ok",
        "service": "spend-it-right-api",
        "model_loaded": state.influencer_intel is not None,
        "model_version": state.eval_report.get("model_version"),
        "dataset_posts": int(len(state.posts_df)) if state.posts_df is not None else 0,
        "dataset_creators": int(state.posts_df["creator_id"].nunique()) if state.posts_df is not None else 0,
        "llm_provider": os.getenv("LLM_PROVIDER", "none"),
    }


@app.get("/api/model/info")
def model_info():
    _require_ready()
    return {
        "model_version": state.eval_report.get("model_version"),
        "selected_ensemble": state.eval_report.get("selected_ensemble"),
        "feature_count": state.eval_report.get("feature_count"),
        "leakage_audit": state.eval_report.get("leakage_audit"),
        "top_shap_features_views": state.eval_report.get("top_shap_features_views", []),
        "dataset_manifest": state.manifest,
        "preprocessing_summary": {
            "raw_rows": state.preproc_report.get("raw_rows"),
            "duplicates_removed": state.preproc_report.get("duplicates_removed"),
            "final_unique_posts": state.preproc_report.get("final_unique_posts"),
            "unique_creators": state.preproc_report.get("unique_creators"),
            "date_min": state.preproc_report.get("date_min"),
            "date_max": state.preproc_report.get("date_max"),
            "anonymized": state.preproc_report.get("anonymized"),
            "disclosed_limitations": state.preproc_report.get("disclosed_limitations", []),
        },
        "default_weights": DEFAULT_WEIGHTS,
        "default_constraints": DEFAULT_CONSTRAINTS,
    }


@app.get("/api/model/metrics")
def model_metrics():
    _require_ready()
    return {
        "model_version": state.eval_report.get("model_version"),
        "test_1_temporal_holdout": state.eval_report.get("test_1_temporal_holdout"),
        "test_2_baseline_comparison": state.eval_report.get("test_2_baseline_comparison"),
        "test_3_uncertainty_calibration": state.eval_report.get("test_3_uncertainty_calibration"),
        "test_4_budget_backtest": state.eval_report.get("test_4_budget_backtest"),
    }


@app.get("/api/evaluation/report")
def evaluation_report():
    _require_ready()
    return {
        **state.eval_report,
        "dataset_manifest": state.manifest,
        "preprocessing_report": state.preproc_report,
    }


# ---------------------------------------------------------------------------
# Campaign Lifecycle & Copilot
# ---------------------------------------------------------------------------
@app.post("/api/campaign/understand")
def understand_campaign(req: UnderstandRequest):
    _require_ready()
    return understand_campaign_brief(req.brief)


@app.post("/api/campaign/generate-plan")
def generate_campaign_plan(req: GeneratePlanRequest, db: Session = Depends(get_db)):
    _require_ready()
    parsed = understand_campaign_brief(req.brief)
    budget = int(req.budget_inr) if req.budget_inr else int(parsed["budget_inr"])

    weights = dict(DEFAULT_WEIGHTS)
    if req.weights:
        weights.update(req.weights)

    constraints = dict(DEFAULT_CONSTRAINTS)
    constraints["objective_mode"] = parsed["objective_mode"]
    constraints["prefer_smaller_creators"] = parsed["prefer_smaller_creators"]
    constraints["exclude_flagged_anomalies"] = parsed["exclude_flagged_anomalies"]
    if req.constraints:
        constraints.update(req.constraints)

    assert state.decision_engine is not None
    plan = state.decision_engine.generate_plan(
        budget_inr=budget,
        target_topics=parsed["target_topics"],
        campaign_text=req.brief,
        weights=weights,
        constraints=constraints,
    )

    cid = f"CMP-{uuid.uuid4().hex[:8].upper()}"
    rec = CampaignRecord(
        id=cid,
        title=parsed["title"],
        brief=req.brief.strip(),
        budget_inr=budget,
        objective=parsed["objective"],
        product_category=parsed["product_category"],
        target_audience=parsed["target_audience"],
        status="draft",
        parsed_intent_json=json.dumps(parsed),
        constraints_json=json.dumps(constraints),
        weights_json=json.dumps(weights),
        active_plan_json=json.dumps(plan),
    )
    db.add(rec)
    db.add(
        PlanVersionRecord(
            campaign_id=cid,
            version_num=1,
            budget_inr=budget,
            change_reason="Initial AI-generated campaign plan",
            plan_json=json.dumps(plan),
        )
    )
    s = plan["summary"]
    intro = (
        f"I analyzed your brief and built a **₹{budget:,}** spending plan using all three specialist agents.\n\n"
        f"- **Product / Audience**: {parsed['product_category']} · {parsed['target_audience']}\n"
        f"- **Recommended Niches**: {', '.join(parsed['target_topics'])}\n"
        f"- **Allocation**: **₹{s['allocated_inr']:,}** across **{s['creators_selected']} creators** ({s['total_deliverables_posts']} posts; ₹{s['unallocated_inr']:,} unallocated)\n"
        f"- **Expected Impact**: **{s['total_predicted_views']:,} views** (80% CQR range: {s['total_views_low_80']:,}–{s['total_views_high_80']:,}) and **{s['total_predicted_engagement']:,} engagements**\n"
        f"- **Efficiency**: **₹{s['estimated_cpm_inr']:.0f} CPM** · **₹{s['estimated_cpe_inr']:.2f} CPE**\n\n"
        "You can ask *\"Why not this creator?\"*, *\"Cut the budget to ₹6,00,000\"*, "
        "*\"Increase focus on smaller creators\"*, or *\"Remove creators with suspicious engagement\"*."
    )
    db.add(CampaignMessageRecord(campaign_id=cid, role="user", content=req.brief.strip()))
    db.add(
        CampaignMessageRecord(
            campaign_id=cid,
            role="assistant",
            content=intro,
            metadata_json=json.dumps({"action_type": "initial_plan", "version_num": 1}),
        )
    )
    db.commit()
    db.refresh(rec)
    return _serialize_campaign(rec, db)


@app.get("/api/campaigns")
def list_campaigns(db: Session = Depends(get_db)):
    _require_ready()
    recs = db.query(CampaignRecord).order_by(CampaignRecord.updated_at.desc()).limit(25).all()
    return [
        {
            "id": r.id,
            "title": r.title,
            "brief": r.brief,
            "budget_inr": r.budget_inr,
            "objective": r.objective,
            "status": r.status,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            "summary": json.loads(r.active_plan_json).get("summary", {}) if r.active_plan_json else {},
        }
        for r in recs
    ]


@app.get("/api/campaigns/{campaign_id}")
def get_campaign(campaign_id: str, db: Session = Depends(get_db)):
    _require_ready()
    rec = db.query(CampaignRecord).filter(CampaignRecord.id == campaign_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Campaign not found")
    return _serialize_campaign(rec, db)


@app.post("/api/campaign/update-plan")
def update_campaign_plan(req: UpdatePlanRequest, db: Session = Depends(get_db)):
    _require_ready()
    rec = db.query(CampaignRecord).filter(CampaignRecord.id == req.campaign_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Campaign not found")

    parsed = json.loads(rec.parsed_intent_json)
    constraints = json.loads(rec.constraints_json)
    weights = json.loads(rec.weights_json)
    old_plan = json.loads(rec.active_plan_json) if rec.active_plan_json else {}

    new_budget = int(req.budget_inr) if req.budget_inr else int(rec.budget_inr)
    if req.constraints:
        constraints.update(req.constraints)
    if req.weights:
        weights.update(req.weights)

    if req.manual_creator_posts is not None and old_plan:
        new_plan = _recompute_manual_allocation(old_plan, req.manual_creator_posts, new_budget)
    else:
        assert state.decision_engine is not None
        new_plan = state.decision_engine.generate_plan(
            budget_inr=new_budget,
            target_topics=parsed["target_topics"],
            campaign_text=rec.brief,
            weights=weights,
            constraints=constraints,
        )

    rec.budget_inr = new_budget
    rec.constraints_json = json.dumps(constraints)
    rec.weights_json = json.dumps(weights)
    rec.active_plan_json = json.dumps(new_plan)
    if rec.status == "approved":
        rec.status = "reviewed"
        rec.approved_at = None

    last_ver = (
        db.query(PlanVersionRecord)
        .filter(PlanVersionRecord.campaign_id == rec.id)
        .order_by(PlanVersionRecord.version_num.desc())
        .first()
    )
    next_ver = (last_ver.version_num + 1) if last_ver else 1
    db.add(
        PlanVersionRecord(
            campaign_id=rec.id,
            version_num=next_ver,
            budget_inr=new_budget,
            change_reason=req.change_reason or "Plan updated",
            plan_json=json.dumps(new_plan),
        )
    )
    db.commit()
    db.refresh(rec)
    return _serialize_campaign(rec, db)


@app.post("/api/campaign/chat")
def chat_with_copilot(req: ChatRequest, db: Session = Depends(get_db)):
    _require_ready()
    rec = db.query(CampaignRecord).filter(CampaignRecord.id == req.campaign_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Campaign not found")

    parsed = json.loads(rec.parsed_intent_json)
    constraints = json.loads(rec.constraints_json)
    weights = json.loads(rec.weights_json)
    old_plan = json.loads(rec.active_plan_json) if rec.active_plan_json else {}

    action = interpret_chat_instruction(req.message, rec.budget_inr, constraints, old_plan)
    db.add(CampaignMessageRecord(campaign_id=rec.id, role="user", content=req.message.strip()))

    reply_text = ""
    meta = {"action_type": action["action_type"]}

    if action["action_type"] == "replan":
        assert state.decision_engine is not None
        new_budget = int(action["new_budget_inr"])
        new_constraints = action["updated_constraints"]
        new_plan = state.decision_engine.generate_plan(
            budget_inr=new_budget,
            target_topics=parsed["target_topics"],
            campaign_text=rec.brief,
            weights=weights,
            constraints=new_constraints,
        )
        rec.budget_inr = new_budget
        rec.constraints_json = json.dumps(new_constraints)
        rec.active_plan_json = json.dumps(new_plan)
        if rec.status == "approved":
            rec.status = "reviewed"
            rec.approved_at = None

        last_ver = (
            db.query(PlanVersionRecord)
            .filter(PlanVersionRecord.campaign_id == rec.id)
            .order_by(PlanVersionRecord.version_num.desc())
            .first()
        )
        next_ver = (last_ver.version_num + 1) if last_ver else 1
        db.add(
            PlanVersionRecord(
                campaign_id=rec.id,
                version_num=next_ver,
                budget_inr=new_budget,
                change_reason=action["change_reason"],
                plan_json=json.dumps(new_plan),
            )
        )
        reply_text = format_replan_summary(old_plan, new_plan, action["change_reason"])
        meta["version_num"] = next_ver
        meta["budget_inr"] = new_budget
    elif action["action_type"] == "explain_creator" and action["target_creator_id"]:
        reply_text = format_creator_explanation(action["target_creator_id"], old_plan)
        meta["creator_id"] = action["target_creator_id"]
    else:
        s = old_plan.get("summary", {})
        why = old_plan.get("why_this_plan", {})
        opps = "\n".join(f"- {x}" for x in why.get("strongest_opportunities", [])[:3])
        risks = "\n".join(f"- {x}" for x in why.get("main_risks", [])[:2])
        reply_text = (
            f"Your current plan allocates **₹{s.get('allocated_inr', 0):,}** of **₹{s.get('budget_inr', 0):,}** "
            f"across **{s.get('creators_selected', 0)} creators**.\n\n**Key opportunities:**\n{opps}\n\n"
            f"**Key risks:**\n{risks}\n\n"
            "Try asking: *\"Cut the budget to ₹6,00,000\"*, *\"Why not this creator?\"*, "
            "*\"Increase our focus on smaller creators\"*, or *\"Show me a lower-risk alternative\"*."
        )

    reply_text = maybe_polish_with_llm(reply_text, req.message)
    db.add(
        CampaignMessageRecord(
            campaign_id=rec.id,
            role="assistant",
            content=reply_text,
            metadata_json=json.dumps(meta),
        )
    )
    db.commit()
    db.refresh(rec)
    return {
        "reply": reply_text,
        "action": meta,
        "campaign": _serialize_campaign(rec, db),
    }


@app.post("/api/campaign/approve")
def approve_campaign(req: ApproveRequest, db: Session = Depends(get_db)):
    _require_ready()
    rec = db.query(CampaignRecord).filter(CampaignRecord.id == req.campaign_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Campaign not found")
    rec.status = "approved"
    rec.approved_at = utcnow()
    db.add(
        CampaignMessageRecord(
            campaign_id=rec.id,
            role="assistant",
            content=(
                f"**Campaign plan approved** ({rec.id}) for **₹{rec.budget_inr:,}**. "
                "You can now export the PDF briefing. No real payments or creator outreach have been executed."
            ),
            metadata_json=json.dumps({"action_type": "approved"}),
        )
    )
    db.commit()
    db.refresh(rec)
    return _serialize_campaign(rec, db)


@app.get("/api/campaign/export")
def export_campaign_pdf(campaign_id: str = Query(...), db: Session = Depends(get_db)):
    _require_ready()
    rec = db.query(CampaignRecord).filter(CampaignRecord.id == campaign_id).first()
    if not rec or not rec.active_plan_json:
        raise HTTPException(status_code=404, detail="Campaign plan not found")
    plan = json.loads(rec.active_plan_json)
    campaign_dict = {
        "id": rec.id,
        "title": rec.title,
        "brief": rec.brief,
        "objective": rec.objective,
        "status": rec.status,
    }
    pdf_bytes = generate_campaign_pdf(campaign_dict, plan)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="spend-it-right-{rec.id.lower()}.pdf"'},
    )


# ---------------------------------------------------------------------------
# Specialist Agent Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/agents/trend-scout")
def run_trend_scout(req: TrendScoutRequest):
    _require_ready()
    assert state.trend_scout is not None
    return state.trend_scout.analyze(target_topics=req.target_topics, campaign_text=req.campaign_text or "")


@app.post("/api/agents/influencer-intel")
def run_influencer_intel(req: InfluencerIntelRequest):
    _require_ready()
    assert state.influencer_intel is not None
    if req.creator_id:
        pred = state.influencer_intel.get_creator_prediction(req.creator_id.upper())
        if not pred:
            raise HTTPException(status_code=404, detail="Creator not found")
        return pred
    preds = state.influencer_intel.predict_all_creators(min_posts=req.min_posts)
    preds_sorted = sorted(preds, key=lambda x: x["predicted_views"], reverse=True)[: req.limit]
    return {
        "agent": "Influencer Intel",
        "model_version": state.eval_report.get("model_version"),
        "count_returned": len(preds_sorted),
        "total_eligible_creators": len(preds),
        "predictions": preds_sorted,
    }


@app.post("/api/agents/campaign-auditor")
def run_campaign_auditor(req: CampaignAuditorRequest):
    _require_ready()
    assert state.campaign_auditor is not None
    assert state.influencer_intel is not None
    if req.creator_id:
        return state.campaign_auditor.audit_creator(
            req.creator_id.upper(),
            target_topics=req.target_topics,
            require_brand_safe=req.require_brand_safe,
        )
    preds = state.influencer_intel.predict_all_creators(min_posts=3)
    audits = []
    for p in preds:
        a = state.campaign_auditor.audit_creator(
            p["creator_id"], target_topics=req.target_topics, require_brand_safe=req.require_brand_safe
        )
        audits.append(
            {
                **a,
                "primary_topic": p["primary_topic"],
                "sim_tier": p["sim_tier"],
                "predicted_views": p["predicted_views"],
            }
        )
    audits.sort(key=lambda x: (x["is_blocked_by_auditor"], x["severity_index"], x["predicted_views"]), reverse=True)
    return {
        "agent": "Campaign Auditor",
        "method": "Isolation Forest + statistical anomaly & brand-safety rules",
        "ethical_note": "Anomaly flags indicate signals warranting editorial review — never proof of fraud.",
        "total_audited": len(audits),
        "high_risk_count": sum(1 for a in audits if a["trust_assessment"] == "High Risk"),
        "review_suggested_count": sum(1 for a in audits if a["trust_assessment"] == "Review Suggested"),
        "reliable_count": sum(1 for a in audits if a["trust_assessment"] == "Reliable"),
        "audits": audits[: req.limit],
    }


@app.post("/api/optimizer/allocate")
def optimizer_allocate(req: OptimizerAllocateRequest):
    _require_ready()
    assert state.decision_engine is not None
    return state.decision_engine.generate_plan(
        budget_inr=req.budget_inr,
        target_topics=req.target_topics,
        campaign_text=req.campaign_text or "",
        weights=req.weights,
        constraints=req.constraints,
    )


# ---------------------------------------------------------------------------
# Anonymized Creator Catalog
# ---------------------------------------------------------------------------
@app.get("/api/creators")
def list_creators(
    topic: Optional[str] = None,
    tier: Optional[str] = None,
    search: Optional[str] = None,
    min_posts: int = Query(default=2, ge=1, le=30),
    limit: int = Query(default=60, ge=1, le=200),
):
    _require_ready()
    assert state.influencer_intel is not None
    assert state.campaign_auditor is not None
    preds = state.influencer_intel.predict_all_creators(min_posts=min_posts)
    out = []
    for p in preds:
        if topic and p["primary_topic"].lower() != topic.lower():
            continue
        if tier and p["sim_tier"].lower() != tier.lower():
            continue
        if search and search.lower() not in p["creator_id"].lower() and search.lower() not in p["primary_topic"].lower():
            continue
        a = state.campaign_auditor.audit_creator(p["creator_id"])
        out.append({**p, "audit": a})
    out.sort(key=lambda x: x["predicted_views"], reverse=True)
    return {
        "total_matched": len(out),
        "creators": out[:limit],
        "anonymized_notice": "All creator IDs (CR-XXXX) are anonymized. Tiers and INR fees are simulated assumptions.",
    }


@app.get("/api/creators/{creator_id}")
def get_creator_detail(creator_id: str):
    _require_ready()
    assert state.influencer_intel is not None
    assert state.campaign_auditor is not None
    pred = state.influencer_intel.get_creator_prediction(creator_id.upper())
    if not pred:
        raise HTTPException(status_code=404, detail="Creator not found")
    audit = state.campaign_auditor.audit_creator(creator_id.upper())
    return {**pred, "audit": audit}

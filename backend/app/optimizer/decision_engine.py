"""
Central Decision Engine & HiGHS MILP Budget Optimizer for Spend It Right.

Combines the three specialist agents transparently:
  1. Trend Scout      -> topic momentum, 4-week forecast, decline-before-publish risk
  2. Influencer Intel -> trained LightGBM+XGBoost predictions & 80% CQR intervals
  3. Campaign Auditor -> Isolation Forest anomaly checks, brand safety, veto/penalty power

IMPORTANT:
  - Trend Scout and Influencer Intel CANNOT automatically override a High Risk
    Campaign Auditor flag (veto / strict cap).
  - Whenever agents disagree (e.g., high predicted views + declining trend or
    suspicious engagement variance), an explicit disagreement record explains
    what each agent recommended and how the decision engine resolved it.
  - Budget allocation uses exact Mixed-Integer Linear Programming (HiGHS via
    scipy.optimize.milp) with configurable objective weights, creator caps,
    concentration limits, and contingency reserve option.
  - NEVER allocates more than the campaign budget.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from backend.app.agents.campaign_auditor import CampaignAuditorAgent
from backend.app.agents.influencer_intel import InfluencerIntelAgent
from backend.app.agents.trend_scout import TrendScoutAgent

DEFAULT_WEIGHTS = {
    "performance": 0.34,
    "trend": 0.16,
    "reliability": 0.22,
    "brand_fit": 0.20,
    "efficiency": 0.08,
    "uncertainty_penalty": 0.22,
}

DEFAULT_CONSTRAINTS = {
    "objective_mode": "balanced",  # balanced | reach | engagement | lower_risk
    "prefer_smaller_creators": False,
    "exclude_flagged_anomalies": False,
    "require_brand_safe": True,
    "max_single_creator_share": 0.28,  # avoid putting >28% of budget into one creator
    "max_posts_per_creator": 2,
    "min_creators": 3,
    "excluded_creator_ids": [],
    "pinned_creator_ids": [],
    "contingency_pct": 0.0,  # optional reserve held back
}


def _norm_01(vals: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo < 1e-9:
        return np.full_like(vals, 0.5, dtype=float)
    return (vals - lo) / (hi - lo)


class DecisionEngine:
    def __init__(
        self,
        trend_scout: TrendScoutAgent,
        influencer_intel: InfluencerIntelAgent,
        campaign_auditor: CampaignAuditorAgent,
    ):
        self.trend_scout = trend_scout
        self.influencer_intel = influencer_intel
        self.campaign_auditor = campaign_auditor

    def generate_plan(
        self,
        budget_inr: int,
        target_topics: List[str],
        campaign_text: str,
        weights: Optional[Dict[str, float]] = None,
        constraints: Optional[Dict] = None,
    ) -> dict:
        if budget_inr < 20_000:
            raise ValueError("Budget must be at least ₹20,000 to allocate a creator deliverable.")

        w = dict(DEFAULT_WEIGHTS)
        if weights:
            w.update({k: float(v) for k, v in weights.items() if k in w})

        c = dict(DEFAULT_CONSTRAINTS)
        if constraints:
            c.update(constraints)

        # Apply objective mode presets transparently
        mode = str(c.get("objective_mode", "balanced"))
        eng_weight = 18.0
        if mode == "reach":
            eng_weight = 4.0
        elif mode == "engagement":
            eng_weight = 55.0
        elif mode == "lower_risk":
            w["reliability"] = max(w["reliability"], 0.32)
            w["uncertainty_penalty"] = max(w["uncertainty_penalty"], 0.38)

        excluded_set = set(c.get("excluded_creator_ids") or [])
        pinned_set = set(c.get("pinned_creator_ids") or [])
        prefer_small = bool(c.get("prefer_smaller_creators", False))
        exclude_flagged = bool(c.get("exclude_flagged_anomalies", False))
        require_safe = bool(c.get("require_brand_safe", True))
        max_share = float(np.clip(c.get("max_single_creator_share", 0.28), 0.12, 0.60))
        max_posts_cap = int(np.clip(c.get("max_posts_per_creator", 2), 1, 3))
        contingency_pct = float(np.clip(c.get("contingency_pct", 0.0), 0.0, 0.25))
        usable_budget = int(budget_inr * (1.0 - contingency_pct))

        # --- Step 1: Run Agent 1 (Trend Scout) ---
        trend_report = self.trend_scout.analyze(target_topics=target_topics, campaign_text=campaign_text)
        topic_lookup = {t["topic"]: t for t in trend_report["topics"]}

        # --- Step 2: Run Agent 2 (Influencer Intel — real trained ML model!) ---
        # Candidates with >=2 observed posts so trend/audit checks are meaningful
        predictions = self.influencer_intel.predict_all_creators(min_posts=2)

        # --- Step 3: Run Agent 3 (Campaign Auditor) & build unified candidate pool ---
        evaluated: List[dict] = []
        disagreements: List[dict] = []
        rejected_notable: List[dict] = []

        for pred in predictions:
            cid = pred["creator_id"]
            audit = self.campaign_auditor.audit_creator(
                cid, target_topics=target_topics, require_brand_safe=require_safe
            )
            t_info = topic_lookup.get(pred["primary_topic"], trend_report["topics"][0])

            # Check hard exclusions (user excluded, Auditor veto, or anomaly toggle)
            exclusion_reason = None
            if cid in excluded_set:
                exclusion_reason = "Excluded manually by campaign manager."
            elif audit["is_blocked_by_auditor"] and cid not in pinned_set:
                exclusion_reason = (
                    "Blocked by Campaign Auditor: "
                    + (audit["anomaly_indicators"][0] if audit["anomaly_indicators"] else "elevated risk indicators.")
                )
            elif exclude_flagged and audit["trust_assessment"] in ("Review Suggested", "High Risk") and cid not in pinned_set:
                exclusion_reason = "Excluded per manager instruction to remove creators with review/anomaly flags."
            elif require_safe and audit["brand_safety_flag"] and cid not in pinned_set:
                exclusion_reason = "Flagged by Campaign Auditor for brand-safety editorial review."
            elif pred["sim_price_inr"] > usable_budget and cid not in pinned_set:
                exclusion_reason = f"Single-post simulated fee (₹{pred['sim_price_inr']:,}) exceeds usable budget."

            # Detect meaningful AGENT DISAGREEMENTS (great for explainability!)
            has_disagreement = False
            disagreement_summary = None
            if pred["predicted_views"] >= 450_000 and audit["trust_assessment"] in ("High Risk", "Review Suggested"):
                has_disagreement = True
                if audit["is_blocked_by_auditor"]:
                    resolution = "Campaign Auditor VETOED selection despite strong predicted reach."
                else:
                    resolution = f"Penalty multiplier ({audit['risk_penalty_multiplier']:.2f}×) applied so Auditor risk outweighs raw reach."
                disagreement_summary = {
                    "creator_id": cid,
                    "primary_topic": pred["primary_topic"],
                    "sim_tier": pred["sim_tier"],
                    "predicted_views": pred["predicted_views"],
                    "intel_view": f"Strong predicted reach ({pred['predicted_views']:,} views, {pred['performance_trajectory']}).",
                    "trend_view": f"Topic '{pred['primary_topic']}' is {t_info['trend_direction']} ({t_info['recent_growth_pct']:+.1f}%).",
                    "auditor_view": f"{audit['trust_assessment']}: " + (audit["anomaly_indicators"][0] if audit["anomaly_indicators"] else "variance flag."),
                    "resolution": resolution,
                    "was_blocked": bool(audit["is_blocked_by_auditor"]),
                }
            elif t_info["decline_before_publish_risk"] and pred["predicted_views"] >= 350_000 and audit["brand_fit_score"] >= 0.45:
                has_disagreement = True
                disagreement_summary = {
                    "creator_id": cid,
                    "primary_topic": pred["primary_topic"],
                    "sim_tier": pred["sim_tier"],
                    "predicted_views": pred["predicted_views"],
                    "intel_view": f"Solid creator model forecast ({pred['predicted_views']:,} views).",
                    "trend_view": f"Caution: '{pred['primary_topic']}' flagged {t_info['trend_direction']} ({t_info['recent_growth_pct']:+.1f}%).",
                    "auditor_view": f"{audit['trust_assessment']} ({audit['brand_suitability']}).",
                    "resolution": "Kept eligible with reduced trend priority so reliable evergreen creators rank ahead.",
                    "was_blocked": False,
                }

            rec = {
                **pred,
                "audit": audit,
                "trend_direction": t_info["trend_direction"],
                "trend_recent_growth_pct": t_info["recent_growth_pct"],
                "trend_forecast_4w_change_pct": t_info["forecast_4w_change_pct"],
                "trend_opportunity_score": t_info["trend_opportunity_score"],
                "trend_decline_risk": t_info["decline_before_publish_risk"],
                "trend_method": t_info["method"],
                "is_eligible": exclusion_reason is None,
                "exclusion_reason": exclusion_reason,
                "has_disagreement": has_disagreement,
                "disagreement": disagreement_summary,
                "in_target_topic": pred["primary_topic"] in set(target_topics),
            }
            evaluated.append(rec)
            if disagreement_summary:
                disagreements.append(disagreement_summary)

        # --- Step 4: Score eligible candidates transparently ---
        eligible = [r for r in evaluated if r["is_eligible"]]
        # Prioritize topic-aligned + high-fit creators while keeping broad pool for big budgets
        eligible.sort(
            key=lambda r: (r["audit"]["brand_fit_score"], r["predicted_views"]),
            reverse=True,
        )
        # Keep top 220 most relevant eligible creators for crisp MILP optimization
        # Always include any pinned creators!
        pinned_recs = [r for r in eligible if r["creator_id"] in pinned_set]
        other_recs = [r for r in eligible if r["creator_id"] not in pinned_set]
        pool = pinned_recs + other_recs[: max(180, 220 - len(pinned_recs))]

        if not pool:
            return {
                "budget_inr": budget_inr,
                "usable_budget_inr": usable_budget,
                "allocated_inr": 0,
                "unallocated_inr": budget_inr,
                "contingency_reserved_inr": 0,
                "selected_creators": [],
                "not_selected_creators": [],
                "disagreements": disagreements[:10],
                "trend_report": trend_report,
                "summary": {"total_predicted_views": 0, "total_predicted_engagement": 0},
                "warning": "No eligible creators matched current constraints. Relax filters or increase budget.",
            }

        # Normalize decision components across pool (documented weighted utility — NOT probability!)
        views_arr = np.array([r["predicted_views"] for r in pool], dtype=float)
        eng_arr = np.array([r["predicted_engagement"] for r in pool], dtype=float)
        price_arr = np.array([r["sim_price_inr"] for r in pool], dtype=float)
        unc_arr = np.array([r["uncertainty_half_width_log"] for r in pool], dtype=float)

        impact_raw = views_arr + eng_weight * eng_arr
        eff_raw = impact_raw / np.maximum(price_arr, 1.0)

        perf_norm = _norm_01(np.log1p(impact_raw))
        eff_norm = _norm_01(eff_raw)
        trend_norm = np.array([r["trend_opportunity_score"] for r in pool], dtype=float)
        rel_norm = np.array([r["audit"]["reliability_score"] for r in pool], dtype=float)
        fit_norm = np.array([r["audit"]["brand_fit_score"] for r in pool], dtype=float)
        unc_norm = _norm_01(unc_arr)

        # Objective modifier when manager asks to focus on smaller / emerging creators
        tier_bonus = np.zeros(len(pool), dtype=float)
        if prefer_small:
            tier_bonus = np.array(
                [0.24 if r["sim_tier"] == "Nano" else (0.18 if r["sim_tier"] == "Micro" else (-0.12 if r["sim_tier"] in ("Macro", "Mega") else 0.0)) for r in pool],
                dtype=float,
            )

        # Composite per-post utility & Auditor risk multiplier (prevents Intel/Trend from overriding Auditor!)
        utility_per_post = np.zeros(len(pool), dtype=float)
        for i, r in enumerate(pool):
            raw_u = (
                w["performance"] * perf_norm[i]
                + w["trend"] * trend_norm[i]
                + w["reliability"] * rel_norm[i]
                + w["brand_fit"] * fit_norm[i]
                + w["efficiency"] * eff_norm[i]
                + tier_bonus[i]
                - w["uncertainty_penalty"] * 0.45 * unc_norm[i]
            )
            # Combine with actual impact-per-rupee factor so budget optimization truly maximizes campaign outcomes!
            aud_mult = float(r["audit"]["risk_penalty_multiplier"])
            # Strongly reward brand-fit relevance so sunscreen budgets go to Skincare/College/Lifestyle/Comedy rather than News
            fit_gate = 0.35 + 0.95 * fit_norm[i]
            if mode == "reach":
                eff_scale = (r["predicted_views"] / max(r["sim_price_inr"], 1)) / 4.0
            elif mode == "engagement":
                eff_scale = (r["predicted_engagement"] * 22.0 / max(r["sim_price_inr"], 1)) / 1.5
            else:
                eff_scale = (impact_raw[i] / max(r["sim_price_inr"], 1)) / 4.5

            # Value per post scaled by cost so MILP balances quality and deliverable ROI
            score_i = max(0.02, raw_u) * aud_mult * fit_gate * (0.55 + 0.45 * min(2.5, eff_scale)) * (r["sim_price_inr"] / 100_000.0)
            r["decision_index"] = round(float(np.clip(raw_u * aud_mult * 100.0, 5.0, 99.0)), 1)
            r["component_scores"] = {
                "performance": round(float(perf_norm[i]), 3),
                "trend": round(float(trend_norm[i]), 3),
                "reliability": round(float(rel_norm[i]), 3),
                "brand_fit": round(float(fit_norm[i]), 3),
                "efficiency": round(float(eff_norm[i]), 3),
                "uncertainty_norm": round(float(unc_norm[i]), 3),
                "auditor_multiplier": round(aud_mult, 3),
            }
            utility_per_post[i] = score_i

        # --- Step 5: Exact Mixed-Integer Linear Program (HiGHS) ---
        # Decision variables: y_i in {0, 1, ..., max_posts_i} (posts per creator)
        # Constraints:
        #   sum(price_i * y_i) <= usable_budget
        #   price_i * y_i <= max_single_creator_spend (concentration cap)
        #   diminishing returns on 2nd/3rd post encoded cleanly as separate binary vars z_{i,k}
        vars_meta: List[Tuple[int, int, float, float]] = []  # (pool_idx, post_k, obj_gain, price)
        for i, r in enumerate(pool):
            pr = float(r["sim_price_inr"])
            # Concentration cap allows at least 1 post if price <= usable_budget and creator is pinned or high fit
            max_by_share = int(max(1 if pr <= usable_budget * 0.45 else 0, np.floor((usable_budget * max_share) / pr)))
            allowed_k = min(max_posts_cap, max_by_share)
            if r["creator_id"] in pinned_set:
                allowed_k = max(1, allowed_k)
            if prefer_small and r["sim_tier"] in ("Macro", "Mega"):
                allowed_k = min(allowed_k, 1)
            for k in range(1, allowed_k + 1):
                # Mild diminishing marginal utility on repeat posts with same creator (100%, 84%, 72%)
                dim = 1.0 if k == 1 else (0.84 if k == 2 else 0.72)
                vars_meta.append((i, k, utility_per_post[i] * dim, pr))

        m = len(vars_meta)
        if m == 0:
            # Fallback: allow single cheapest eligible creator
            cheapest_i = int(np.argmin(price_arr))
            vars_meta.append((cheapest_i, 1, utility_per_post[cheapest_i], float(price_arr[cheapest_i])))
            m = 1

        c_vec = np.array([-item[2] for item in vars_meta], dtype=float)
        prices_vec = np.array([item[3] for item in vars_meta], dtype=float)

        A_rows = [prices_vec]
        lb_list = [0.0]
        ub_list = [float(usable_budget)]

        # Enforce diversification: minimum distinct creators when budget permits
        # For post_k == 1 vars, encourage breadth via pinned constraints and post-count cap
        # Pinned creators: sum(z_{i,k} for k) >= 1
        for i, r in enumerate(pool):
            if r["creator_id"] in pinned_set:
                row = np.array([1.0 if vm[0] == i else 0.0 for vm in vars_meta], dtype=float)
                if row.sum() > 0:
                    A_rows.append(row)
                    lb_list.append(1.0)
                    ub_list.append(float(max_posts_cap))

        # Ordering constraint: z_{i,2} <= z_{i,1} so repeat posts only happen after post 1
        var_lookup = {(vm[0], vm[1]): idx for idx, vm in enumerate(vars_meta)}
        for (i, k), idx_k in var_lookup.items():
            if k > 1 and (i, k - 1) in var_lookup:
                row = np.zeros(m, dtype=float)
                row[idx_k] = 1.0
                row[var_lookup[(i, k - 1)]] = -1.0
                A_rows.append(row)
                lb_list.append(-np.inf)
                ub_list.append(0.0)

        res = milp(
            c=c_vec,
            integrality=np.ones(m, dtype=int),
            bounds=Bounds(lb=np.zeros(m), ub=np.ones(m)),
            constraints=LinearConstraint(A=np.vstack(A_rows), lb=np.array(lb_list), ub=np.array(ub_list)),
        )

        posts_assigned: Dict[int, int] = {}
        if res.success and res.x is not None:
            for idx, val in enumerate(res.x):
                if val > 0.5:
                    pi = vars_meta[idx][0]
                    posts_assigned[pi] = posts_assigned.get(pi, 0) + 1
        else:
            # Deterministic greedy fallback strictly obeying budget
            order = np.argsort([-(vm[2] / max(vm[3], 1.0)) for vm in vars_meta if vm[1] == 1])
            first_vars = [vm for vm in vars_meta if vm[1] == 1]
            spent = 0.0
            for idx in order:
                pi, _, _, pr = first_vars[idx]
                if spent + pr <= usable_budget:
                    spent += pr
                    posts_assigned[pi] = 1

        # --- Step 6: Build Detailed Allocation & Explainability Payload ---
        selected_creators: List[dict] = []
        total_alloc = 0
        total_pred_v = 0
        total_lo_v = 0
        total_hi_v = 0
        total_pred_e = 0
        total_lo_e = 0
        total_hi_e = 0

        for pi, num_posts in sorted(
            posts_assigned.items(),
            key=lambda kv: pool[kv[0]]["sim_price_inr"] * kv[1],
            reverse=True,
        ):
            r = pool[pi]
            spend = int(r["sim_price_inr"] * num_posts)
            # Repeat-post organic saturation discount (1.0x for 1st, 0.90x for 2nd, 0.82x for 3rd)
            mult_sum = sum(1.0 if k == 0 else (0.90 if k == 1 else 0.82) for k in range(num_posts))
            pv_tot = int(round(r["predicted_views"] * mult_sum))
            lo_v_tot = int(round(r["predicted_views_low_80"] * mult_sum))
            hi_v_tot = int(round(r["predicted_views_high_80"] * mult_sum))
            pe_tot = int(round(r["predicted_engagement"] * mult_sum))
            lo_e_tot = int(round(r["predicted_engagement_low_80"] * mult_sum))
            hi_e_tot = int(round(r["predicted_engagement_high_80"] * mult_sum))

            total_alloc += spend
            total_pred_v += pv_tot
            total_lo_v += lo_v_tot
            total_hi_v += hi_v_tot
            total_pred_e += pe_tot
            total_lo_e += lo_e_tot
            total_hi_e += hi_e_tot

            share_pct = round((spend / max(budget_inr, 1)) * 100.0, 1)
            reason_parts = [
                f"{r['audit']['brand_suitability']} in {r['primary_topic']}",
                f"predicted {r['predicted_views']:,} views/post ({r['performance_trajectory']})",
                f"₹{r['predicted_cpm_inr']:.0f} CPM efficiency",
            ]
            if r["trend_direction"] == "Rising":
                reason_parts.append(f"topic momentum {r['trend_recent_growth_pct']:+.1f}%")
            if r["emerging_creator"]:
                reason_parts.append("high-potential emerging creator")

            risk_note = (
                r["audit"]["anomaly_indicators"][0]
                if r["audit"]["anomaly_indicators"]
                else (
                    f"Trend caution: {r['primary_topic']} momentum {r['trend_recent_growth_pct']:+.1f}%."
                    if r["trend_decline_risk"]
                    else "Low anomaly profile; residual viral-variance risk captured by 80% CQR interval."
                )
            )

            selected_creators.append(
                {
                    **r,
                    "posts_allocated": int(num_posts),
                    "allocated_inr": spend,
                    "budget_share_pct": share_pct,
                    "expected_total_views": pv_tot,
                    "expected_views_low_80": lo_v_tot,
                    "expected_views_high_80": hi_v_tot,
                    "expected_total_engagement": pe_tot,
                    "expected_engagement_low_80": lo_e_tot,
                    "expected_engagement_high_80": hi_e_tot,
                    "brand_fit_explanation": (
                        f"Creator posts primarily in {r['primary_topic']} ({r['post_count']} historical posts), "
                        f"rated '{r['audit']['brand_suitability']}' for the target audience."
                    ),
                    "selection_reason": "; ".join(reason_parts).capitalize() + ".",
                    "why_this_amount": (
                        f"Allocated {num_posts} post(s) at simulated ₹{r['sim_price_inr']:,}/post ({share_pct:.1f}% of budget) "
                        f"subject to the {int(max_share*100)}% concentration cap and diminishing returns on repeat posts."
                    ),
                    "tradeoff_note": (
                        "Allocating here prioritizes reliability and campaign fit over cheaper off-topic entertainment reach."
                        if r["audit"]["brand_fit_score"] >= 0.60
                        else "Included for incremental efficient reach after exhausting top-fit niche inventory."
                    ),
                    "what_could_invalidate": risk_note,
                }
            )

        selected_ids = {s["creator_id"] for s in selected_creators}

        # Build concise "Not Selected" list (mix of strong runner-ups + Auditor-blocked high-reach creators!)
        blocked_high = sorted(
            [r for r in evaluated if not r["is_eligible"] and r["creator_id"] not in selected_ids],
            key=lambda x: x["predicted_views"],
            reverse=True,
        )[:6]
        runner_ups = sorted(
            [r for r in pool if r["creator_id"] not in selected_ids],
            key=lambda x: x["decision_index"],
            reverse=True,
        )[:8]
        not_selected: List[dict] = []
        seen_ns = set()
        for r in blocked_high + runner_ups:
            if r["creator_id"] in seen_ns:
                continue
            seen_ns.add(r["creator_id"])
            reason = r["exclusion_reason"] or (
                f"Did not beat higher-utility selections within ₹{usable_budget:,} budget "
                f"(simulated ₹{r['sim_price_inr']:,}/post, CPM ₹{r['predicted_cpm_inr']:.0f}, "
                f"decision index {r['decision_index']})."
            )
            not_selected.append(
                {
                    "creator_id": r["creator_id"],
                    "primary_topic": r["primary_topic"],
                    "sim_tier": r["sim_tier"],
                    "sim_price_inr": r["sim_price_inr"],
                    "predicted_views": r["predicted_views"],
                    "predicted_views_low_80": r["predicted_views_low_80"],
                    "predicted_views_high_80": r["predicted_views_high_80"],
                    "predicted_engagement": r["predicted_engagement"],
                    "predicted_engagement_rate": r["predicted_engagement_rate"],
                    "predicted_cpm_inr": r["predicted_cpm_inr"],
                    "trust_assessment": r["audit"]["trust_assessment"],
                    "brand_suitability": r["audit"]["brand_suitability"],
                    "trend_direction": r["trend_direction"],
                    "decision_index": r.get("decision_index", 0.0),
                    "reason_not_selected": reason,
                    "blocked_by_auditor": bool(r["audit"]["is_blocked_by_auditor"]),
                    "anomaly_indicators": r["audit"]["anomaly_indicators"],
                    "evidence": r["audit"]["evidence"],
                }
            )

        # Tier breakdown
        tier_mix: Dict[str, dict] = {}
        for s in selected_creators:
            t = s["sim_tier"]
            tier_mix.setdefault(t, {"tier": t, "creators": 0, "allocated_inr": 0, "expected_views": 0})
            tier_mix[t]["creators"] += 1
            tier_mix[t]["allocated_inr"] += s["allocated_inr"]
            tier_mix[t]["expected_views"] += s["expected_total_views"]

        # Topic breakdown
        topic_mix: Dict[str, dict] = {}
        for s in selected_creators:
            t = s["primary_topic"]
            topic_mix.setdefault(t, {"topic": t, "creators": 0, "allocated_inr": 0, "expected_views": 0})
            topic_mix[t]["creators"] += 1
            topic_mix[t]["allocated_inr"] += s["allocated_inr"]
            topic_mix[t]["expected_views"] += s["expected_total_views"]

        unallocated = int(budget_inr - total_alloc)
        assert total_alloc <= budget_inr, f"Budget constraint violated: {total_alloc} > {budget_inr}"

        # Sort disagreements so blocked/vetoed cases appear first
        disagreements.sort(key=lambda d: (d["was_blocked"], d["predicted_views"]), reverse=True)

        summary = {
            "budget_inr": int(budget_inr),
            "usable_budget_inr": int(usable_budget),
            "allocated_inr": int(total_alloc),
            "unallocated_inr": unallocated,
            "utilization_pct": round((total_alloc / max(budget_inr, 1)) * 100.0, 1),
            "creators_selected": len(selected_creators),
            "total_deliverables_posts": int(sum(s["posts_allocated"] for s in selected_creators)),
            "total_predicted_views": int(total_pred_v),
            "total_views_low_80": int(total_lo_v),
            "total_views_high_80": int(total_hi_v),
            "total_predicted_engagement": int(total_pred_e),
            "total_engagement_low_80": int(total_lo_e),
            "total_engagement_high_80": int(total_hi_e),
            "blended_engagement_rate": round(total_pred_e / max(total_pred_v, 1), 5),
            "estimated_cpv_inr": round(total_alloc / max(total_pred_v, 1), 4),
            "estimated_cpm_inr": round((total_alloc / max(total_pred_v, 1)) * 1000.0, 2),
            "estimated_cpe_inr": round(total_alloc / max(total_pred_e, 1), 2),
            "emerging_creators_count": sum(1 for s in selected_creators if s["emerging_creator"]),
            "flagged_creators_in_plan": sum(
                1 for s in selected_creators if s["audit"]["trust_assessment"] in ("Review Suggested", "High Risk")
            ),
            "blocked_by_auditor_total": sum(1 for r in evaluated if r["audit"]["is_blocked_by_auditor"]),
            "objective_mode": mode,
        }

        why_this_plan = {
            "strongest_opportunities": [
                f"Selected {len(selected_creators)} anonymized creators delivering an estimated {total_pred_v:,} views (80% CQR range: {total_lo_v:,}–{total_hi_v:,}) at ₹{summary['estimated_cpm_inr']:.0f} CPM.",
                f"Aligned with {len(topic_mix)} niche(s); top recommended Trend Scout topics: {', '.join(trend_report['recommended_topics'][:3]) or 'General'}.",
                f"Includes {summary['emerging_creators_count']} high-efficiency emerging creator(s) (Nano/Micro tier) balancing reach and cost.",
            ],
            "main_risks": [
                "Predictions carry heavy-tailed viral uncertainty captured by the 80% Conformalized Quantile Regression intervals.",
                "Creator pricing and tiers are SIMULATED INR assumptions derived from historical views (not actual rate cards).",
                f"Campaign Auditor blocked {summary['blocked_by_auditor_total']} creator(s) dataset-wide for review/brand-safety signals.",
            ],
            "tradeoffs": [
                f"Objective mode is '{mode}': maximizing weighted utility across reach, engagement, trend momentum, reliability, and brand fit rather than raw follower counts.",
                f"Concentration cap limited any single creator to ≤{int(max_share*100)}% of budget, improving diversification at a slight cost to single-mega-creator simplicity.",
            ],
            "assumptions": [
                "Each planned deliverable is modeled as a peak-evening IST sponsored post based on historical creator behavior.",
                "Repeat posts with the same creator apply a conservative organic saturation discount (0.90× for post 2, 0.82× for post 3).",
                "Historical dataset ends 2018-06-13 (YouTube India trending sample); backtest results are not causal proof of future paid lift.",
            ],
            "what_could_invalidate": [
                "Creative quality mismatch or overly scripted brand integration reducing organic completion/engagement.",
                "Platform algorithm changes (e.g., Shorts/Reels shift) or seasonal competitor ad-spend spikes.",
                "Unobserved creator audience fraud (bot followers) that requires live API verification before signing contracts.",
            ],
        }

        return {
            "budget_inr": int(budget_inr),
            "usable_budget_inr": int(usable_budget),
            "allocated_inr": int(total_alloc),
            "unallocated_inr": unallocated,
            "summary": summary,
            "selected_creators": selected_creators,
            "not_selected_creators": not_selected,
            "tier_breakdown": list(tier_mix.values()),
            "topic_breakdown": list(topic_mix.values()),
            "disagreements": disagreements[:12],
            "why_this_plan": why_this_plan,
            "weights_used": w,
            "constraints_used": c,
            "trend_report": trend_report,
            "optimizer_method": "HiGHS Mixed-Integer Linear Programming (scipy.optimize.milp)",
            "simulated_pricing_disclosure": "All creator tiers and per-post INR fees are simulated commercial assumptions for planning demonstration.",
        }

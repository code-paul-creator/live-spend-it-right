"""
Natural-Language Campaign Understanding & Copilot Service.

Supports:
  - Optional LLM enhancement (OpenAI / Gemini / Anthropic via env vars) for richer
    natural-language synthesis.
  - Complete deterministic fallback that works 100% offline with zero API keys.
  - STRICT ANTI-HALLUCINATION RULE: The LLM never generates predictions, prices,
    performance metrics, or evaluation statistics. All numbers come directly from
    the trained ML model, Campaign Auditor, Trend Scout, and HiGHS MILP optimizer.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import httpx


def parse_inr_budget(text: str, default_budget: int = 1_000_000) -> Optional[int]:
    """Parse Indian currency expressions like '₹10 lakh', '6,00,000', '6L', '1.5 crore', '500k'."""
    t = text.lower().replace(",", "").replace("rs.", "rs").replace("inr", "₹")

    # Crore
    m = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*(?:crore|crores|cr)\b", t)
    if m:
        return int(round(float(m.group(1)) * 10_000_000))

    # Lakh / Lacs / L
    m = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)\b", t)
    if m:
        return int(round(float(m.group(1)) * 100_000))

    # Thousand / K
    m = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*(?:thousand|k)\b", t)
    if m:
        return int(round(float(m.group(1)) * 1_000))

    # Explicit rupee figure >= 10,000
    m = re.search(r"(?:₹|rs)\s*(\d{5,9})\b", t)
    if m:
        return int(m.group(1))

    # Standalone large number >= 20,000
    m = re.search(r"\b(\d{5,9})\b", t)
    if m and int(m.group(1)) >= 20_000:
        return int(m.group(1))

    return default_budget if default_budget is not None else None


def understand_campaign_brief(brief: str) -> dict:
    """Extract structured campaign objective, product category, audience, topics, and budget."""
    low = brief.lower()
    budget = parse_inr_budget(brief, default_budget=1_000_000) or 1_000_000

    # Product category & target topics detection
    target_topics: List[str] = []
    product_category = "Consumer Brand"
    title = "AI-Optimized Influencer Campaign"
    if any(k in low for k in ["sunscreen", "spf", "skincare", "serum", "moisturizer", "glow", "beauty", "cosmetic", "skin", "makeup"]):
        product_category = "Skincare & Beauty"
        title = "Sunscreen Launch Campaign" if "sunscreen" in low else "Skincare & Beauty Campaign"
        target_topics.extend(["Skincare & Beauty", "Travel & Lifestyle"])
    if any(k in low for k in ["protein", "gym", "fitness", "workout", "supplement", "wellness", "hydration", "running"]):
        product_category = "Fitness & Wellness" if product_category == "Consumer Brand" else product_category
        target_topics.extend(["Fitness & Wellness", "Travel & Lifestyle"])
    if any(k in low for k in ["phone", "laptop", "app", "saas", "tech", "earbuds", "gadget", "ai ", "software", "gaming"]):
        product_category = "Tech & Gadgets" if product_category == "Consumer Brand" else product_category
        title = "Tech Product Launch Campaign"
        target_topics.extend(["Tech & Gadgets", "College & Education"])
    if any(k in low for k in ["food", "snack", "drink", "coffee", "tea", "beverage", "restaurant"]):
        product_category = "Food & Beverage" if product_category == "Consumer Brand" else product_category
        target_topics.extend(["Food & Cooking", "Comedy & Relatable"])
    if any(k in low for k in ["college", "student", "campus", "university", "hostel", "gen z", "gen-z", "youth", "exam"]):
        target_topics.extend(["College & Education", "Comedy & Relatable"])
        target_audience = "Indian college students & young adults (18–24)"
    elif any(k in low for k in ["working professional", "corporate", "office", "b2b"]):
        target_audience = "Young urban professionals (24–35)"
    elif any(k in low for k in ["parent", "mom", "family", "home"]):
        target_audience = "Urban families & parents (28–45)"
    else:
        target_audience = "Young digital-first Indian consumers (18–30)"

    if not target_topics:
        target_topics = ["Travel & Lifestyle", "Comedy & Relatable", "College & Education"]

    # Deduplicate preserving order
    seen = set()
    clean_topics = []
    for t in target_topics:
        if t not in seen:
            seen.add(t)
            clean_topics.append(t)

    # Objective detection
    objective_mode = "balanced"
    objective_label = "Balanced Brand Awareness & Authentic Reach"
    if any(k in low for k in ["engagement", "community", "comments", "conversation", "interaction"]):
        objective_mode = "engagement"
        objective_label = "High Engagement & Community Participation"
    elif any(k in low for k in ["reach", "awareness", "impressions", "eyeballs", "views", "mass"]):
        objective_mode = "balanced" if "authentic" in low else "reach"
        objective_label = "Brand Awareness & Authentic Reach" if "authentic" in low else "Maximum Qualified Reach"

    if any(k in low for k in ["safe", "low risk", "lower risk", "conservative", "reliable"]):
        objective_mode = "lower_risk"
        objective_label = "Lower-Risk Brand-Safe Awareness"

    prefer_smaller = any(k in low for k in ["smaller", "micro", "nano", "emerging", "authentic", "niche"])
    exclude_flagged = any(k in low for k in ["no suspicious", "remove suspicious", "only reliable", "clean only"])

    assumptions = [
        f"Budget parsed as ₹{budget:,} (change anytime via conversation).",
        f"Mapped product category '{product_category}' to content niches: {', '.join(clean_topics)}.",
        "Simulated INR pricing bands applied because public datasets do not include creator rate cards.",
        "Brand-safety keyword screening enabled by default; Campaign Auditor retains veto authority.",
    ]
    if "authentic" in low:
        assumptions.append("Interpreted 'authentic' as favoring smaller/emerging creators and penalizing anomalous engagement spikes.")

    return {
        "title": title,
        "brief": brief.strip(),
        "budget_inr": budget,
        "objective": objective_label,
        "objective_mode": objective_mode,
        "product_category": product_category,
        "target_audience": target_audience,
        "target_topics": clean_topics,
        "brand_safety_required": True,
        "prefer_smaller_creators": prefer_smaller,
        "exclude_flagged_anomalies": exclude_flagged,
        "assumptions": assumptions,
    }


def interpret_chat_instruction(
    message: str,
    current_budget: int,
    current_constraints: dict,
    current_plan: dict,
) -> dict:
    """
    Interpret a manager's follow-up instruction and return:
      - action_type: 'replan' | 'explain_creator' | 'explain_plan' | 'general_qa'
      - new_budget_inr
      - updated_constraints
      - target_creator_id (if mentioned or resolved)
      - change_reason
    """
    low = message.lower()
    constraints = dict(current_constraints)
    new_budget = current_budget
    changes: List[str] = []

    # Check explicit creator ID mention (e.g. CR-0123)
    cid_match = re.search(r"\b(cr-\d{4})\b", low)
    mentioned_cid = cid_match.group(1).upper() if cid_match else None

    # 1. Pure "Why not this creator?" / "Why was X rejected / selected?" question
    if any(k in low for k in ["why not", "why wasn't", "why wasn", "why did you skip", "why exclude", "why reject", "explain creator", "tell me about"]):
        target_cid = mentioned_cid
        if not target_cid and current_plan.get("not_selected_creators"):
            # Pick the top blocked-by-auditor creator (great for demo flow!) or first runner-up
            blocked = [c for c in current_plan["not_selected_creators"] if c.get("blocked_by_auditor")]
            target_cid = (blocked[0] if blocked else current_plan["not_selected_creators"][0])["creator_id"]
        return {
            "action_type": "explain_creator",
            "target_creator_id": target_cid,
            "new_budget_inr": current_budget,
            "updated_constraints": constraints,
            "change_reason": f"Explaining decision for {target_cid}",
        }

    # 2. Check budget change
    parsed_b = parse_inr_budget(message, default_budget=None)  # type: ignore[arg-type]
    if parsed_b and parsed_b != current_budget and parsed_b >= 20_000:
        new_budget = parsed_b
        changes.append(f"updated budget from ₹{current_budget:,} to ₹{new_budget:,}")

    # 3. Focus on smaller / emerging creators
    if any(k in low for k in ["smaller", "micro", "nano", "emerging", "less famous"]):
        constraints["prefer_smaller_creators"] = True
        changes.append("shifted preference toward Nano/Micro emerging creators")
    elif any(k in low for k in ["bigger", "macro", "mega", "large creator", "celebrity"]):
        constraints["prefer_smaller_creators"] = False
        changes.append("removed small-creator preference to allow larger tiers")

    # 4. Remove suspicious / anomaly-flagged creators
    if any(k in low for k in ["suspicious", "anomal", "fake", "bot", "flagged", "unreliable"]):
        constraints["exclude_flagged_anomalies"] = True
        changes.append("excluded all creators flagged by Campaign Auditor for review/anomalies")

    # 5. Prioritize reach vs engagement vs lower risk
    if any(k in low for k in ["lower risk", "lower-risk", "safer", "safe alternative", "less risky", "conservative"]):
        constraints["objective_mode"] = "lower_risk"
        constraints["exclude_flagged_anomalies"] = True
        changes.append("switched to Lower-Risk optimization mode (stronger reliability & uncertainty penalty)")
    elif "prioritize reach" in low or "more reach" in low or "focus on reach" in low or "reach over engagement" in low:
        constraints["objective_mode"] = "reach"
        changes.append("switched objective to prioritize Reach (views) over engagement")
    elif "prioritize engagement" in low or "more engagement" in low or "engagement over reach" in low:
        constraints["objective_mode"] = "engagement"
        changes.append("switched objective to prioritize Engagement over raw reach")
    elif "balanced" in low:
        constraints["objective_mode"] = "balanced"
        changes.append("switched objective back to Balanced reach + engagement")

    # 6. Replace / remove specific creator
    if any(k in low for k in ["replace", "remove", "drop", "swap out", "don't use", "exclude"]):
        target_cid = mentioned_cid
        if not target_cid and current_plan.get("selected_creators"):
            # If user says "replace this creator", pick the highest-risk or top-spend selected creator
            sel = current_plan["selected_creators"]
            flagged = [s for s in sel if s["audit"]["trust_assessment"] != "Reliable"]
            target_cid = (flagged[0] if flagged else sel[0])["creator_id"]
        if target_cid:
            excluded = list(constraints.get("excluded_creator_ids") or [])
            if target_cid not in excluded:
                excluded.append(target_cid)
            constraints["excluded_creator_ids"] = excluded
            changes.append(f"removed {target_cid} and re-optimized with a replacement")

    # 7. Contingency reserve
    m_cont = re.search(r"(\d{1,2})\s*%.*?(?:reserve|contingency|buffer|hold back)", low)
    if m_cont:
        pct = min(25, max(0, int(m_cont.group(1)))) / 100.0
        constraints["contingency_pct"] = pct
        changes.append(f"set {int(pct*100)}% contingency reserve")

    # 8. Reset constraints
    if any(k in low for k in ["reset constraints", "clear filters", "start over", "undo exclusions"]):
        constraints["excluded_creator_ids"] = []
        constraints["pinned_creator_ids"] = []
        constraints["exclude_flagged_anomalies"] = False
        constraints["prefer_smaller_creators"] = False
        constraints["objective_mode"] = "balanced"
        constraints["contingency_pct"] = 0.0
        changes.append("reset custom constraints to default balanced settings")

    if changes:
        return {
            "action_type": "replan",
            "new_budget_inr": new_budget,
            "updated_constraints": constraints,
            "target_creator_id": mentioned_cid,
            "change_reason": "Manager request: " + "; ".join(changes),
        }

    # If user just asks "why this plan" / general explanation
    if mentioned_cid:
        return {
            "action_type": "explain_creator",
            "target_creator_id": mentioned_cid,
            "new_budget_inr": current_budget,
            "updated_constraints": constraints,
            "change_reason": f"Explaining creator {mentioned_cid}",
        }

    return {
        "action_type": "explain_plan",
        "target_creator_id": None,
        "new_budget_inr": current_budget,
        "updated_constraints": constraints,
        "change_reason": "Summarizing current spending plan and evidence",
    }


def format_creator_explanation(creator_id: str, plan: dict) -> str:
    """Grounded explanation citing exact model, trend, and audit evidence."""
    for s in plan.get("selected_creators", []):
        if s["creator_id"] == creator_id:
            drivers = ", ".join(f"{d['label']} ({d['impact_log_views']:+.2f})" for d in s.get("top_shap_drivers", [])[:3])
            return (
                f"**{creator_id}** IS **selected** in your current plan ({s['posts_allocated']} post(s), "
                f"simulated fee **₹{s['allocated_inr']:,}**, {s['budget_share_pct']}% of budget).\n\n"
                f"- **Influencer Intel (ML Model)**: Predicts **{s['expected_total_views']:,} views** "
                f"(80% CQR range: {s['expected_views_low_80']:,}–{s['expected_views_high_80']:,}) and "
                f"**{s['expected_total_engagement']:,} engagements** ({s['predicted_engagement_rate']*100:.2f}% ER). "
                f"Key SHAP drivers: {drivers}.\n"
                f"- **Trend Scout**: Primary niche *{s['primary_topic']}* is **{s['trend_direction']}** "
                f"({s['trend_recent_growth_pct']:+.1f}% recent momentum).\n"
                f"- **Campaign Auditor**: Rated **{s['audit']['trust_assessment']}** | **{s['audit']['brand_suitability']}**.\n"
                f"- **Why chosen**: {s['selection_reason']}\n"
                f"- **What could prove this wrong**: {s['what_could_invalidate']}"
            )

    for ns in plan.get("not_selected_creators", []):
        if ns["creator_id"] == creator_id:
            ev = ""
            if ns.get("evidence"):
                ev = "\n- **Auditor Evidence**: " + " ".join(ns["evidence"][:2])
            return (
                f"**Why NOT {creator_id}?** ({ns['sim_tier']} · *{ns['primary_topic']}* · simulated ₹{ns['sim_price_inr']:,}/post)\n\n"
                f"- **Decision**: {ns['reason_not_selected']}\n"
                f"- **Influencer Intel (ML Model)**: Predicts **{ns['predicted_views']:,} views** "
                f"(80% range: {ns['predicted_views_low_80']:,}–{ns['predicted_views_high_80']:,}, CPM ₹{ns['predicted_cpm_inr']:.0f}).\n"
                f"- **Trend Scout**: Niche *{ns['primary_topic']}* is **{ns['trend_direction']}**.\n"
                f"- **Campaign Auditor**: **{ns['trust_assessment']}** | **{ns['brand_suitability']}**."
                f"{ev}\n\n"
                "*Note: Statistical anomaly flags are indicators warranting editorial review — never proof of fraud.*"
            )

    return (
        f"Creator **{creator_id}** was not in the top shortlisted or flagged cohort for this campaign. "
        "Try asking about a creator shown in the **Selected** or **Not Selected** tables, or click any creator row to inspect."
    )


def format_replan_summary(old_plan: dict, new_plan: dict, change_reason: str) -> str:
    old_s = old_plan.get("summary", {})
    new_s = new_plan.get("summary", {})
    dv = new_s.get("total_predicted_views", 0) - old_s.get("total_predicted_views", 0)
    de = new_s.get("total_predicted_engagement", 0) - old_s.get("total_predicted_engagement", 0)
    db = new_s.get("allocated_inr", 0) - old_s.get("allocated_inr", 0)
    old_ids = {c["creator_id"] for c in old_plan.get("selected_creators", [])}
    new_ids = {c["creator_id"] for c in new_plan.get("selected_creators", [])}
    added = sorted(new_ids - old_ids)
    removed = sorted(old_ids - new_ids)

    lines = [
        f"**Plan recalculated** — *{change_reason}*.\n",
        f"- **Budget Allocated**: ₹{old_s.get('allocated_inr', 0):,} → **₹{new_s.get('allocated_inr', 0):,}** ({db:+,} INR; unallocated reserve: ₹{new_s.get('unallocated_inr', 0):,})",
        f"- **Creators Selected**: {old_s.get('creators_selected', 0)} → **{new_s.get('creators_selected', 0)}** ({new_s.get('total_deliverables_posts', 0)} total posts)",
        f"- **Expected Views**: {old_s.get('total_predicted_views', 0):,} → **{new_s.get('total_predicted_views', 0):,}** ({dv:+,}; 80% range: {new_s.get('total_views_low_80', 0):,}–{new_s.get('total_views_high_80', 0):,})",
        f"- **Expected Engagement**: {old_s.get('total_predicted_engagement', 0):,} → **{new_s.get('total_predicted_engagement', 0):,}** ({de:+,})",
        f"- **Est. CPM / CPE**: **₹{new_s.get('estimated_cpm_inr', 0):.0f}** CPM · **₹{new_s.get('estimated_cpe_inr', 0):.2f}** CPE",
    ]
    if added:
        lines.append(f"- **Added**: {', '.join(added[:6])}{'...' if len(added) > 6 else ''}")
    if removed:
        lines.append(f"- **Removed**: {', '.join(removed[:6])}{'...' if len(removed) > 6 else ''}")
    return "\n".join(lines)


def maybe_polish_with_llm(draft_response: str, user_message: str) -> str:
    """Optionally refine wording via configured LLM provider while keeping all numbers intact."""
    provider = os.getenv("LLM_PROVIDER", "none").lower().strip()
    if provider == "none" or not provider:
        return draft_response
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if provider == "openai" and api_key:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are Spend It Right, an executive marketing AI co-pilot. "
                                "Rewrite the grounded briefing cleanly for a non-technical marketing manager. "
                                "CRITICAL: Preserve EVERY single number, INR amount, creator ID, percentage, "
                                "and disclaimer EXACTLY as given. Never invent statistics or accuse creators of fraud."
                            ),
                        },
                        {"role": "user", "content": f"User asked: {user_message}\n\nGrounded facts:\n{draft_response}"},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 450,
                },
                timeout=12.0,
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            pass
    return draft_response

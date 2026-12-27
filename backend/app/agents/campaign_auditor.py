"""
AGENT 3: Campaign Auditor

Evaluates metric reliability, unusual engagement patterns, brand safety, and
campaign suitability using:
  1. Isolation Forest statistical anomaly detection across creator metrics.
  2. Transparent rule-based checks (spikes, erratic swings, disabled ratings/comments,
     dislike ratio spikes, insufficient history).
  3. Brand-safety & topic-relevance content analysis.

IMPORTANT ETHICAL RULE:
An anomaly is a signal to investigate, NEVER proof of fraud. Language stays
neutral, evidence-based, and non-accusatory throughout.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ANOMALY_FEATURES = [
    "er_cv",
    "views_cv",
    "max_to_median_views",
    "max_to_median_er",
    "avg_er",
    "comment_to_like_ratio",
    "disabled_rate",
    "avg_dislike_ratio",
]


class CampaignAuditorAgent:
    def __init__(self, posts_df: pd.DataFrame):
        self.posts_df = posts_df.copy()
        self._creator_stats: Dict[str, dict] = {}
        self._iso_forest: IsolationForest | None = None
        self._scaler: StandardScaler | None = None
        self._global_er_p95: float = 0.05
        self._build_creator_audit_index()

    def _build_creator_audit_index(self) -> None:
        df = self.posts_df.copy()
        self._global_er_p95 = float(df["engagement_rate"].quantile(0.95))
        global_er_p98 = float(df["engagement_rate"].quantile(0.98))

        rows = []
        for cid, grp in df.groupby("creator_id"):
            cid = str(cid)
            grp = grp.sort_values("publish_time")
            n_posts = int(len(grp))
            views = grp["views"].to_numpy(dtype=float)
            ers = grp["engagement_rate"].to_numpy(dtype=float)
            likes = grp["likes"].to_numpy(dtype=float)
            cmts = grp["comment_count"].to_numpy(dtype=float)
            dislikes = grp["dislike_ratio"].to_numpy(dtype=float)

            med_views = max(float(np.median(views)), 1.0)
            mean_views = float(np.mean(views))
            std_views = float(np.std(views))
            views_cv = std_views / max(mean_views, 1.0) if n_posts > 1 else 0.0

            med_er = max(float(np.median(ers)), 1e-5)
            mean_er = float(np.mean(ers))
            std_er = float(np.std(ers))
            er_cv = std_er / max(mean_er, 1e-5) if n_posts > 1 else 0.0

            max_to_med_views = float(np.max(views) / med_views)
            max_to_med_er = float(np.max(ers) / med_er) if n_posts > 1 else 1.0
            like_total = max(float(np.sum(likes)), 1.0)
            comment_to_like = float(np.sum(cmts) / like_total)

            comments_dis_rate = float(grp["comments_disabled"].astype(float).mean())
            ratings_dis_rate = float(grp["ratings_disabled"].astype(float).mean())
            disabled_rate = max(comments_dis_rate, ratings_dis_rate)
            avg_dislike_ratio = float(np.mean(dislikes))
            risk_text_rate = float(grp["is_brand_safe_risk_text"].astype(float).mean())
            sponsored_rate = float(grp["is_sponsored_hint"].astype(float).mean())

            # Recent-vs-prior abrupt jump (last 2 posts vs earlier)
            jump_ratio = 1.0
            if n_posts >= 4:
                early = max(float(np.median(views[:-2])), 1.0)
                recent = float(np.median(views[-2:]))
                jump_ratio = recent / early

            # Repeated exact views / near-identical engagement pattern check
            repeat_topic_ratio = float(grp["topic"].value_counts(normalize=True).iloc[0])

            stat = {
                "creator_id": cid,
                "post_count": n_posts,
                "views_cv": round(views_cv, 3),
                "er_cv": round(er_cv, 3),
                "max_to_median_views": round(max_to_med_views, 2),
                "max_to_median_er": round(max_to_med_er, 2),
                "avg_er": round(mean_er, 5),
                "med_er": round(med_er, 5),
                "comment_to_like_ratio": round(comment_to_like, 4),
                "disabled_rate": round(disabled_rate, 3),
                "comments_disabled_rate": round(comments_dis_rate, 3),
                "ratings_disabled_rate": round(ratings_dis_rate, 3),
                "avg_dislike_ratio": round(avg_dislike_ratio, 4),
                "risk_text_rate": round(risk_text_rate, 3),
                "sponsored_rate": round(sponsored_rate, 3),
                "jump_ratio": round(jump_ratio, 2),
                "repeat_topic_ratio": round(repeat_topic_ratio, 3),
                "is_extreme_er_outlier": bool(mean_er > global_er_p98),
                "primary_topic": str(grp["topic"].mode().iloc[0]),
                "all_topics": grp["topic"].value_counts().to_dict(),
                "youth_mention_rate": round(float(grp["mentions_student_youth"].mean()), 3),
                "summer_skin_mention_rate": round(float(grp["mentions_summer_skin"].mean()), 3),
            }
            self._creator_stats[cid] = stat
            if n_posts >= 3:
                rows.append(stat)

        if len(rows) >= 25:
            feat_df = pd.DataFrame(rows)
            X = feat_df[ANOMALY_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            self._scaler = StandardScaler()
            Xs = self._scaler.fit_transform(X)
            self._iso_forest = IsolationForest(
                n_estimators=200,
                contamination=0.07,
                random_state=42,
            )
            self._iso_forest.fit(Xs)
            raw_scores = -self._iso_forest.decision_function(Xs)  # higher = more anomalous
            preds = self._iso_forest.predict(Xs)  # -1 = anomaly
            for i, cid in enumerate(feat_df["creator_id"]):
                self._creator_stats[cid]["iso_anomaly_score"] = round(float(raw_scores[i]), 4)
                self._creator_stats[cid]["iso_is_anomaly"] = bool(preds[i] == -1)

    def audit_creator(
        self,
        creator_id: str,
        target_topics: List[str] | None = None,
        require_brand_safe: bool = True,
    ) -> dict:
        s = self._creator_stats.get(creator_id)
        if not s:
            return {
                "creator_id": creator_id,
                "trust_assessment": "Limited History",
                "audit_confidence": "Low",
                "brand_suitability": "Moderate Fit",
                "brand_fit_score": 0.40,
                "reliability_score": 0.45,
                "risk_penalty_multiplier": 0.65,
                "is_blocked_by_auditor": False,
                "anomaly_indicators": ["Insufficient historical observations (no posts in index)."],
                "evidence": [],
                "data_limitations": ["No prior post data available to run statistical anomaly checks."],
                "iso_is_anomaly": False,
                "iso_anomaly_score": 0.0,
            }

        indicators: List[str] = []
        evidence: List[str] = []
        limitations: List[str] = []
        severity = 0.0  # accumulated risk penalty points (0 = clean, >=0.65 = high review priority)

        # 1. Insufficient history
        if s["post_count"] < 3:
            limitations.append(f"Only {s['post_count']} observed historical post(s); anomaly patterns cannot be reliably distinguished from normal variance.")
            severity += 0.14
            audit_conf = "Low"
        elif s["post_count"] < 6:
            limitations.append(f"Moderate sample size ({s['post_count']} posts); confidence in historical consistency is medium.")
            audit_conf = "Medium"
        else:
            audit_conf = "High"

        # 2. Isolation Forest multivariate anomaly flag
        iso_anom = bool(s.get("iso_is_anomaly", False))
        iso_score = float(s.get("iso_anomaly_score", 0.0))
        if iso_anom:
            indicators.append("Multivariate engagement/views anomaly detected (Isolation Forest)")
            evidence.append(
                f"Combined pattern of engagement variance, views swings, and interaction ratios fell in the "
                f"most unusual 7% of creators with ≥3 posts (anomaly score {iso_score:+.3f}). Review recommended."
            )
            severity += 0.28

        # 3. Abnormal engagement spike relative to creator history
        if s["post_count"] >= 3 and s["max_to_median_er"] >= 3.2:
            indicators.append("Unusual engagement rate spike vs. own baseline")
            evidence.append(
                f"Peak engagement rate was {s['max_to_median_er']:.1f}× this creator's own median ({s['med_er']*100:.2f}%). "
                "May reflect viral topic breakout or unusual interaction activity; verify audience quality before contracting."
            )
            severity += 0.18

        # 4. Inconsistent / extreme view swings
        if s["post_count"] >= 3 and (s["views_cv"] >= 1.35 or s["max_to_median_views"] >= 7.0):
            indicators.append("High view-count volatility")
            evidence.append(
                f"View dispersion CV = {s['views_cv']:.2f} (peak {s['max_to_median_views']:.1f}× median). "
                "Campaign outcomes carry wider delivery uncertainty."
            )
            severity += 0.16

        # 5. Abrupt recent jump
        if s["post_count"] >= 4 and s["jump_ratio"] >= 4.0:
            indicators.append("Sudden recent jump in views")
            evidence.append(f"Last 2 posts averaged {s['jump_ratio']:.1f}× earlier median views without multi-month build-up.")
            severity += 0.12

        # 6. Disabled comments or ratings (transparency gap)
        if s["disabled_rate"] >= 0.30:
            indicators.append("Frequently disabled comments or ratings")
            evidence.append(
                f"Comments disabled on {s['comments_disabled_rate']*100:.0f}% and ratings disabled on "
                f"{s['ratings_disabled_rate']*100:.0f}% of historical posts, limiting engagement verification."
            )
            severity += 0.30

        # 7. Elevated dislike ratio
        if s["avg_dislike_ratio"] >= 0.22:
            indicators.append("Elevated negative-sentiment ratio")
            evidence.append(f"Average dislike ratio of {s['avg_dislike_ratio']*100:.1f}% warrants creative/audience sentiment review.")
            severity += 0.22

        # 8. Extreme comment-to-like imbalance (very low or unusually high)
        if s["post_count"] >= 3 and s["disabled_rate"] < 0.2 and s["comment_to_like_ratio"] > 0.45:
            indicators.append("Unusual comment-to-like ratio")
            evidence.append(
                f"Comment-to-like ratio is {s['comment_to_like_ratio']:.2f} (typically <0.20); "
                "may indicate polarizing debate, giveaway prompts, or controversial content."
            )
            severity += 0.14

        # 9. Brand safety text signal
        brand_safety_flag = False
        if require_brand_safe and s["risk_text_rate"] >= 0.15:
            brand_safety_flag = True
            indicators.append("Brand-safety keyword flag in historical metadata")
            evidence.append(
                f"{s['risk_text_rate']*100:.0f}% of historical posts contained sensitive/controversy-adjacent keywords "
                "(e.g., scandal, arrest, violence, gambling). Manual editorial check advised."
            )
            severity += 0.38

        # 10. Extreme engagement outlier vs dataset
        if s["is_extreme_er_outlier"]:
            indicators.append("Engagement rate above 98th dataset percentile")
            evidence.append(
                f"Average engagement rate ({s['avg_er']*100:.2f}%) is exceptionally high relative to dataset peers "
                f"(95th pct = {self._global_er_p95*100:.2f}%). Verify organic authenticity."
            )
            severity += 0.10

        # --- Brand Suitability & Topic Compatibility ---
        target_set = set(target_topics or [])
        if target_set:
            matched_share = sum(cnt for t, cnt in s["all_topics"].items() if t in target_set) / max(s["post_count"], 1)
            primary_match = 1.0 if s["primary_topic"] in target_set else 0.0
            youth_bonus = min(0.15, s["youth_mention_rate"] * 0.40) if "College & Education" in target_set or "Skincare & Beauty" in target_set else 0.0
            skin_bonus = min(0.20, s["summer_skin_mention_rate"] * 0.50) if "Skincare & Beauty" in target_set else 0.0
            brand_fit_score = float(np.clip(0.55 * matched_share + 0.30 * primary_match + youth_bonus + skin_bonus + 0.10, 0.08, 0.98))
        else:
            brand_fit_score = 0.65

        if brand_safety_flag:
            brand_fit_score = max(0.05, brand_fit_score * 0.45)
            brand_suitability = "Brand Safety Flag"
        elif brand_fit_score >= 0.62:
            brand_suitability = "Strong Fit"
        elif brand_fit_score >= 0.38:
            brand_suitability = "Moderate Fit"
        else:
            brand_suitability = "Weak Fit"
            evidence.append(
                f"Primary content niche ({s['primary_topic']}) shows limited overlap with campaign target topics."
            )

        # --- Trust Assessment & Auditor Veto/Penalty Authority ---
        reliability_score = float(np.clip(1.0 - severity, 0.12, 0.97))
        if brand_safety_flag or severity >= 0.52:
            trust_assessment = "High Risk"
            is_blocked = True
            risk_penalty = 0.25
        elif s["post_count"] < 3 and not indicators:
            trust_assessment = "Limited History"
            is_blocked = False
            risk_penalty = 0.78
        elif severity >= 0.22 or iso_anom:
            trust_assessment = "Review Suggested"
            is_blocked = False
            risk_penalty = float(np.clip(1.0 - severity * 0.75, 0.45, 0.85))
        else:
            trust_assessment = "Reliable"
            is_blocked = False
            risk_penalty = 1.0

        limitations.append("Anomaly checks are statistical indicators from historical metadata — not proof of fraudulent activity.")
        limitations.append("Follower/subscriber growth curves and bot-follower audits are unavailable without live platform API access.")

        return {
            "creator_id": creator_id,
            "trust_assessment": trust_assessment,
            "audit_confidence": audit_conf,
            "brand_suitability": brand_suitability,
            "brand_fit_score": round(brand_fit_score, 3),
            "reliability_score": round(reliability_score, 3),
            "risk_penalty_multiplier": round(risk_penalty, 3),
            "is_blocked_by_auditor": is_blocked,
            "brand_safety_flag": brand_safety_flag,
            "iso_is_anomaly": iso_anom,
            "iso_anomaly_score": iso_score,
            "severity_index": round(severity, 3),
            "metrics_summary": {
                "post_count": s["post_count"],
                "views_cv": s["views_cv"],
                "er_cv": s["er_cv"],
                "max_to_median_views": s["max_to_median_views"],
                "max_to_median_er": s["max_to_median_er"],
                "disabled_rate": s["disabled_rate"],
                "avg_dislike_ratio": s["avg_dislike_ratio"],
                "risk_text_rate": s["risk_text_rate"],
                "comment_to_like_ratio": s["comment_to_like_ratio"],
                "sponsored_rate": s["sponsored_rate"],
            },
            "anomaly_indicators": indicators,
            "evidence": evidence,
            "data_limitations": limitations,
        }

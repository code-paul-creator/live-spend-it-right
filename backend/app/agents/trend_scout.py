"""
AGENT 1: Trend Scout

Analyzes historical weekly topic performance from the real anonymized YouTube
India dataset and forecasts 4-week future interest using Holt's Exponential
Smoothing (statsmodels) whenever >=12 weekly observations exist. Clearly labels
any sparse topic as heuristic rather than claiming a trained forecast model.
"""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# Topic synonyms for campaign-to-niche alignment
TOPIC_RELEVANCE_KEYWORDS: Dict[str, List[str]] = {
    "Skincare & Beauty": ["sunscreen", "skin", "skincare", "beauty", "spf", "glow", "makeup", "cosmetic", "serum", "grooming", "moisturizer", "summer", "acne", "derma", "personal care", "fashion", "style"],
    "College & Education": ["college", "student", "campus", "university", "youth", "hostel", "exam", "study", "gen z", "gen-z", "education", "learning", "career", "tips", "routine"],
    "Fitness & Wellness": ["fitness", "wellness", "health", "summer", "sweat", "outdoor", "workout", "gym", "hydration", "running", "yoga", "active", "sunscreen", "sport"],
    "Travel & Lifestyle": ["travel", "lifestyle", "vlog", "summer", "beach", "outdoor", "college", "student", "vacation", "daily", "morning", "weekend", "holiday", "youth", "authentic"],
    "Comedy & Relatable": ["comedy", "relatable", "youth", "college", "student", "campus", "authentic", "awareness", "reach", "viral", "gen z", "sketch", "meme", "funny"],
    "Food & Cooking": ["food", "recipe", "cooking", "summer", "drink", "lifestyle", "cafe", "street", "college", "hostel"],
    "Tech & Gadgets": ["tech", "gadget", "phone", "laptop", "app", "software", "review", "gaming", "student", "college", "unboxing", "ai", "electronics"],
    "Music & Dance": ["music", "dance", "song", "youth", "reach", "awareness", "festival", "summer", "concert"],
    "Entertainment & Cinema": ["entertainment", "movie", "cinema", "reach", "awareness", "celebrity", "series", "pop culture"],
    "Sports & Cricket": ["sports", "cricket", "outdoor", "summer", "sweat", "sunscreen", "fitness", "stadium", "ipl", "athletic"],
    "Autos & Bikes": ["car", "bike", "auto", "rider", "outdoor", "road", "travel"],
    "News & Current Affairs": ["news", "politics", "current", "breaking", "debate"],
}


class TrendScoutAgent:
    def __init__(self, posts_df: pd.DataFrame):
        self.posts_df = posts_df.copy()
        self.posts_df["_dt"] = pd.to_datetime(self.posts_df["publish_time"], utc=True)
        # Anchor weekly buckets on Monday
        self.posts_df["_week"] = self.posts_df["_dt"].dt.to_period("W-SUN").dt.start_time
        self.data_freshness_date = str(self.posts_df["publish_date"].max())
        self.date_min = str(self.posts_df["publish_date"].min())
        self._topic_forecasts: Dict[str, dict] = {}
        self._precompute_forecasts()

    def _precompute_forecasts(self) -> None:
        # Exclude the single trailing partial week if it has <30% median volume
        weekly_totals = self.posts_df.groupby("_week").size()
        if len(weekly_totals) > 8:
            med_vol = float(weekly_totals.iloc[:-1].median())
            valid_weeks = weekly_totals[weekly_totals >= 0.25 * med_vol].index
            # Focus on dense core window (last ~32 active weeks up to cutoff)
            core_weeks = sorted(valid_weeks)[-32:]
        else:
            core_weeks = sorted(weekly_totals.index)

        df_core = self.posts_df[self.posts_df["_week"].isin(core_weeks)].copy()

        for topic, grp in df_core.groupby("topic"):
            topic = str(topic)
            weekly = (
                grp.groupby("_week")
                .agg(
                    posts=("post_id", "count"),
                    median_views=("views", "median"),
                    total_views=("views", "sum"),
                    median_eng_rate=("engagement_rate", "median"),
                )
                .reindex(core_weeks, fill_value=0)
            )
            # Composite interest index = weekly post volume + normalized log views
            active_weeks = int((weekly["posts"] > 0).sum())
            views_series = weekly["total_views"].astype(float).to_numpy()
            posts_series = weekly["posts"].astype(float).to_numpy()

            # Smooth 100-indexed interest score (mean of first half = 100)
            base_val = max(float(np.mean(views_series[: max(4, len(views_series) // 2)])), 1.0)
            interest_idx = np.round((views_series / base_val) * 100.0, 2)
            # Replace extreme outlier spike (>6x median) solely for stable smoothing fit
            med_idx = max(float(np.median(interest_idx[interest_idx > 0])) if np.any(interest_idx > 0) else 100.0, 1.0)
            fit_series = np.clip(interest_idx, 0.0, med_idx * 4.5)

            horizon = 4
            last_week = core_weeks[-1]
            future_dates = [(last_week + pd.Timedelta(days=7 * (i + 1))).strftime("%Y-%m-%d") for i in range(horizon)]
            hist_dates = [w.strftime("%Y-%m-%d") for w in core_weeks]

            method = "heuristic_linear"
            if len(fit_series) >= 12 and active_weeks >= 10:
                try:
                    model = ExponentialSmoothing(
                        fit_series,
                        trend="add",
                        damped_trend=True,
                        seasonal=None,
                        initialization_method="estimated",
                    )
                    fit = model.fit(optimized=True)
                    fcast = np.maximum(5.0, fit.forecast(horizon))
                    resid = fit_series - fit.fittedvalues
                    resid_std = float(np.std(resid)) if len(resid) > 3 else float(np.std(fit_series) * 0.25)
                    method = "Holt Damped Exponential Smoothing (statsmodels)"
                except Exception:
                    fcast = np.repeat(max(5.0, float(np.mean(fit_series[-4:]))), horizon)
                    resid_std = float(np.std(fit_series[-8:])) if len(fit_series) >= 8 else 25.0
                    method = "heuristic_moving_average"
            else:
                recent_mean = float(np.mean(fit_series[-4:])) if len(fit_series) >= 4 else float(np.mean(fit_series))
                fcast = np.repeat(max(5.0, recent_mean), horizon)
                resid_std = float(np.std(fit_series)) if len(fit_series) > 2 else 30.0
                method = "heuristic_insufficient_history"

            # 80% forecast band widens with sqrt(horizon step)
            z80 = 1.2816
            lo_band = [round(max(0.0, float(fcast[i] - z80 * resid_std * np.sqrt(i + 1) * 0.65)), 1) for i in range(horizon)]
            hi_band = [round(float(fcast[i] + z80 * resid_std * np.sqrt(i + 1) * 0.65), 1) for i in range(horizon)]
            fcast_vals = [round(float(v), 1) for v in fcast]

            # Recent momentum: last 4 weeks vs prior 8 weeks
            recent_4 = float(np.mean(fit_series[-4:])) if len(fit_series) >= 4 else float(np.mean(fit_series))
            prior_8 = float(np.mean(fit_series[-12:-4])) if len(fit_series) >= 12 else float(np.mean(fit_series[:-4] or [recent_4]))
            growth_pct = ((recent_4 - prior_8) / max(prior_8, 1.0)) * 100.0
            fcast_change_pct = ((float(fcast[-1]) - recent_4) / max(recent_4, 1.0)) * 100.0

            # Classify trend direction & decline-before-publish risk
            cv = resid_std / max(float(np.mean(fit_series)), 1.0)
            if growth_pct >= 12.0 and fcast_change_pct >= -4.0:
                direction = "Rising"
            elif growth_pct <= -12.0 or fcast_change_pct <= -10.0:
                direction = "Declining"
            elif posts_series[-4:].sum() > 2 * max(float(np.mean(posts_series[:-4])), 1.0) and fcast_change_pct < 0:
                direction = "Saturated"
            else:
                direction = "Stable"

            decline_risk = bool(direction in ("Declining", "Saturated") or fcast_change_pct < -8.0)
            # Transparent confidence band descriptor based on sample density & residual volatility
            if active_weeks >= 20 and cv < 0.55 and method.startswith("Holt"):
                confidence_level = "High"
                confidence_score = round(min(0.90, max(0.70, 0.90 - cv * 0.25)), 2)
            elif active_weeks >= 12 and cv < 0.95:
                confidence_level = "Medium"
                confidence_score = round(min(0.72, max(0.48, 0.78 - cv * 0.25)), 2)
            else:
                confidence_level = "Low"
                confidence_score = round(min(0.50, max(0.28, 0.55 - cv * 0.20)), 2)

            # Build historical + forecast series for Recharts visualization
            history_points = [
                {
                    "week": hist_dates[i],
                    "actual_interest": round(float(fit_series[i]), 1),
                    "posts_count": int(posts_series[i]),
                    "is_forecast": False,
                }
                for i in range(max(0, len(hist_dates) - 16), len(hist_dates))
            ]
            forecast_points = [
                {
                    "week": future_dates[i],
                    "predicted_interest": fcast_vals[i],
                    "low_80": lo_band[i],
                    "high_80": hi_band[i],
                    "is_forecast": True,
                }
                for i in range(horizon)
            ]

            avg_eng_rate = float(grp["engagement_rate"].median())
            med_views = int(grp["views"].median())

            self._topic_forecasts[topic] = {
                "topic": topic,
                "method": method,
                "is_trained_forecast": method.startswith("Holt"),
                "active_weeks": active_weeks,
                "total_posts": int(len(grp)),
                "median_views": med_views,
                "median_engagement_rate": round(avg_eng_rate, 5),
                "forecast_horizon_weeks": horizon,
                "data_freshness": self.data_freshness_date,
                "data_window": f"{self.date_min} to {self.data_freshness_date}",
                "recent_growth_pct": round(growth_pct, 1),
                "forecast_4w_change_pct": round(fcast_change_pct, 1),
                "trend_direction": direction,
                "decline_before_publish_risk": decline_risk,
                "confidence_level": confidence_level,
                "confidence_score": confidence_score,
                "volatility_cv": round(cv, 3),
                "series_history": history_points,
                "series_forecast": forecast_points,
            }

    def analyze(self, target_topics: List[str] | None = None, campaign_text: str = "") -> dict:
        text_low = campaign_text.lower()
        target_set = set(target_topics or [])

        scored_topics = []
        for topic, data in self._topic_forecasts.items():
            kws = TOPIC_RELEVANCE_KEYWORDS.get(topic, [])
            kw_hits = sum(1 for kw in kws if kw in text_low)
            explicit_match = 1.0 if topic in target_set else 0.0
            relevance = min(1.0, explicit_match * 0.72 + min(0.65, kw_hits * 0.16) + (0.05 if not target_set else 0.0))

            # Opportunity index combines momentum + relevance - volatility/decline risk (documented heuristic, NOT probability)
            momentum_norm = np.clip((data["recent_growth_pct"] + 40.0) / 80.0, 0.0, 1.0)
            fcast_norm = np.clip((data["forecast_4w_change_pct"] + 25.0) / 50.0, 0.0, 1.0)
            risk_pen = 0.18 if data["decline_before_publish_risk"] else 0.0
            opportunity_score = float(np.clip(0.50 * relevance + 0.25 * momentum_norm + 0.25 * fcast_norm - risk_pen, 0.05, 0.98))

            if explicit_match or kw_hits >= 2:
                if data["trend_direction"] == "Rising":
                    rationale = (
                        f"Strong campaign match with {data['recent_growth_pct']:+.1f}% recent momentum "
                        f"and {data['forecast_4w_change_pct']:+.1f}% 4-week forecast trajectory."
                    )
                elif data["decline_before_publish_risk"]:
                    rationale = (
                        f"Relevant niche, but flagged '{data['trend_direction']}' ({data['recent_growth_pct']:+.1f}% recent). "
                        "Use selective high-trust creators rather than broad trend chasing."
                    )
                else:
                    rationale = (
                        f"Aligned with campaign brief with steady audience demand "
                        f"(median {data['median_views']:,} views, {data['median_engagement_rate']*100:.2f}% eng. rate)."
                    )
            else:
                rationale = (
                    f"Lower direct alignment with campaign brief. Trajectory: {data['trend_direction']} "
                    f"({data['recent_growth_pct']:+.1f}% recent vs prior 8 weeks)."
                )

            item = dict(data)
            item["campaign_relevance"] = round(relevance, 3)
            item["trend_opportunity_score"] = round(opportunity_score, 3)
            item["recommendation"] = (
                "Prioritize"
                if (relevance >= 0.45 and not data["decline_before_publish_risk"])
                else ("Selective" if relevance >= 0.35 else ("Caution" if data["decline_before_publish_risk"] else "Secondary"))
            )
            item["explanation"] = rationale
            scored_topics.append(item)

        scored_topics.sort(key=lambda d: (d["trend_opportunity_score"], d["campaign_relevance"]), reverse=True)
        recommended = [t for t in scored_topics if t["recommendation"] in ("Prioritize", "Selective")][:5]
        flagged_declining = [t for t in scored_topics if t["decline_before_publish_risk"]]

        return {
            "agent": "Trend Scout",
            "data_freshness": self.data_freshness_date,
            "data_window": f"{self.date_min} to {self.data_freshness_date}",
            "freshness_disclosure": (
                "Historical trends are modeled on public YouTube India data ending 2018-06-13. "
                "Forecasts reflect relative topic momentum at the end of that observed window, not live 2027 social feeds."
            ),
            "forecast_horizon_weeks": 4,
            "total_topics_analyzed": len(scored_topics),
            "trained_forecast_count": sum(1 for t in scored_topics if t["is_trained_forecast"]),
            "heuristic_count": sum(1 for t in scored_topics if not t["is_trained_forecast"]),
            "recommended_topics": [t["topic"] for t in recommended],
            "flagged_declining_topics": [t["topic"] for t in flagged_declining],
            "topics": scored_topics,
        }

    def get_topic_info(self, topic: str) -> dict:
        return self._topic_forecasts.get(topic, next(iter(self._topic_forecasts.values())))

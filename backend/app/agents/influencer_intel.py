"""
AGENT 2: Influencer Intel (Trained ML Model Inference + TreeSHAP Explanations)

Loads the persisted LightGBM + XGBoost ensemble and Split Conformalized Quantile
Regression (CQR) interval models trained on real historical YouTube India posts.
Never calls an LLM to guess creator performance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_DIR))

from ml.features.feature_engineering import assign_simulated_creator_pricing

BUNDLE_PATH = ROOT_DIR / "ml" / "artifacts" / "influencer_intel_bundle.joblib"


class InfluencerIntelAgent:
    def __init__(self, posts_features_df: pd.DataFrame, bundle_path: Path | None = None):
        self.bundle_path = bundle_path or BUNDLE_PATH
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact missing at {self.bundle_path}. Run ml/training/train_models.py first."
            )
        self.bundle = joblib.load(self.bundle_path)
        self.numeric_features: List[str] = self.bundle["numeric_features"]
        self.categorical_features: List[str] = self.bundle["categorical_features"]
        self.all_features: List[str] = self.bundle["all_features"]
        self.cat_categories: Dict[str, List[str]] = self.bundle["cat_categories"]
        self.w_lgb_v: float = float(self.bundle["w_lgb_views"])
        self.w_lgb_e: float = float(self.bundle["w_lgb_eng"])
        self.cqr_q_v: float = float(self.bundle["cqr_q_v"])
        self.cqr_q_e: float = float(self.bundle["cqr_q_e"])
        self.mondrian_cqr_v: Dict[str, float] = self.bundle["mondrian_cqr_v"]

        self.posts_df = posts_features_df.copy()
        self._creator_state_df = self._build_latest_creator_states()
        self._prediction_cache: Dict[str, List[dict]] = {}

    def _build_latest_creator_states(self) -> pd.DataFrame:
        """
        Compute each creator's state as of the END of the observed dataset
        (strictly historical stats from ALL observed posts up to cutoff date)
        for predicting their NEXT upcoming campaign post.
        """
        df = self.posts_df.sort_values(["publish_time", "post_id"]).copy()
        max_dt = pd.to_datetime(df["publish_time"], utc=True).max()

        rows = []
        history_map: Dict[str, List[dict]] = {}
        for cid, grp in df.groupby("creator_id", sort=False):
            cid = str(cid)
            n = int(len(grp))
            lv = np.log1p(grp["views"].to_numpy(dtype=float).clip(min=0))
            le = np.log1p(grp["engagement"].to_numpy(dtype=float).clip(min=0))
            ers = grp["engagement_rate"].to_numpy(dtype=float)
            lrs = grp["like_rate"].to_numpy(dtype=float)
            cmrs = grp["comment_rate"].to_numpy(dtype=float)
            dts = pd.to_datetime(grp["publish_time"], utc=True)
            ts_days = dts.astype("int64").to_numpy() / (1e9 * 86400.0)
            now_day = float(max_dt.value) / (1e9 * 86400.0)

            weights = (1.0 - 0.45) ** np.arange(n - 1, -1, -1)
            avg_views = float(grp["views"].mean())
            med_views = float(grp["views"].median())
            rec3_views = float(grp["views"].iloc[-3:].mean())
            avg_er = float(ers.mean())
            rec3_er = float(ers[-3:].mean())
            mom_ratio = float(lv[-3:].mean() - lv.mean()) if n >= 2 else 0.0

            primary_cat = str(grp["category_name"].mode().iloc[0])
            primary_topic = str(grp["topic"].mode().iloc[0])
            topic_counts = grp["topic"].value_counts().to_dict()

            # Past category / topic baselines from full dataset (for next post prediction)
            cat_hist_lv = float(grp["cat_hist_log_views_mean"].iloc[-1])
            cat_hist_er = float(grp["cat_hist_eng_rate_mean"].iloc[-1])
            topic_hist_lv = float(grp["topic_hist_log_views_mean"].iloc[-1])
            topic_hist_er = float(grp["topic_hist_eng_rate_mean"].iloc[-1])

            sim_tier, sim_price, sim_band = assign_simulated_creator_pricing(
                float(np.expm1(np.mean(lv))), avg_er
            )

            # Save last 8 real posts for sparklines & creator evidence view
            tail_posts = grp.tail(8)
            history_map[cid] = [
                {
                    "post_id": str(r["post_id"]),
                    "publish_date": str(r["publish_date"]),
                    "topic": str(r["topic"]),
                    "views": int(r["views"]),
                    "likes": int(r["likes"]),
                    "comment_count": int(r["comment_count"]),
                    "engagement_rate": round(float(r["engagement_rate"]), 5),
                }
                for _, r in tail_posts.iterrows()
            ]

            rows.append(
                {
                    "creator_id": cid,
                    "primary_category": primary_cat,
                    "primary_topic": primary_topic,
                    "all_topics_json": topic_counts,
                    "post_count": n,
                    "hist_avg_views": int(round(avg_views)),
                    "hist_median_views": int(round(med_views)),
                    "hist_recent3_views": int(round(rec3_views)),
                    "hist_avg_engagement": int(round(float(grp["engagement"].mean()))),
                    "hist_avg_eng_rate": round(avg_er, 5),
                    "hist_recent3_eng_rate": round(rec3_er, 5),
                    "sim_tier": sim_tier,
                    "sim_price_inr": int(sim_price),
                    "sim_price_band": sim_band,
                    "last_publish_date": str(grp["publish_date"].iloc[-1]),
                    # Exact ML feature columns for next-post inference
                    "cr_prior_post_count": n,
                    "cr_has_history": 1,
                    "cr_hist_log_views_mean": float(lv.mean()),
                    "cr_hist_log_views_median": float(np.median(lv)),
                    "cr_hist_log_views_std": float(lv.std(ddof=0)) if n > 1 else 0.45,
                    "cr_hist_log_views_recent3": float(lv[-3:].mean()),
                    "cr_hist_log_views_recent5": float(lv[-5:].mean()),
                    "cr_hist_log_views_ewma": float(np.average(lv, weights=weights)),
                    "cr_hist_views_min_log": float(lv.min()),
                    "cr_hist_views_max_log": float(lv.max()),
                    "cr_hist_momentum_ratio": mom_ratio,
                    "cr_hist_log_eng_mean": float(le.mean()),
                    "cr_hist_log_eng_recent3": float(le[-3:].mean()),
                    "cr_hist_eng_rate_mean": avg_er,
                    "cr_hist_eng_rate_recent3": rec3_er,
                    "cr_hist_like_rate_mean": float(lrs.mean()),
                    "cr_hist_comment_rate_mean": float(cmrs.mean()),
                    "cr_days_since_last_post": float(np.clip(now_day - ts_days[-1], 0.0, 365.0)),
                    "cr_posts_last_30d": int(np.sum((now_day - ts_days) <= 30.0)),
                    "cr_avg_gap_days": float(np.clip(np.mean(np.diff(ts_days)), 0.1, 365.0)) if n > 1 else 14.0,
                    "cat_hist_log_views_mean": cat_hist_lv,
                    "cat_hist_eng_rate_mean": cat_hist_er,
                    "topic_hist_log_views_mean": topic_hist_lv,
                    "topic_hist_eng_rate_mean": topic_hist_er,
                    "cr_vs_cat_log_views_diff": float(lv.mean()) - cat_hist_lv,
                    # Default planned campaign post metadata (IST peak evening slot)
                    "publish_hour_ist": 19,
                    "publish_dow": 5,
                    "publish_is_weekend": 1,
                    "publish_month": 6,
                    "title_len": float(grp["title_len"].median()),
                    "title_word_count": float(grp["title_word_count"].median()),
                    "title_caps_ratio": float(grp["title_caps_ratio"].median()),
                    "title_has_question": int(grp["title_has_question"].median() > 0.5),
                    "title_has_exclam": int(grp["title_has_exclam"].median() > 0.5),
                    "title_has_number": int(grp["title_has_number"].median() > 0.5),
                    "title_has_pipe": int(grp["title_has_pipe"].median() > 0.5),
                    "title_has_brackets": int(grp["title_has_brackets"].median() > 0.5),
                    "title_non_ascii_ratio": float(grp["title_non_ascii_ratio"].median()),
                    "tag_count": float(grp["tag_count"].median()),
                    "desc_len": float(grp["desc_len"].median()),
                    "desc_has_links": int(grp["desc_has_links"].median() > 0.5),
                    "desc_hashtag_count": float(grp["desc_hashtag_count"].median()),
                    "topic_confidence": 0.78,
                    "mentions_student_youth": int(grp["mentions_student_youth"].mean() >= 0.2),
                    "mentions_summer_skin": int(grp["mentions_summer_skin"].mean() >= 0.2),
                    "is_sponsored_hint": 1,  # transparent: campaign posts are sponsored!
                    "comments_disabled_int": int(grp["comments_disabled"].astype(float).mean() >= 0.5),
                    "ratings_disabled_int": int(grp["ratings_disabled"].astype(float).mean() >= 0.5),
                    "category_name": primary_cat,
                    "topic": primary_topic,
                }
            )
        self._history_map = history_map
        return pd.DataFrame(rows)

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.all_features].copy()
        for col in self.numeric_features:
            X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        for col in self.categorical_features:
            cats = self.cat_categories[col]
            fallback = cats[0]
            vals = X[col].astype(str).where(X[col].astype(str).isin(cats), fallback)
            X[col] = pd.Categorical(vals, categories=cats)
        return X

    def _format_feature_label(self, feat: str) -> str:
        labels = {
            "cr_hist_log_views_ewma": "Recent weighted views trend",
            "cr_hist_log_views_mean": "Historical average views",
            "cr_hist_log_views_median": "Historical median views",
            "cr_hist_log_views_recent3": "Last 3 posts avg views",
            "cr_hist_log_views_recent5": "Last 5 posts avg views",
            "cr_hist_log_eng_mean": "Historical engagement volume",
            "cr_hist_log_eng_recent3": "Recent 3 posts engagement",
            "cr_hist_eng_rate_mean": "Historical engagement rate",
            "cr_hist_eng_rate_recent3": "Recent engagement rate",
            "cr_hist_like_rate_mean": "Audience like-to-view rate",
            "cr_hist_comment_rate_mean": "Audience comment rate",
            "cr_hist_momentum_ratio": "Performance momentum shift",
            "cr_prior_post_count": "Track record depth (# posts)",
            "cr_vs_cat_log_views_diff": "Strength vs. category peers",
            "cr_hist_log_views_std": "Consistency / volatility",
            "cr_days_since_last_post": "Recency of posting",
            "cr_posts_last_30d": "Posting cadence (30d)",
            "cat_hist_log_views_mean": "Category baseline reach",
            "topic_hist_log_views_mean": "Topic baseline reach",
            "is_sponsored_hint": "Sponsored post indicator",
            "title_len": "Title length optimization",
            "tag_count": "Topic tag density",
            "desc_len": "Description depth",
            "publish_hour_ist": "Planned publish hour (IST)",
            "category_name": "YouTube category effect",
            "topic": "Content niche effect",
        }
        return labels.get(feat, feat.replace("_", " ").title())

    def predict_all_creators(
        self,
        campaign_topic_override: str | None = None,
        min_posts: int = 2,
    ) -> List[dict]:
        """Run actual trained ensemble + CQR + native TreeSHAP on all creators."""
        cache_key = f"{campaign_topic_override or 'native'}_{min_posts}"
        if cache_key in self._prediction_cache:
            return self._prediction_cache[cache_key]

        df = self._creator_state_df[self._creator_state_df["post_count"] >= min_posts].copy().reset_index(drop=True)
        if campaign_topic_override and campaign_topic_override in self.cat_categories.get("topic", []):
            # Predict creator performing in campaign topic ONLY if creator is far outside it; keep native as default blend
            pass

        X = self._prepare_X(df)
        X_xgb = self.bundle["xgb_pre"].transform(X)

        lgb_v = self.bundle["lgb_views"].predict(X)
        xgb_v = self.bundle["xgb_views"].predict(X_xgb)
        pred_lv = self.w_lgb_v * lgb_v + (1.0 - self.w_lgb_v) * xgb_v

        lgb_e = self.bundle["lgb_eng"].predict(X)
        xgb_e = self.bundle["xgb_eng"].predict(X_xgb)
        pred_le = self.w_lgb_e * lgb_e + (1.0 - self.w_lgb_e) * xgb_e

        # Quantile LightGBM + Mondrian Split CQR 80% prediction intervals
        q10_v = self.bundle["lgb_v_q10"].predict(X)
        q90_v = self.bundle["lgb_v_q90"].predict(X)
        q10_e = self.bundle["lgb_e_q10"].predict(X)
        q90_e = self.bundle["lgb_e_q90"].predict(X)

        post_counts = df["cr_prior_post_count"].to_numpy()
        adj_v = np.array(
            [
                self.mondrian_cqr_v["cold_start_0"]
                if c == 0
                else (self.mondrian_cqr_v["emerging_1_4"] if c <= 4 else self.mondrian_cqr_v["established_5plus"])
                for c in post_counts
            ]
        )
        lo_lv = np.minimum(pred_lv, q10_v - adj_v)
        hi_lv = np.maximum(pred_lv, q90_v + adj_v)
        lo_le = np.minimum(pred_le, q10_e - self.cqr_q_e)
        hi_le = np.maximum(pred_le, q90_e + self.cqr_q_e)

        # Exact TreeSHAP contributions for every creator
        shap_vals = self.bundle["lgb_views"].predict(X, pred_contrib=True)[:, :-1]

        pred_views = np.expm1(np.clip(pred_lv, 0, 19))
        lo_views = np.expm1(np.clip(lo_lv, 0, 19))
        hi_views = np.expm1(np.clip(hi_lv, 0, 19))
        pred_eng = np.expm1(np.clip(pred_le, 0, 18))
        lo_eng = np.expm1(np.clip(lo_le, 0, 18))
        hi_eng = np.expm1(np.clip(hi_le, 0, 18))

        results: List[dict] = []
        for i in range(len(df)):
            r = df.iloc[i]
            cid = str(r["creator_id"])
            pv = int(max(100, round(pred_views[i])))
            pe = int(max(1, round(pred_eng[i])))
            per = float(pe / max(pv, 1))
            hist_med = max(int(r["hist_median_views"]), 1)
            vs_hist_pct = round(((pv - int(r["hist_avg_views"])) / max(int(r["hist_avg_views"]), 1)) * 100.0, 1)
            mom = float(r["cr_hist_momentum_ratio"])
            if int(r["post_count"]) < 3:
                trajectory = "New/Limited"
            elif mom >= 0.14 or vs_hist_pct >= 12.0:
                trajectory = "Improving"
            elif mom <= -0.14 or vs_hist_pct <= -12.0:
                trajectory = "Declining"
            else:
                trajectory = "Steady"

            # Emerging creator: smaller tier (Nano/Micro) with strong efficiency vs peers
            is_emerging = bool(
                r["sim_tier"] in ("Nano", "Micro")
                and (per >= 0.011 or trajectory == "Improving" or (pv / max(int(r["sim_price_inr"]), 1)) >= 4.2)
            )

            # Top 4 TreeSHAP drivers for this creator's prediction
            sv = shap_vals[i]
            top_idx = np.argsort(np.abs(sv))[::-1][:4]
            shap_drivers = [
                {
                    "feature": self.all_features[idx],
                    "label": self._format_feature_label(self.all_features[idx]),
                    "impact_log_views": round(float(sv[idx]), 3),
                    "direction": "up" if sv[idx] >= 0 else "down",
                }
                for idx in top_idx
            ]

            unc_half_width_log = round(float((hi_lv[i] - lo_lv[i]) / 2.0), 3)

            results.append(
                {
                    "creator_id": cid,
                    "primary_category": str(r["primary_category"]),
                    "primary_topic": str(r["primary_topic"]),
                    "all_topics": r["all_topics_json"],
                    "post_count": int(r["post_count"]),
                    "last_publish_date": str(r["last_publish_date"]),
                    "sim_tier": str(r["sim_tier"]),
                    "sim_price_inr": int(r["sim_price_inr"]),
                    "sim_price_band": str(r["sim_price_band"]),
                    "is_simulated_price": True,
                    "hist_avg_views": int(r["hist_avg_views"]),
                    "hist_median_views": hist_med,
                    "hist_recent3_views": int(r["hist_recent3_views"]),
                    "hist_avg_engagement": int(r["hist_avg_engagement"]),
                    "hist_avg_eng_rate": float(r["hist_avg_eng_rate"]),
                    "predicted_views": pv,
                    "predicted_views_low_80": int(max(50, round(lo_views[i]))),
                    "predicted_views_high_80": int(max(pv, round(hi_views[i]))),
                    "predicted_engagement": pe,
                    "predicted_engagement_low_80": int(max(0, round(lo_eng[i]))),
                    "predicted_engagement_high_80": int(max(pe, round(hi_eng[i]))),
                    "predicted_engagement_rate": round(per, 5),
                    "vs_historical_avg_pct": vs_hist_pct,
                    "uncertainty_half_width_log": unc_half_width_log,
                    "predicted_cpv_inr": round(int(r["sim_price_inr"]) / max(pv, 1), 4),
                    "predicted_cpm_inr": round((int(r["sim_price_inr"]) / max(pv, 1)) * 1000.0, 2),
                    "predicted_cpe_inr": round(int(r["sim_price_inr"]) / max(pe, 1), 2),
                    "performance_trajectory": trajectory,
                    "emerging_creator": is_emerging,
                    "top_shap_drivers": shap_drivers,
                    "model_version": self.bundle["model_version"],
                    "historical_posts": self._history_map.get(cid, []),
                }
            )

        self._prediction_cache[cache_key] = results
        return results

    def get_creator_prediction(self, creator_id: str) -> dict | None:
        all_preds = self.predict_all_creators(min_posts=1)
        for item in all_preds:
            if item["creator_id"] == creator_id:
                return item
        return None

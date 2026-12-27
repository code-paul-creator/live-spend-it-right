"use client";

import React, { useState } from "react";
import {
  TrendingUp,
  Cpu,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  Ban,
} from "lucide-react";
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  BarChart,
  Bar,
} from "recharts";
import { formatCompact, trendBadgeClass } from "@/lib/format";

interface Props {
  plan: any;
  modelInfo: any;
  onInspectCreator: (creatorId: string) => void;
}

export function AgentsView({ plan, modelInfo, onInspectCreator }: Props) {
  const trendReport = plan?.trend_report || { topics: [] };
  const topics: any[] = trendReport.topics || [];
  const [activeTopic, setActiveTopic] = useState<string>(topics[0]?.topic || "");

  const selectedTopicObj = topics.find((t) => t.topic === activeTopic) || topics[0];

  const chartSeries = selectedTopicObj
    ? [
        ...(selectedTopicObj.series_history || []).map((p: any) => ({
          week: p.week.slice(5),
          actual: p.actual_interest,
          forecast: null,
          band: null,
        })),
        ...(selectedTopicObj.series_forecast || []).map((p: any) => ({
          week: p.week.slice(5) + "*",
          actual: null,
          forecast: p.predicted_interest,
          band: [p.low_80, p.high_80],
        })),
      ]
    : [];

  const shapTop = (modelInfo?.top_shap_features_views || []).slice(0, 10).map((f: any) => ({
    name: f.feature.replace(/^cr_hist_/, "").replace(/_/g, " "),
    value: f.mean_abs_shap_log_views,
  }));

  const disagreements: any[] = plan?.disagreements || [];

  return (
    <div className="space-y-6">
      {/* Agent Summary Trio */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="card-surface p-4 border-l-4 border-l-teal-500">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <TrendingUp className="w-4 h-4 text-teal-600" />
            Agent 1 · Trend Scout
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5">
            Holt damped exponential smoothing across <strong>{trendReport.total_topics_analyzed}</strong> niches
            ({trendReport.trained_forecast_count} trained time-series, {trendReport.heuristic_count} heuristic).
          </p>
          <div className="mt-2 flex flex-wrap gap-1">
            {(trendReport.recommended_topics || []).slice(0, 3).map((t: string) => (
              <span key={t} className="text-[10.5px] px-2 py-0.5 rounded-full bg-teal-500/10 text-teal-700 dark:text-teal-300">
                {t}
              </span>
            ))}
          </div>
          <div className="text-[10.5px] text-slate-500 mt-2">
            Freshness: {trendReport.data_freshness} · 4-week horizon
          </div>
        </div>

        <div className="card-surface p-4 border-l-4 border-l-indigo-500">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <Cpu className="w-4 h-4 text-indigo-500" />
            Agent 2 · Influencer Intel
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5">
            Trained <strong>LightGBM + XGBoost</strong> ensemble with <strong>Split CQR 80%</strong> intervals
            and exact native TreeSHAP attributions.
          </p>
          <div className="mt-2 text-xs font-mono text-indigo-600 dark:text-indigo-400">
            Model: {modelInfo?.model_version || "influencer-intel-v1.0"} · {modelInfo?.feature_count || 49} safe features
          </div>
          <div className="text-[10.5px] text-slate-500 mt-1">
            Zero post-publication leakage verified
          </div>
        </div>

        <div className="card-surface p-4 border-l-4 border-l-amber-500">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <ShieldAlert className="w-4 h-4 text-amber-600" />
            Agent 3 · Campaign Auditor
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5">
            <strong>Isolation Forest</strong> + statistical variance checks + brand-safety screening. Holds{" "}
            <strong>veto authority</strong> over Intel & Trend Scout.
          </p>
          <div className="mt-2 text-xs font-semibold text-rose-600 dark:text-rose-400">
            {plan?.summary?.blocked_by_auditor_total ?? 0} creators blocked dataset-wide for review
          </div>
          <div className="text-[10.5px] text-slate-500 mt-1">
            Anomalies = review signals, never proof of fraud
          </div>
        </div>
      </div>

      {/* Agent Disagreements Panel */}
      <div className="card-surface p-5">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <AlertTriangle className="w-4 h-4 text-amber-500" />
            Agent Disagreements & Decision Engine Resolutions
          </div>
          <span className="text-[11px] text-slate-500">
            Auditor cannot be overridden by raw views
          </span>
        </div>

        {disagreements.length === 0 ? (
          <p className="text-xs text-slate-500">No major conflicts flagged in this campaign cohort.</p>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {disagreements.slice(0, 6).map((d, idx) => (
              <div
                key={idx}
                className="p-3.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 text-xs space-y-1.5"
              >
                <div className="flex items-center justify-between">
                  <button
                    onClick={() => onInspectCreator(d.creator_id)}
                    className="font-mono font-bold text-teal-700 dark:text-teal-300 hover:underline"
                  >
                    {d.creator_id} · {d.primary_topic}
                  </button>
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                      d.was_blocked
                        ? "bg-rose-500/15 text-rose-700 dark:text-rose-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {d.was_blocked ? <Ban className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
                    {d.was_blocked ? "VETOED" : "PENALIZED"}
                  </span>
                </div>
                <p><strong className="text-indigo-600 dark:text-indigo-400">Intel:</strong> {d.intel_view}</p>
                <p><strong className="text-teal-600 dark:text-teal-400">Trend:</strong> {d.trend_view}</p>
                <p><strong className="text-amber-600 dark:text-amber-400">Auditor:</strong> {d.auditor_view}</p>
                <div className="pt-1 border-t border-slate-200 dark:border-slate-700 text-[11px] font-medium flex items-start gap-1.5">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
                  <span>{d.resolution}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Trend Scout Forecast Explorer + SHAP Global */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card-surface p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="font-semibold text-sm">Trend Scout — 4-Week Topic Forecast</h3>
              <p className="text-[11px] text-slate-500">
                Historical index vs. Holt damped forecast (* = forecast weeks)
              </p>
            </div>
            <select
              value={selectedTopicObj?.topic || ""}
              onChange={(e) => setActiveTopic(e.target.value)}
              className="text-xs px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              {topics.map((t) => (
                <option key={t.topic} value={t.topic}>
                  {t.topic} ({t.trend_direction})
                </option>
              ))}
            </select>
          </div>

          {selectedTopicObj && (
            <>
              <div className="flex flex-wrap items-center gap-2 mb-3 text-[11px]">
                <span className={`px-2 py-0.5 rounded-full border ${trendBadgeClass(selectedTopicObj.trend_direction)}`}>
                  {selectedTopicObj.trend_direction} ({selectedTopicObj.recent_growth_pct > 0 ? "+" : ""}{selectedTopicObj.recent_growth_pct}%)
                </span>
                <span className="px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800">
                  Confidence: {selectedTopicObj.confidence_level}
                </span>
                <span className="px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800">
                  {selectedTopicObj.is_trained_forecast ? "Time-series model" : "Heuristic"}
                </span>
                <span className="text-slate-500">
                  Median {formatCompact(selectedTopicObj.median_views)} views
                </span>
              </div>

              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={chartSeries}>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                    <XAxis dataKey="week" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} width={40} />
                    <Tooltip />
                    <Area type="monotone" dataKey="band" fill="#14b8a6" fillOpacity={0.2} stroke="none" name="80% Forecast Band" />
                    <Line type="monotone" dataKey="actual" stroke="#0f766e" strokeWidth={2.2} dot={{ r: 2 }} name="Historical Index" />
                    <Line type="monotone" dataKey="forecast" stroke="#f59e0b" strokeWidth={2.2} strokeDasharray="5 4" dot={{ r: 3 }} name="4-Wk Forecast" />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[11px] text-slate-500 mt-2">{selectedTopicObj.explanation}</p>
            </>
          )}
        </div>

        <div className="card-surface p-5">
          <h3 className="font-semibold text-sm">Influencer Intel — Global TreeSHAP Importance</h3>
          <p className="text-[11px] text-slate-500 mb-3">
            Mean |SHAP| impact on log(views) across held-out future posts (no future features)
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapTop} layout="vertical" margin={{ left: 14, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="name" tick={{ fontSize: 10 }} width={135} />
                <Tooltip />
                <Bar dataKey="value" fill="#6366f1" radius={[0, 5, 5, 0]} name="Mean |SHAP|" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Topic Table */}
      <div className="card-surface p-5 overflow-x-auto">
        <h3 className="font-semibold text-sm mb-3">All Analyzed Content Niches (Data Window: {trendReport.data_window})</h3>
        <table className="w-full text-xs text-left">
          <thead className="text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200 dark:border-slate-800">
            <tr>
              <th className="py-2 pr-3">Topic</th>
              <th className="py-2 pr-3">Direction</th>
              <th className="py-2 pr-3">Recent Δ</th>
              <th className="py-2 pr-3">4-Wk Forecast</th>
              <th className="py-2 pr-3">Posts</th>
              <th className="py-2 pr-3">Method</th>
              <th className="py-2">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
            {topics.map((t) => (
              <tr key={t.topic} className="hover:bg-slate-50 dark:hover:bg-slate-800/40 cursor-pointer" onClick={() => setActiveTopic(t.topic)}>
                <td className="py-2 pr-3 font-medium">{t.topic}</td>
                <td className="py-2 pr-3">
                  <span className={`px-2 py-0.5 rounded-full border text-[10.5px] ${trendBadgeClass(t.trend_direction)}`}>
                    {t.trend_direction}
                  </span>
                </td>
                <td className={`py-2 pr-3 font-mono ${t.recent_growth_pct >= 0 ? "text-emerald-600" : "text-rose-600"}`}>
                  {t.recent_growth_pct > 0 ? "+" : ""}{t.recent_growth_pct}%
                </td>
                <td className="py-2 pr-3 font-mono">
                  {t.forecast_4w_change_pct > 0 ? "+" : ""}{t.forecast_4w_change_pct}%
                </td>
                <td className="py-2 pr-3">{t.total_posts.toLocaleString()}</td>
                <td className="py-2 pr-3 text-[11px] text-slate-500">{t.is_trained_forecast ? "Holt Smoothing" : "Heuristic"}</td>
                <td className="py-2 font-medium">{t.recommendation}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-[11px] text-slate-500 mt-3">{trendReport.freshness_disclosure}</p>
      </div>
    </div>
  );
}

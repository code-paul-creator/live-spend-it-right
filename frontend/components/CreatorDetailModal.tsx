"use client";

import React from "react";
import { X, TrendingUp, TrendingDown, ShieldAlert, ShieldCheck, BarChart3, Info } from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  BarChart,
  Bar,
  Cell,
} from "recharts";
import { formatCompact, formatINR, formatPct, trendBadgeClass, trustBadgeClass } from "@/lib/format";

interface Props {
  creator: any | null;
  onClose: () => void;
  onExclude?: (creatorId: string) => void;
  onAskWhy?: (creatorId: string) => void;
}

export function CreatorDetailModal({ creator, onClose, onExclude, onAskWhy }: Props) {
  if (!creator) return null;

  const audit = creator.audit || {};
  const shapData = (creator.top_shap_drivers || []).map((d: any) => ({
    name: d.label.length > 26 ? d.label.slice(0, 25) + "…" : d.label,
    impact: d.impact_log_views,
    direction: d.direction,
  }));
  const histData = (creator.historical_posts || []).map((p: any) => ({
    date: p.publish_date.slice(5),
    views: p.views,
    er: +(p.engagement_rate * 100).toFixed(2),
  }));

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-sm p-4">
      <div className="card-surface w-full max-w-3xl max-h-[90vh] overflow-y-auto subtle-scroll p-6 relative">
        <button
          onClick={onClose}
          className="absolute right-4 top-4 p-2 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800"
          aria-label="Close creator modal"
        >
          <X className="w-5 h-5" />
        </button>

        <div className="flex flex-wrap items-center gap-3 pr-10">
          <span className="font-mono text-xl font-bold tracking-tight">{creator.creator_id}</span>
          <span className="px-2.5 py-0.5 text-xs font-medium rounded-full bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
            {creator.primary_topic}
          </span>
          <span className="px-2.5 py-0.5 text-xs font-medium rounded-full bg-teal-500/10 text-teal-700 dark:text-teal-300">
            {creator.sim_tier} · Simulated
          </span>
          {audit.trust_assessment && (
            <span className={`px-2.5 py-0.5 text-xs font-medium rounded-full border ${trustBadgeClass(audit.trust_assessment)}`}>
              {audit.trust_assessment}
            </span>
          )}
          {creator.trend_direction && (
            <span className={`px-2.5 py-0.5 text-xs font-medium rounded-full border ${trendBadgeClass(creator.trend_direction)}`}>
              Trend: {creator.trend_direction}
            </span>
          )}
        </div>

        <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
          Anonymized creator ID (real channel identity hidden). Tier and INR fee ({formatINR(creator.sim_price_inr)}/post) are simulated commercial assumptions.
        </p>

        {/* KPI row */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-5">
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60">
            <div className="text-[11px] uppercase tracking-wider text-slate-500">Predicted Views</div>
            <div className="text-lg font-bold mt-0.5">{formatCompact(creator.predicted_views)}</div>
            <div className="text-[11px] text-slate-500">
              80%: {formatCompact(creator.predicted_views_low_80)}–{formatCompact(creator.predicted_views_high_80)}
            </div>
          </div>
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60">
            <div className="text-[11px] uppercase tracking-wider text-slate-500">Pred. Engagement</div>
            <div className="text-lg font-bold mt-0.5">{formatCompact(creator.predicted_engagement)}</div>
            <div className="text-[11px] text-slate-500">ER: {formatPct(creator.predicted_engagement_rate)}</div>
          </div>
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60">
            <div className="text-[11px] uppercase tracking-wider text-slate-500">Cost Efficiency</div>
            <div className="text-lg font-bold mt-0.5">{formatINR(creator.predicted_cpm_inr)} CPM</div>
            <div className="text-[11px] text-slate-500">CPE: {formatINR(creator.predicted_cpe_inr)}</div>
          </div>
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60">
            <div className="text-[11px] uppercase tracking-wider text-slate-500">vs. Hist. Avg</div>
            <div className={`text-lg font-bold mt-0.5 flex items-center gap-1 ${creator.vs_historical_avg_pct >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"}`}>
              {creator.vs_historical_avg_pct >= 0 ? <TrendingUp className="w-4 h-4" /> : <TrendingDown className="w-4 h-4" />}
              {creator.vs_historical_avg_pct > 0 ? "+" : ""}{creator.vs_historical_avg_pct}%
            </div>
            <div className="text-[11px] text-slate-500">{creator.post_count} observed posts</div>
          </div>
        </div>

        {/* Charts grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-5">
          <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800">
            <div className="flex items-center gap-1.5 text-sm font-semibold mb-3">
              <BarChart3 className="w-4 h-4 text-teal-600" />
              Real Historical Post Views
            </div>
            {histData.length > 0 ? (
              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={histData}>
                    <defs>
                      <linearGradient id="crViewsGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#0d9488" stopOpacity={0.35} />
                        <stop offset="95%" stopColor="#0d9488" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                    <XAxis dataKey="date" tick={{ fontSize: 10 }} />
                    <YAxis tickFormatter={(v) => formatCompact(v)} tick={{ fontSize: 10 }} width={46} />
                    <Tooltip formatter={(val: any) => [formatCompact(Number(val)), "Views"]} />
                    <Area type="monotone" dataKey="views" stroke="#0d9488" fill="url(#crViewsGrad)" strokeWidth={2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Limited post history available.</p>
            )}
          </div>

          <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800">
            <div className="flex items-center gap-1.5 text-sm font-semibold mb-3">
              <Info className="w-4 h-4 text-indigo-500" />
              TreeSHAP Prediction Drivers (log views)
            </div>
            {shapData.length > 0 ? (
              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={shapData} layout="vertical" margin={{ left: 10, right: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 10 }} />
                    <YAxis type="category" dataKey="name" tick={{ fontSize: 9.5 }} width={120} />
                    <Tooltip formatter={(val: any) => [Number(val).toFixed(3), "SHAP impact"]} />
                    <Bar dataKey="impact" radius={[0, 4, 4, 0]}>
                      {shapData.map((entry: any, idx: number) => (
                        <Cell key={idx} fill={entry.impact >= 0 ? "#10b981" : "#f43f5e"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="text-xs text-slate-500">No SHAP attributions available.</p>
            )}
          </div>
        </div>

        {/* Campaign Auditor Report */}
        <div className="mt-5 p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/30">
          <div className="flex items-center gap-2 font-semibold text-sm">
            {audit.trust_assessment === "Reliable" ? (
              <ShieldCheck className="w-4 h-4 text-emerald-600" />
            ) : (
              <ShieldAlert className="w-4 h-4 text-amber-600" />
            )}
            Campaign Auditor Assessment ({audit.brand_suitability || "—"}) · Confidence: {audit.audit_confidence || "—"}
          </div>
          {audit.anomaly_indicators && audit.anomaly_indicators.length > 0 ? (
            <ul className="mt-2 space-y-1.5 text-xs text-slate-700 dark:text-slate-300">
              {audit.anomaly_indicators.map((ind: string, i: number) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1 w-1.5 h-1.5 rounded-full bg-amber-500 shrink-0" />
                  <span>
                    <strong>{ind}:</strong> {audit.evidence?.[i] || "Review recommended."}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-xs text-emerald-700 dark:text-emerald-300">
              No unusual variance or brand-safety flags triggered across {creator.post_count} observed historical posts.
            </p>
          )}
          <p className="mt-2 text-[11px] text-slate-500 italic">
            Statistical anomalies indicate patterns worth investigating — never proof of fraudulent engagement.
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2 mt-5 pt-4 border-t border-slate-200 dark:border-slate-800">
          {onAskWhy && (
            <button
              onClick={() => {
                onAskWhy(creator.creator_id);
                onClose();
              }}
              className="px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              Ask Co-Pilot about {creator.creator_id}
            </button>
          )}
          {onExclude && (
            <button
              onClick={() => {
                onExclude(creator.creator_id);
                onClose();
              }}
              className="px-3.5 py-2 text-xs font-medium rounded-lg bg-rose-600 text-white hover:bg-rose-700"
            >
              Remove & Replace Creator
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

"use client";

import React, { useState } from "react";
import { ArrowRight, Sparkles, TrendingUp, Cpu, ShieldCheck, CheckCircle2, Loader2 } from "lucide-react";
import { formatPct } from "@/lib/format";

const DEFAULT_BRIEF =
  "We are launching a sunscreen for college students. We have ₹10 lakh. We want strong awareness, authentic content, and good reach among college students.";

interface Props {
  health: any | null;
  evalReport: any | null;
  generating: boolean;
  onStart: (brief: string) => void;
}

export function LandingView({ health, evalReport, generating, onStart }: Props) {
  const [brief, setBrief] = useState(DEFAULT_BRIEF);
  const t1 = evalReport?.test_1_temporal_holdout;
  const t3 = evalReport?.test_3_uncertainty_calibration;

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 pt-12 pb-20">
      {/* Hero */}
      <div className="text-center space-y-5">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium bg-teal-500/10 text-teal-700 dark:text-teal-300 border border-teal-500/20">
          <Sparkles className="w-3.5 h-3.5" />
          EnCode × Live2.ai Industry Challenge 2027
        </div>

        <h1 className="text-4xl sm:text-6xl font-extrabold tracking-tight leading-[1.08]">
          Stop paying influencers{" "}
          <span className="bg-gradient-to-r from-teal-600 to-emerald-500 bg-clip-text text-transparent">
            before knowing if they perform.
          </span>
        </h1>

        <p className="max-w-2xl mx-auto text-base sm:text-lg text-slate-600 dark:text-slate-400">
          <strong>Spend It Right</strong> turns a plain-English campaign goal and budget into an
          explainable, adjustable, ML-backed spending plan — powered by three collaborating
          specialist agents and exact mathematical optimization.
        </p>
      </div>

      {/* Prominent Natural Language Campaign Box */}
      <div className="mt-10 card-surface p-5 sm:p-6 shadow-lg shadow-teal-950/5 border-teal-500/20">
        <label className="text-xs font-semibold uppercase tracking-wider text-teal-700 dark:text-teal-300">
          Describe your campaign in plain English
        </label>
        <textarea
          value={brief}
          onChange={(e) => setBrief(e.target.value)}
          rows={3}
          className="mt-2 w-full p-3.5 rounded-xl bg-slate-50 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700 text-sm focus:border-teal-500 focus:outline-none resize-none"
          placeholder="Example: We are launching a sunscreen for college students with ₹10 lakh..."
        />
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2 text-[11px] text-slate-500">
            <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5 text-teal-600" /> Real ML model</span>
            <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5 text-teal-600" /> 80% CQR intervals</span>
            <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5 text-teal-600" /> HiGHS MILP optimizer</span>
          </div>
          <button
            onClick={() => onStart(brief)}
            disabled={generating || brief.trim().length < 8}
            className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-700 text-white font-semibold text-sm shadow-sm transition disabled:opacity-50"
          >
            {generating ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Running 3 AI Agents…
              </>
            ) : (
              <>
                Generate ₹10L Spending Plan
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </div>
      </div>

      {/* Live Model Proof Strip */}
      <div className="mt-8 grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="card-surface p-4 text-center">
          <div className="text-2xl font-bold">{health?.dataset_posts ? health.dataset_posts.toLocaleString() : "16,304"}</div>
          <div className="text-[11px] text-slate-500">Real Historical Posts</div>
        </div>
        <div className="card-surface p-4 text-center">
          <div className="text-2xl font-bold">{health?.dataset_creators ? health.dataset_creators.toLocaleString() : "1,421"}</div>
          <div className="text-[11px] text-slate-500">Anonymized Creators</div>
        </div>
        <div className="card-surface p-4 text-center">
          <div className="text-2xl font-bold text-teal-600 dark:text-teal-400">
            {t1?.views_metrics_returning_creators?.r2_log ? t1.views_metrics_returning_creators.r2_log.toFixed(3) : "—"}
          </div>
          <div className="text-[11px] text-slate-500">Holdout Log-R² (Future Posts)</div>
        </div>
        <div className="card-surface p-4 text-center">
          <div className="text-2xl font-bold text-indigo-600 dark:text-indigo-400">
            {t3?.views_cqr_actual_coverage ? formatPct(t3.views_cqr_actual_coverage, 1) : "—"}
          </div>
          <div className="text-[11px] text-slate-500">Realized 80% CQR Coverage</div>
        </div>
      </div>

      {/* Three Specialist Agents */}
      <div className="mt-10 grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="card-surface p-5">
          <div className="w-9 h-9 rounded-xl bg-teal-500/10 text-teal-600 flex items-center justify-center mb-3">
            <TrendingUp className="w-5 h-5" />
          </div>
          <h3 className="font-semibold">1. Trend Scout</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
            Forecasts 4-week topic interest using Holt damped exponential smoothing and flags saturated niches before content goes live.
          </p>
        </div>
        <div className="card-surface p-5">
          <div className="w-9 h-9 rounded-xl bg-indigo-500/10 text-indigo-600 flex items-center justify-center mb-3">
            <Cpu className="w-5 h-5" />
          </div>
          <h3 className="font-semibold">2. Influencer Intel</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
            Real LightGBM + XGBoost ensemble trained chronologically on past posts with Split CQR 80% intervals and native TreeSHAP explanations.
          </p>
        </div>
        <div className="card-surface p-5">
          <div className="w-9 h-9 rounded-xl bg-amber-500/10 text-amber-600 flex items-center justify-center mb-3">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <h3 className="font-semibold">3. Campaign Auditor</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
            Isolation Forest anomaly detection and brand-safety screening with veto power so risky metrics never slip through on raw views alone.
          </p>
        </div>
      </div>

      <p className="mt-8 text-center text-[11px] text-slate-500">
        All creator identities are anonymized (<code>CR-XXXX</code>). Creator fees in INR are explicitly labeled simulated assumptions.
        Anomaly flags indicate review priority — never proven fraud.
      </p>
    </div>
  );
}

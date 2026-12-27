"use client";

import React, { useEffect, useState } from "react";
import {
  Sparkles,
  Sun,
  Moon,
  LayoutDashboard,
  PieChart as PieIcon,
  BrainCircuit,
  HelpCircle,
  BarChart2,
  CheckCircle2,
  Download,
  RefreshCw,
  Trash2,
  Plus,
  Minus,
  AlertTriangle,
  TrendingUp,
  Eye,
  MessageSquare,
  X,
} from "lucide-react";
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
} from "recharts";

import { api } from "@/lib/api";
import { formatCompact, formatINR, formatINRShort, formatPct, trendBadgeClass, trustBadgeClass } from "@/lib/format";
import { LandingView } from "@/components/LandingView";
import { CopilotDrawer } from "@/components/CopilotDrawer";
import { CreatorDetailModal } from "@/components/CreatorDetailModal";
import { AgentsView } from "@/components/AgentsView";
import { EvaluationView } from "@/components/EvaluationView";

type TabId = "recommendations" | "budget" | "agents" | "why" | "evaluation" | "approval";

const CHART_COLORS = ["#0d9488", "#6366f1", "#10b981", "#f59e0b", "#0ea5e9", "#ec4899", "#8b5cf6", "#14b8a6"];

export default function HomePage() {
  const [dark, setDark] = useState(true);
  const [health, setHealth] = useState<any | null>(null);
  const [modelInfo, setModelInfo] = useState<any | null>(null);
  const [evalReport, setEvalReport] = useState<any | null>(null);
  const [campaign, setCampaign] = useState<any | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("recommendations");
  const [generating, setGenerating] = useState(false);
  const [chatSending, setChatSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspectCreator, setInspectCreator] = useState<any | null>(null);
  const [budgetDraft, setBudgetDraft] = useState<number>(1_000_000);
  const [mobileChatOpen, setMobileChatOpen] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    Promise.all([
      api.health().catch(() => null),
      api.modelInfo().catch(() => null),
      api.evaluationReport().catch(() => null),
    ]).then(([h, mi, er]) => {
      if (h) setHealth(h);
      if (mi) setModelInfo(mi);
      if (er) setEvalReport(er);
    });
  }, []);

  const plan = campaign?.active_plan;
  const summary = plan?.summary;

  const handleStartCampaign = async (brief: string) => {
    setError(null);
    setGenerating(true);
    try {
      const cmp = await api.generatePlan(brief);
      setCampaign(cmp);
      setBudgetDraft(cmp.budget_inr);
      setActiveTab("recommendations");
    } catch (e: any) {
      setError(e.message || "Could not generate plan. Is the FastAPI backend running on port 8000?");
    } finally {
      setGenerating(false);
    }
  };

  const handleSendChat = async (message: string) => {
    if (!campaign) return;
    setError(null);
    setChatSending(true);
    try {
      const res = await api.chat(campaign.id, message);
      setCampaign(res.campaign);
      setBudgetDraft(res.campaign.budget_inr);
    } catch (e: any) {
      setError(e.message || "Failed to process instruction.");
    } finally {
      setChatSending(false);
    }
  };

  const handleQuickBudget = async (newBudget: number) => {
    if (!campaign) return;
    setError(null);
    setGenerating(true);
    try {
      const updated = await api.updatePlan({
        campaign_id: campaign.id,
        budget_inr: newBudget,
        change_reason: `Manager updated budget to ${formatINR(newBudget)}`,
      });
      setCampaign(updated);
      setBudgetDraft(updated.budget_inr);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setGenerating(false);
    }
  };

  const handleChangeMode = async (mode: string) => {
    if (!campaign) return;
    setError(null);
    setGenerating(true);
    try {
      const updated = await api.updatePlan({
        campaign_id: campaign.id,
        constraints: { ...campaign.constraints, objective_mode: mode },
        change_reason: `Switched optimization mode to '${mode}'`,
      });
      setCampaign(updated);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setGenerating(false);
    }
  };

  const handleManualPosts = async (creatorId: string, delta: number) => {
    if (!campaign || !plan) return;
    const map: Record<string, number> = {};
    for (const c of plan.selected_creators) {
      map[c.creator_id] = c.posts_allocated;
    }
    const nextVal = Math.max(0, Math.min(3, (map[creatorId] || 0) + delta));
    map[creatorId] = nextVal;
    setError(null);
    try {
      const updated = await api.updatePlan({
        campaign_id: campaign.id,
        manual_creator_posts: map,
        change_reason: `Adjusted deliverables for ${creatorId} to ${nextVal} post(s)`,
      });
      setCampaign(updated);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const handleExcludeCreator = async (creatorId: string) => {
    if (!campaign) return;
    const existing: string[] = campaign.constraints?.excluded_creator_ids || [];
    const next = existing.includes(creatorId) ? existing : [...existing, creatorId];
    setError(null);
    setGenerating(true);
    try {
      const updated = await api.updatePlan({
        campaign_id: campaign.id,
        constraints: { ...campaign.constraints, excluded_creator_ids: next },
        change_reason: `Removed ${creatorId} and re-optimized`,
      });
      setCampaign(updated);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setGenerating(false);
    }
  };

  const handleApprove = async () => {
    if (!campaign) return;
    setError(null);
    try {
      const updated = await api.approve(campaign.id);
      setCampaign(updated);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const openCreatorInspector = async (creatorId: string) => {
    const inPlan = plan?.selected_creators?.find((c: any) => c.creator_id === creatorId);
    if (inPlan) {
      setInspectCreator(inPlan);
      return;
    }
    try {
      const detail = await api.creatorDetail(creatorId);
      setInspectCreator(detail);
    } catch {
      const ns = plan?.not_selected_creators?.find((c: any) => c.creator_id === creatorId);
      if (ns) setInspectCreator(ns);
    }
  };

  const tabs: { id: TabId; label: string; icon: any }[] = [
    { id: "recommendations", label: "Plan & Creators", icon: LayoutDashboard },
    { id: "budget", label: "Budget Split", icon: PieIcon },
    { id: "agents", label: "Agent Intelligence", icon: BrainCircuit },
    { id: "why", label: "Why This Plan?", icon: HelpCircle },
    { id: "evaluation", label: "Evaluation (4 Tests)", icon: BarChart2 },
    { id: "approval", label: "Approve & Export", icon: CheckCircle2 },
  ];

  const pieData = (plan?.selected_creators || []).map((c: any) => ({
    name: c.creator_id,
    value: c.allocated_inr,
    topic: c.primary_topic,
  }));
  const tierData = plan?.tier_breakdown || [];
  const topicData = plan?.topic_breakdown || [];

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/85 dark:bg-slate-950/85 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <button
            onClick={() => setCampaign(null)}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-teal-500 to-emerald-600 text-white flex items-center justify-center shadow-sm">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <div className="font-bold text-sm leading-tight tracking-tight">Spend It Right</div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400">AI Campaign Co-Pilot</div>
            </div>
          </button>

          <div className="flex items-center gap-2">
            {campaign && (
              <>
                <span className="hidden sm:inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-teal-500/10 text-teal-700 dark:text-teal-300 border border-teal-500/20">
                  {formatINR(campaign.budget_inr)}
                </span>
                <span
                  className={`px-2.5 py-1 rounded-full text-[11px] font-semibold uppercase tracking-wide ${
                    campaign.status === "approved"
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-slate-200/80 dark:bg-slate-800 text-slate-700 dark:text-slate-300"
                  }`}
                >
                  {campaign.status}
                </span>
                <button
                  onClick={() => setMobileChatOpen(true)}
                  className="lg:hidden p-2 rounded-lg border border-slate-200 dark:border-slate-800"
                  aria-label="Open Co-Pilot"
                >
                  <MessageSquare className="w-4 h-4" />
                </button>
              </>
            )}
            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300"
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Error Toast */}
      {error && (
        <div className="max-w-[1440px] w-full mx-auto px-4 sm:px-6 pt-3">
          <div className="px-4 py-2.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-700 dark:text-rose-300 text-xs flex items-center justify-between">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="ml-3">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* Main Content */}
      {!campaign ? (
        <main className="flex-1">
          <LandingView
            health={health}
            evalReport={evalReport}
            generating={generating}
            onStart={handleStartCampaign}
          />
          {evalReport && (
            <section className="max-w-5xl mx-auto px-4 sm:px-6 pb-20">
              <h2 className="text-lg font-bold mb-4">Transparent Model Validation (Live Backend Results)</h2>
              <EvaluationView report={evalReport} />
            </section>
          )}
        </main>
      ) : (
        <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left / Center Workspace */}
          <div className="lg:col-span-8 space-y-5 min-w-0">
            {/* Campaign Header Bar */}
            <div className="card-surface p-4 sm:p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="text-[11px] font-mono text-teal-600 dark:text-teal-400">
                    {campaign.id} · {campaign.product_category} · {campaign.target_audience}
                  </div>
                  <h1 className="text-xl font-bold mt-0.5">{campaign.title}</h1>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 line-clamp-2">{campaign.brief}</p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {[600_000, 1_000_000, 1_500_000].map((amt) => (
                    <button
                      key={amt}
                      onClick={() => handleQuickBudget(amt)}
                      disabled={generating}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition ${
                        campaign.budget_inr === amt
                          ? "bg-teal-600 text-white border-teal-600"
                          : "border-slate-200 dark:border-slate-700 hover:border-teal-500"
                      }`}
                    >
                      {formatINRShort(amt)}
                    </button>
                  ))}
                </div>
              </div>

              {/* Objective mode chips */}
              <div className="mt-3 pt-3 border-t border-slate-200/70 dark:border-slate-800/70 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span className="text-slate-500 mr-1">Mode:</span>
                  {[
                    ["balanced", "Balanced"],
                    ["reach", "Prioritize Reach"],
                    ["engagement", "Prioritize Engagement"],
                    ["lower_risk", "Lower Risk"],
                  ].map(([id, label]) => (
                    <button
                      key={id}
                      onClick={() => handleChangeMode(id)}
                      disabled={generating}
                      className={`px-2.5 py-1 rounded-full transition ${
                        campaign.constraints?.objective_mode === id
                          ? "bg-slate-900 text-white dark:bg-white dark:text-slate-900 font-semibold"
                          : "bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="text-[11px] text-slate-500">
                  v{campaign.versions?.length || 1} · {plan?.optimizer_method?.split(" (")[0]}
                </div>
              </div>
            </div>

            {/* KPI Strip */}
            {summary && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="card-surface p-3.5">
                  <div className="text-[10.5px] uppercase tracking-wider text-slate-500">Allocated / Budget</div>
                  <div className="text-lg font-bold mt-0.5">{formatINR(summary.allocated_inr)}</div>
                  <div className="text-[11px] text-emerald-600 dark:text-emerald-400">
                    {summary.utilization_pct}% used · {formatINR(summary.unallocated_inr)} left
                  </div>
                </div>
                <div className="card-surface p-3.5">
                  <div className="text-[10.5px] uppercase tracking-wider text-slate-500">Predicted Views</div>
                  <div className="text-lg font-bold mt-0.5 text-teal-600 dark:text-teal-400">
                    {formatCompact(summary.total_predicted_views)}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    80%: {formatCompact(summary.total_views_low_80)}–{formatCompact(summary.total_views_high_80)}
                  </div>
                </div>
                <div className="card-surface p-3.5">
                  <div className="text-[10.5px] uppercase tracking-wider text-slate-500">Pred. Engagement</div>
                  <div className="text-lg font-bold mt-0.5 text-indigo-600 dark:text-indigo-400">
                    {formatCompact(summary.total_predicted_engagement)}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    ER: {formatPct(summary.blended_engagement_rate)}
                  </div>
                </div>
                <div className="card-surface p-3.5">
                  <div className="text-[10.5px] uppercase tracking-wider text-slate-500">Cost Efficiency</div>
                  <div className="text-lg font-bold mt-0.5">{formatINR(summary.estimated_cpm_inr)} CPM</div>
                  <div className="text-[11px] text-slate-500">
                    CPE: {formatINR(summary.estimated_cpe_inr)} · {summary.creators_selected} creators
                  </div>
                </div>
              </div>
            )}

            {/* Tabs */}
            <div className="flex gap-1.5 overflow-x-auto pb-1 subtle-scroll">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap transition ${
                      active
                        ? "bg-teal-600 text-white shadow-sm"
                        : "card-surface hover:border-teal-500/50 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {/* Active Tab Body */}
            {activeTab === "recommendations" && plan && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                  <span>
                    Showing <strong>{plan.selected_creators.length}</strong> selected anonymized creators ·{" "}
                    {summary.emerging_creators_count} emerging (Nano/Micro) ·{" "}
                    {summary.blocked_by_auditor_total} blocked dataset-wide by Auditor
                  </span>
                  <span className="italic">Prices are simulated INR assumptions</span>
                </div>

                <div className="space-y-3">
                  {plan.selected_creators.map((c: any) => (
                    <div key={c.creator_id} className="card-surface p-4 hover:border-teal-500/40 transition">
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="space-y-1.5 min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <button
                              onClick={() => openCreatorInspector(c.creator_id)}
                              className="font-mono font-bold text-sm text-teal-700 dark:text-teal-300 hover:underline"
                            >
                              {c.creator_id}
                            </button>
                            <span className="px-2 py-0.5 rounded-full text-[10.5px] bg-slate-100 dark:bg-slate-800">
                              {c.primary_topic}
                            </span>
                            <span className="px-2 py-0.5 rounded-full text-[10.5px] bg-indigo-500/10 text-indigo-700 dark:text-indigo-300">
                              {c.sim_tier}
                            </span>
                            <span className={`px-2 py-0.5 rounded-full text-[10.5px] border ${trustBadgeClass(c.audit.trust_assessment)}`}>
                              {c.audit.trust_assessment}
                            </span>
                            <span className={`px-2 py-0.5 rounded-full text-[10.5px] border ${trendBadgeClass(c.trend_direction)}`}>
                              {c.trend_direction}
                            </span>
                            {c.emerging_creator && (
                              <span className="px-2 py-0.5 rounded-full text-[10.5px] bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-medium">
                                Emerging Star
                              </span>
                            )}
                          </div>
                          <p className="text-xs text-slate-600 dark:text-slate-300">{c.selection_reason}</p>
                        </div>

                        <div className="text-right shrink-0">
                          <div className="font-bold text-base">{formatINR(c.allocated_inr)}</div>
                          <div className="text-[11px] text-slate-500">
                            {c.budget_share_pct}% of budget · Sim. {formatINR(c.sim_price_inr)}/post
                          </div>
                        </div>
                      </div>

                      <div className="mt-3 pt-3 border-t border-slate-200/70 dark:border-slate-800/70 grid grid-cols-2 sm:grid-cols-5 gap-3 items-center text-xs">
                        <div>
                          <div className="text-[10px] uppercase text-slate-500">Pred. Views (80% CQR)</div>
                          <div className="font-semibold">{formatCompact(c.expected_total_views)}</div>
                          <div className="text-[10.5px] text-slate-500">
                            {formatCompact(c.expected_views_low_80)}–{formatCompact(c.expected_views_high_80)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-slate-500">Pred. Engagement</div>
                          <div className="font-semibold">{formatCompact(c.expected_total_engagement)}</div>
                          <div className="text-[10.5px] text-slate-500">ER {formatPct(c.predicted_engagement_rate)}</div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-slate-500">CPM / CPE</div>
                          <div className="font-semibold">{formatINR(c.predicted_cpm_inr)}</div>
                          <div className="text-[10.5px] text-slate-500">CPE {formatINR(c.predicted_cpe_inr)}</div>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            onClick={() => handleManualPosts(c.creator_id, -1)}
                            className="p-1 rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                            title="Decrease posts"
                          >
                            <Minus className="w-3 h-3" />
                          </button>
                          <span className="font-mono text-xs px-1.5">{c.posts_allocated} post{c.posts_allocated > 1 ? "s" : ""}</span>
                          <button
                            onClick={() => handleManualPosts(c.creator_id, 1)}
                            className="p-1 rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                            title="Increase posts"
                          >
                            <Plus className="w-3 h-3" />
                          </button>
                        </div>
                        <div className="flex items-center justify-end gap-1.5">
                          <button
                            onClick={() => openCreatorInspector(c.creator_id)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-slate-100 dark:bg-slate-800 hover:bg-teal-500/15 hover:text-teal-700 dark:hover:text-teal-300"
                          >
                            <Eye className="w-3 h-3" /> SHAP & Audit
                          </button>
                          <button
                            onClick={() => handleExcludeCreator(c.creator_id)}
                            className="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-500/10"
                            title="Remove & replace"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeTab === "budget" && plan && (
              <div className="space-y-4">
                <div className="card-surface p-5">
                  <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                    <div>
                      <h3 className="font-semibold text-sm">Interactive Budget Recalculation</h3>
                      <p className="text-[11px] text-slate-500">Slide to test any budget (or tell the Co-Pilot in chat).</p>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-bold text-sm">{formatINR(budgetDraft)}</span>
                      <button
                        onClick={() => handleQuickBudget(budgetDraft)}
                        disabled={generating || budgetDraft === campaign.budget_inr}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold bg-teal-600 text-white hover:bg-teal-700 disabled:opacity-40"
                      >
                        <RefreshCw className={`w-3.5 h-3.5 ${generating ? "animate-spin" : ""}`} />
                        Recalculate
                      </button>
                    </div>
                  </div>
                  <input
                    type="range"
                    min={100_000}
                    max={2_500_000}
                    step={50_000}
                    value={budgetDraft}
                    onChange={(e) => setBudgetDraft(Number(e.target.value))}
                    className="w-full accent-teal-600"
                  />
                  <div className="flex justify-between text-[10.5px] text-slate-500 mt-1">
                    <span>₹1L</span><span>₹6L</span><span>₹10L (Default)</span><span>₹15L</span><span>₹25L</span>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="card-surface p-5">
                    <h3 className="font-semibold text-sm mb-3">Spend by Creator (INR)</h3>
                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={pieData}
                            dataKey="value"
                            nameKey="name"
                            innerRadius={55}
                            outerRadius={90}
                            paddingAngle={2}
                          >
                            {pieData.map((_: any, i: number) => (
                              <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                            ))}
                          </Pie>
                          <Tooltip formatter={(val: any) => formatINR(Number(val))} />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                  <div className="card-surface p-5">
                    <h3 className="font-semibold text-sm mb-3">Spend by Niche & Expected Views</h3>
                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={topicData}>
                          <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                          <XAxis dataKey="topic" tick={{ fontSize: 10 }} />
                          <YAxis tickFormatter={(v) => formatINRShort(v)} tick={{ fontSize: 10 }} width={58} />
                          <Tooltip formatter={(val: any) => formatINR(Number(val))} />
                          <Bar dataKey="allocated_inr" fill="#0d9488" radius={[6, 6, 0, 0]} name="Allocated INR" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                <div className="card-surface p-5">
                  <h3 className="font-semibold text-sm mb-3">Creator Tier Distribution (Simulated Tiers)</h3>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {tierData.map((t: any) => (
                      <div key={t.tier} className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60">
                        <div className="text-xs font-semibold">{t.tier}</div>
                        <div className="text-lg font-bold mt-0.5">{formatINRShort(t.allocated_inr)}</div>
                        <div className="text-[11px] text-slate-500">
                          {t.creators} creator(s) · {formatCompact(t.expected_views)} views
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {activeTab === "agents" && plan && (
              <AgentsView
                plan={plan}
                modelInfo={modelInfo}
                onInspectCreator={openCreatorInspector}
              />
            )}

            {activeTab === "why" && plan && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="card-surface p-5">
                    <h3 className="font-semibold text-sm text-emerald-700 dark:text-emerald-300 flex items-center gap-1.5 mb-2.5">
                      <TrendingUp className="w-4 h-4" /> Strongest Opportunities
                    </h3>
                    <ul className="space-y-2 text-xs text-slate-700 dark:text-slate-300 list-disc list-inside">
                      {plan.why_this_plan.strongest_opportunities.map((x: string, i: number) => <li key={i}>{x}</li>)}
                    </ul>
                  </div>
                  <div className="card-surface p-5">
                    <h3 className="font-semibold text-sm text-amber-700 dark:text-amber-300 flex items-center gap-1.5 mb-2.5">
                      <AlertTriangle className="w-4 h-4" /> Main Risks & Uncertainty
                    </h3>
                    <ul className="space-y-2 text-xs text-slate-700 dark:text-slate-300 list-disc list-inside">
                      {plan.why_this_plan.main_risks.map((x: string, i: number) => <li key={i}>{x}</li>)}
                    </ul>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="card-surface p-5">
                    <h3 className="font-semibold text-sm mb-2">Trade-Offs & Assumptions</h3>
                    <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-400 list-disc list-inside">
                      {[...plan.why_this_plan.tradeoffs, ...plan.why_this_plan.assumptions].map((x: string, i: number) => <li key={i}>{x}</li>)}
                    </ul>
                  </div>
                  <div className="card-surface p-5">
                    <h3 className="font-semibold text-sm mb-2">What Could Invalidate This Plan?</h3>
                    <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-400 list-disc list-inside">
                      {plan.why_this_plan.what_could_invalidate.map((x: string, i: number) => <li key={i}>{x}</li>)}
                    </ul>
                  </div>
                </div>

                {/* Not Selected Creators */}
                <div className="card-surface p-5 overflow-x-auto">
                  <h3 className="font-semibold text-sm mb-3">Creators NOT Selected (Blocked by Auditor & Runner-Ups)</h3>
                  <table className="w-full text-xs text-left">
                    <thead className="text-[10.5px] uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
                      <tr>
                        <th className="py-2 pr-3">Creator</th>
                        <th className="py-2 pr-3">Niche / Tier</th>
                        <th className="py-2 pr-3">Pred. Views</th>
                        <th className="py-2 pr-3">Trust</th>
                        <th className="py-2">Reason Not Selected</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                      {plan.not_selected_creators.map((ns: any) => (
                        <tr key={ns.creator_id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                          <td className="py-2 pr-3">
                            <button
                              onClick={() => openCreatorInspector(ns.creator_id)}
                              className="font-mono font-bold text-teal-700 dark:text-teal-300 hover:underline"
                            >
                              {ns.creator_id}
                            </button>
                          </td>
                          <td className="py-2 pr-3 whitespace-nowrap">{ns.primary_topic} · {ns.sim_tier}</td>
                          <td className="py-2 pr-3 font-mono">{formatCompact(ns.predicted_views)}</td>
                          <td className="py-2 pr-3">
                            <span className={`px-2 py-0.5 rounded-full text-[10px] border ${trustBadgeClass(ns.trust_assessment)}`}>
                              {ns.trust_assessment}
                            </span>
                          </td>
                          <td className="py-2 text-slate-600 dark:text-slate-400">{ns.reason_not_selected}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {activeTab === "evaluation" && <EvaluationView report={evalReport} />}

            {activeTab === "approval" && plan && (
              <div className="card-surface p-6 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-bold">Final Campaign Plan Review & Approval</h2>
                    <p className="text-xs text-slate-500">
                      The marketing manager retains full decision authority. No real payments or outreach occur.
                    </p>
                  </div>
                  <span
                    className={`px-3 py-1 rounded-full text-xs font-semibold uppercase ${
                      campaign.status === "approved"
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {campaign.status === "approved" ? "Approved" : "Pending Manager Approval"}
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 p-4 rounded-xl bg-slate-50 dark:bg-slate-800/50">
                  <div><div className="text-[11px] text-slate-500">Final Budget</div><div className="font-bold">{formatINR(summary.budget_inr)}</div></div>
                  <div><div className="text-[11px] text-slate-500">Total Allocated</div><div className="font-bold text-teal-600">{formatINR(summary.allocated_inr)}</div></div>
                  <div><div className="text-[11px] text-slate-500">Deliverables</div><div className="font-bold">{summary.total_deliverables_posts} posts / {summary.creators_selected} creators</div></div>
                  <div><div className="text-[11px] text-slate-500">Est. Views (80%)</div><div className="font-bold">{formatCompact(summary.total_predicted_views)}</div></div>
                </div>

                <div className="flex flex-wrap gap-3">
                  <button
                    onClick={handleApprove}
                    disabled={campaign.status === "approved"}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold transition disabled:opacity-60"
                  >
                    <CheckCircle2 className="w-4 h-4" />
                    {campaign.status === "approved" ? "Plan Approved" : "Approve Spending Plan"}
                  </button>
                  <a
                    href={api.exportPdfUrl(campaign.id)}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-sm font-semibold transition"
                  >
                    <Download className="w-4 h-4" />
                    Export Campaign PDF
                  </a>
                </div>

                {/* Version history */}
                {campaign.versions?.length > 0 && (
                  <div className="pt-4 border-t border-slate-200 dark:border-slate-800">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">Plan Revision History</h3>
                    <div className="space-y-1.5 text-xs">
                      {campaign.versions.map((v: any) => (
                        <div key={v.version_num} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-800/40">
                          <span><strong>v{v.version_num}</strong> · {v.change_reason}</span>
                          <span className="font-mono text-slate-500">
                            {formatINR(v.budget_inr)} · {formatCompact(v.summary?.total_predicted_views || 0)} views
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right Persistent Co-Pilot (Desktop) */}
          <div className="hidden lg:block lg:col-span-4">
            <CopilotDrawer
              messages={campaign.messages || []}
              sending={chatSending}
              onSend={handleSendChat}
            />
          </div>
        </main>
      )}

      {/* Mobile Co-Pilot Overlay */}
      {mobileChatOpen && campaign && (
        <div className="fixed inset-0 z-50 lg:hidden bg-slate-950/60 backdrop-blur-sm p-3 flex flex-col">
          <div className="flex justify-end mb-2">
            <button
              onClick={() => setMobileChatOpen(false)}
              className="p-2 rounded-full bg-white dark:bg-slate-800 shadow"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="flex-1 min-h-0">
            <CopilotDrawer
              messages={campaign.messages || []}
              sending={chatSending}
              onSend={handleSendChat}
            />
          </div>
        </div>
      )}

      {/* Creator Inspector Modal */}
      <CreatorDetailModal
        creator={inspectCreator}
        onClose={() => setInspectCreator(null)}
        onExclude={campaign ? handleExcludeCreator : undefined}
        onAskWhy={
          campaign
            ? (cid) => handleSendChat(`Why not ${cid}?`)
            : undefined
        }
      />
    </div>
  );
}

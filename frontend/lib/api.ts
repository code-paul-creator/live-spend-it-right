export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

async function req<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers || {}),
    },
  });
  if (!res.ok) {
    let msg = `API Error (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => req<any>("/api/health"),
  modelInfo: () => req<any>("/api/model/info"),
  evaluationReport: () => req<any>("/api/evaluation/report"),
  listCampaigns: () => req<any[]>("/api/campaigns"),
  getCampaign: (id: string) => req<any>(`/api/campaigns/${id}`),
  generatePlan: (brief: string, budget_inr?: number) =>
    req<any>("/api/campaign/generate-plan", {
      method: "POST",
      body: JSON.stringify({ brief, budget_inr }),
    }),
  updatePlan: (payload: {
    campaign_id: string;
    budget_inr?: number;
    weights?: Record<string, number>;
    constraints?: Record<string, any>;
    manual_creator_posts?: Record<string, number>;
    change_reason?: string;
  }) =>
    req<any>("/api/campaign/update-plan", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  chat: (campaign_id: string, message: string) =>
    req<{ reply: string; action: any; campaign: any }>("/api/campaign/chat", {
      method: "POST",
      body: JSON.stringify({ campaign_id, message }),
    }),
  approve: (campaign_id: string) =>
    req<any>("/api/campaign/approve", {
      method: "POST",
      body: JSON.stringify({ campaign_id }),
    }),
  exportPdfUrl: (campaign_id: string) =>
    `${API_BASE}/api/campaign/export?campaign_id=${encodeURIComponent(campaign_id)}`,
  creatorDetail: (creator_id: string) => req<any>(`/api/creators/${creator_id}`),
  campaignAuditor: (target_topics?: string[]) =>
    req<any>("/api/agents/campaign-auditor", {
      method: "POST",
      body: JSON.stringify({ target_topics, limit: 30 }),
    }),
};

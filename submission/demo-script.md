# Two-Minute Demo Video Script & Storyboard

**Product:** Spend It Right — AI Campaign Co-Pilot  
**Target Runtime:** 120 seconds (2:00)  
**Format:** Live screen recording of the working local/deployed web app (NOT slides pretending to be software)

---

## Scene-by-Scene Storyboard & Narration

### Scene 1 (0:00 – 0:15) — The Problem & Hook
- **On screen:** Spend It Right Landing Page (dark mode). Slow cursor highlight over the headline *"Stop paying influencers before knowing if they perform."* and the live metric strip (`16,304 Real Historical Posts`, `1,421 Anonymized Creators`, `0.617 Log-R²`, `79.9% CQR Coverage`).
- **On-screen text overlay:** `Spend It Right · EnCode × Live2.ai 2027`
- **Narration:** *"Brands spend lakhs on influencers before knowing whether their content will actually perform. Follower counts mislead, trends fade, and spreadsheets can't explain trade-offs. Meet Spend It Right — an AI campaign co-pilot that turns a simple goal into an explainable, ML-backed spending plan."*

### Scene 2 (0:15 – 0:35) — Plain-English Brief & ₹10 Lakh Plan
- **On screen:** Highlight the pre-filled sunscreen brief (*"We are launching a sunscreen for college students. We have ₹10 lakh..."*). Click **Generate ₹10L Spending Plan**. Show the workspace populate with KPIs (`₹9,99,000 / ₹10,00,000 allocated`, `5.73M predicted views`, `80% CQR range`, `484k engagement`, `₹174 CPM`, `6 anonymized creators`).
- **On-screen text overlay:** `No complex forms · Instant HiGHS MILP Optimization`
- **Narration:** *"No lengthy forms. I just tell it: we're launching a sunscreen for college students with ten lakh rupees. In seconds, it parses the audience, runs three specialist AI agents, and builds a 99.9% utilized spending plan — predicting 5.7 million views with calibrated 80% uncertainty ranges, all using anonymized creator IDs and clearly labeled simulated INR pricing."*

### Scene 3 (0:35 – 1:00) — Three Specialist Agents & Disagreement Resolution
- **On screen:** Click **Agent Intelligence** tab. Briefly show **Trend Scout** (Holt damped 4-week forecast chart for *College & Education*), **Influencer Intel** (global TreeSHAP chart), and pause on **Agent Disagreements** highlighting `CR-1406` (`VETOED` — 2.76M predicted views, but Campaign Auditor flagged an Isolation Forest anomaly).
- **On-screen text overlay:** `Auditor Veto Power · Anomalies ≠ Proven Fraud`
- **Narration:** *"Behind the scenes, three agents collaborate. Trend Scout forecasts four-week topic momentum. Influencer Intel runs a trained LightGBM plus XGBoost ensemble with exact TreeSHAP explanations. And Campaign Auditor checks statistical anomalies using Isolation Forest — vetoing high-reach creator CR-1406 when risk flags fire. Notice we treat anomalies as review signals, never accusations of fraud."*

### Scene 4 (1:00 – 1:25) — Explainability & Creator Drill-Down
- **On screen:** Return to **Plan & Creators**, click **SHAP & Audit** on a selected creator (e.g., `CR-0858`). Show real historical post views chart, TreeSHAP positive/negative drivers, and Campaign Auditor status. Close modal and briefly open **Budget Split** + **Why This Plan?**.
- **On-screen text overlay:** `Every Rupee Explained · Real ML Predictions`
- **Narration:** *"Every recommendation answers 'why?' Clicking any creator reveals their real historical posts, TreeSHAP drivers explaining the exact forecast, and risk evidence. The 'Why This Plan' view transparently lists trade-offs, rejected creators, and what could prove the forecast wrong."*

### Scene 5 (1:25 – 1:45) — Challenge & Live Budget Cut (₹10L → ₹6L)
- **On screen:** In the right-hand **AI Campaign Co-Pilot** panel, click *"Why not this creator?"* — show the grounded explanation citing `CR-1406` and Isolation Forest evidence. Next, send *"Cut the budget to ₹6,00,000."* Watch the plan recalculate live (`₹6,00,000 allocated`, `4 creators`, `3.73M views`, `₹161 CPM`).
- **On-screen text overlay:** `Natural Language Re-Optimization · ₹10L → ₹6L`
- **Narration:** *"Now I challenge the co-pilot: 'Why not this creator?' It cites exact model and audit evidence. Then I say: 'Cut the budget to six lakh.' Instantly, the MILP optimizer recalculates a fresh plan — four reliable creators, zero budget overrun, and updated uncertainty ranges."*

### Scene 6 (1:45 – 2:00) — Validation, Approval & PDF Export
- **On screen:** Flash the **Evaluation (4 Tests)** tab (`79.9%` CQR coverage, `+43.2%` engagement vs follower proxy), then switch to **Approve & Export**, click **Approve Spending Plan**, and click **Export Campaign PDF**.
- **On-screen text overlay:** `4 Honest Validation Tests · Manager Keeps Final Control`
- **Narration:** *"Validated across four honest out-of-sample tests — including 79.9% realized 80% interval coverage and 30% lower cost-per-engagement than a follower proxy. The manager stays in control, approves the final plan, and exports a board-ready PDF. Spend It Right — smarter influencer budgets, backed by real ML."*

---

## Screen Recording Checklist

1. Start backend: `uvicorn backend.app.main:app --port 8000`
2. Start frontend: `npm --prefix frontend run dev`
3. Open `http://localhost:3000` at **1920×1080** (100% zoom, browser chrome minimized).
4. Record with OBS / QuickTime Screen Recording (clean desktop audio + voiceover).
5. Verify zero personal names, real creator handles, or API keys appear on screen.
6. Export MP4 (H.264, 1080p, 30 fps) under 2:00 duration.

# Spend It Right — AI Influencer Campaign Co-Pilot

An AI-powered influencer marketing co-pilot that uses trained ML models and three specialist agents to predict creator performance, detect suspicious metrics, and optimize campaign budgets with explainable recommendations.

- **Challenge:** EnCode × Live2.ai Industry Challenge 2027
- **GitHub Repository:** https://github.com/code-paul-creator/live-spend-it-right.git
- **Stack:** Next.js 14 (TypeScript, Tailwind CSS, Recharts) · FastAPI (Python 3.13, SQLAlchemy, Pydantic) · LightGBM + XGBoost + Split CQR + TreeSHAP · Statsmodels Holt Smoothing · Scikit-learn Isolation Forest · SciPy HiGHS MILP · ReportLab PDF

---

## What Makes It Real (Not a Mockup or Chatbot)

1. **Real Public Historical Data:** 37,352 raw daily YouTube India trending rows (`CC0: Public Domain`) cleaned and deduplicated into **16,304 unique posts** across **1,421 anonymized creators (`CR-0001`–`CR-1421`)** (`2017-05-28` → `2018-06-13`). Zero raw channel names retained.
2. **Trained ML Model (`influencer-intel-v1.0`):** Leakage-safe LightGBM + XGBoost ensemble with **Mondrian Split Conformalized Quantile Regression (80% CQR intervals)** and exact native **TreeSHAP** drivers.
3. **Three Specialist Agents + Veto Power:**
   - **Trend Scout:** Holt damped exponential smoothing (4-week forecasts + confidence bands + decline-before-publish alerts).
   - **Influencer Intel:** Real trained ML predictions, momentum trajectory, emerging creator discovery.
   - **Campaign Auditor:** Isolation Forest anomaly detection + statistical variance + brand-safety rules. **Can veto or penalize** Intel/Trend recommendations.
4. **HiGHS MILP Budget Optimizer:** Directly consumes ML predictions, CQR uncertainty, and Auditor multipliers to allocate any budget (default `₹10,00,000`; live recalculation to `₹6,00,000` or any valid budget) without ever exceeding the cap.
5. **Natural-Language Co-Pilot:** Understands plain-English briefs and follow-ups (*"Why not this creator?"*, *"Cut the budget to ₹6,00,000."*, *"Increase our focus on smaller creators."*, *"Remove creators with suspicious engagement."*, *"Show me a lower-risk alternative."*) without fabricating numbers.

---

## Honest Evaluation Summary (Temporal Holdout: `2018-04-24` → `2018-06-13`, `n = 3,261`)

- **Test 1 (Temporal Holdout, Returning Creators, `n=3,160`):** `R²(log) = 0.6172`, `RMSE(log) = 0.8084`, `MAE(log) = 0.5987`, `Median APE = 41.4%`.
- **Test 2 (vs. Creator Recent-3 Avg):** Ensemble beats baseline by **−8.5% log-RMSE** (`0.8084` vs `0.8831`) and **+0.074 log-R²**. *(LLM baseline marked `NOT_RUN_NO_API_KEY`; runnable via `ml/evaluation/run_llm_baseline.py`.)*
- **Test 3 (80% Split CQR Calibration):** Realized coverage = **`79.91%`** (views) and **`81.48%`** (engagement) vs `80.0%` target.
- **Test 4 (₹10L Historical Backtest vs. Most-Followed Proxy):** **+43.2% more actual engagement**, **3.2× engagement rate (`5.00%` vs `1.54%`)**, **−30.0% lower CPE (`₹2.80` vs `₹4.00`)** — trading off passive raw views (`−55.8%`). *Not causal proof of paid lift.*

Full details in [`docs/evaluation-report.md`](docs/evaluation-report.md).

---

## Quick Start (Local)

```bash
# 1. Create virtualenv & install Python dependencies
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. (Optional — artifacts are already trained & saved!) Reproduce ML pipeline
python ml/preprocessing/download_data.py
python ml/preprocessing/preprocess.py
python ml/training/train_models.py

# 3. Start FastAPI backend (port 8000)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. In a second terminal, install & start Next.js frontend (port 3000)
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** · API Docs: **http://localhost:8000/docs** · Health Check: **http://localhost:8000/api/health**

## Run Automated Tests

```bash
pytest -v tests/test_spend_it_right.py
```

## Deployment Instructions

- **Backend (Render):** Connect repo → Blueprint auto-detects `render.yaml` → set `DATABASE_URL` (Supabase/Render Postgres) and `CORS_ORIGINS` (your Vercel URL).
- **Frontend (Vercel):** Import repo → set Root Directory to `frontend` → set env var `NEXT_PUBLIC_API_URL=https://<your-render-api>.onrender.com`.
- **Database (Supabase / PostgreSQL):** Copy Postgres URI into `DATABASE_URL` (SQLite is used automatically as zero-config local fallback).

## Publish to GitHub (Commands for Owner)

```bash
cd live-spend-it-right
git init -b main
git add .
git commit -m "Initial release: Spend It Right AI Campaign Co-Pilot"
git remote add origin https://github.com/code-paul-creator/live-spend-it-right.git
git push -u origin main
```

---

## Repository Map

```text
live-spend-it-right/
├── frontend/          # Next.js 14 + TypeScript + Tailwind + Recharts UI
├── backend/           # FastAPI API, 3 specialist agents, HiGHS optimizer, SQLAlchemy, PDF export
├── ml/                # Download, preprocess, leakage-safe features, training, artifacts
├── docs/              # Architecture, data sources, model card, evaluation, methodology, limitations
├── submission/        # 5-page presentation.pdf, demo-script.md, presentation builder
├── tests/             # End-to-end & ML integrity pytest suite
├── render.yaml        # Render deployment blueprint
└── .env.example       # Safe environment variable template
```

## Key Disclosures

- Creator IDs (`CR-XXXX`) are anonymized; zero real creator names or contact details are exposed.
- Creator tiers and INR fees are **simulated commercial assumptions** labeled throughout the app and PDF exports.
- Statistical anomaly flags indicate review priority — **never** proof of fraud.
- Live deployment URL: *Pending user deployment to Vercel & Render (local build & API fully verified).*

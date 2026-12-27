# System Architecture — Spend It Right

**Repository:** `https://github.com/code-paul-creator/live-spend-it-right.git`  
**Challenge:** EnCode × Live2.ai Industry Challenge 2027

## 1. High-Level Architecture Diagram

```mermaid
flowchart LR
    U["Marketing Manager\n(Plain English Brief)"] --> FE["Next.js 14 Frontend\n(TypeScript · Tailwind · Recharts)"]
    FE -->|REST JSON| API["FastAPI Backend\n(Pydantic Validation · SQLAlchemy)"]
    API --> NLP["Intent & Co-Pilot Engine\n(Deterministic + Optional LLM Polish)"]
    NLP --> DE["Central Decision Engine\n& Conflict Resolver"]

    subgraph Agents["Three Specialist AI Agents"]
        A1["Agent 1: Trend Scout\nHolt Damped Smoothing"]
        A2["Agent 2: Influencer Intel\nLightGBM + XGBoost + CQR + TreeSHAP"]
        A3["Agent 3: Campaign Auditor\nIsolation Forest + Brand Safety Rules"]
    end

    DE --> A1
    DE --> A2
    DE --> A3
    A1 --> OPT["HiGHS MILP Budget Optimizer\n(scipy.optimize.milp)"]
    A2 --> OPT
    A3 -->|Veto / Risk Multiplier| OPT
    OPT --> DB[("PostgreSQL / SQLite\nCampaigns · Versions · Messages")]
    OPT --> PDF["ReportLab PDF Exporter"]
    API --> DB
    API --> PDF
```

## 2. Data Ingestion & ML Training Flow

```mermaid
flowchart TD
    R["Public CC0 Dataset\n(INvideos.csv · 37,352 rows)"] --> P["preprocess.py\nDedup · Clean · SHA-256 Anonymize"]
    P --> D["posts_anonymized.csv\n16,304 unique posts · 1,421 CR-XXXX"]
    D --> F["feature_engineering.py\n49 strictly causal past-only features"]
    F --> S["Chronological Split\n65% Train | 15% CQR Cal | 20% Test"]
    S --> M["Train LightGBM + XGBoost + Ridge\nQuantile q10/q90 + Split CQR"]
    M --> A["ml/artifacts/\ninfluencer_intel_bundle.joblib\nevaluation_report.json"]
    A --> API["Loaded into FastAPI on Startup"]
```

## 3. Request Journey (₹10 Lakh → ₹6 Lakh Demo)

1. Manager enters plain-English brief in the Next.js workspace.
2. `POST /api/campaign/generate-plan` parses budget (`₹10,00,000`), product category (`Skincare & Beauty`), target audience (`college students`), and content niches.
3. **Trend Scout** computes 4-week Holt damped forecasts for all 12 niches and flags declining topics.
4. **Influencer Intel** executes real ensemble inference (`0.45 * LightGBM + 0.55 * XGBoost` for views; `0.50 / 0.50` for engagement), Split Mondrian CQR 80% intervals, and exact native TreeSHAP drivers.
5. **Campaign Auditor** runs multivariate Isolation Forest + statistical rules + brand-safety checks, retaining **veto power** over Intel & Trend Scout.
6. **Decision Engine** resolves disagreements (e.g., vetoing `CR-1406` despite 2.76M predicted views) and logs transparent evidence.
7. **HiGHS MILP Optimizer** selects optimal creators & deliverable counts strictly respecting budget, concentration cap (`≤28%`), and diminishing returns.
8. Follow-up `POST /api/campaign/chat` (`"Why not this creator?"`, `"Cut the budget to ₹6,00,000."`) cites real evidence or triggers full re-optimization, persisting a new version in SQLite/PostgreSQL.
9. Manager reviews, approves (`POST /api/campaign/approve`), and exports a PDF briefing (`GET /api/campaign/export`).

## 4. Database Schema

- **`campaigns`**: `id`, `title`, `brief`, `budget_inr`, `objective`, `product_category`, `target_audience`, `status`, `parsed_intent_json`, `constraints_json`, `weights_json`, `active_plan_json`, `created_at`, `updated_at`, `approved_at`.
- **`campaign_messages`**: `id`, `campaign_id`, `role`, `content`, `metadata_json`, `created_at`.
- **`plan_versions`**: `id`, `campaign_id`, `version_num`, `budget_inr`, `change_reason`, `plan_json`, `created_at`.

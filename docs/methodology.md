# Methodology — Decision Engine & Optimization

## Central Decision Framework

The central decision engine reconciles all three specialist agents before passing candidates to the HiGHS Mixed-Integer Linear Programming (MILP) optimizer.

Default configurable utility weights (documented heuristic utility — **not** scientific probabilities):

| Factor | Default Weight | Source Agent |
|---|---:|---|
| Predicted Performance (`log(views + w_e * eng)`) | `0.34` | Influencer Intel (ML) |
| Metric Reliability (`1 - severity`) | `0.22` | Campaign Auditor |
| Brand Suitability (`topic overlap + youth/skin flags`) | `0.20` | Campaign Auditor |
| Trend Opportunity (`momentum + 4w forecast - decline risk`) | `0.16` | Trend Scout |
| Cost Efficiency (`impact / simulated INR`) | `0.08` | Derived from ML + Simulated Fee |
| Uncertainty Penalty (`CQR half-width`) | `−0.22 × 0.45` | Influencer Intel (CQR) |

## Auditor Veto & Risk Multiplier

- `High Risk` (brand-safety keyword flag or `severity ≥ 0.52`): **Blocked by default** (`risk_penalty_multiplier = 0.25`). Neither Trend Scout nor Influencer Intel can override this automatically.
- `Review Suggested` (Isolation Forest anomaly or `severity ≥ 0.22`): Eligible only with reduced utility (`0.45–0.85×`) unless the manager asks to exclude flagged creators.
- `Limited History` (`<3` posts): Mild penalty (`0.78×`) with explicit Low audit confidence.
- `Reliable`: Full weight (`1.00×`).

## HiGHS MILP Optimization Formulation

- **Variables:** Binary `z_{i,k}` indicating whether creator `i` receives their `k`-th deliverable post (`k ∈ {1..max_posts_cap}`, default max 2).
- **Ordering constraints:** `z_{i,k} ≤ z_{i,k-1}` (repeat posts apply diminishing marginal returns: `100%`, `84%`, `72%` utility; organic delivery saturation: `100%`, `90%`, `82%`).
- **Budget constraint:** `∑ price_i · z_{i,k} ≤ usable_budget` (never exceeds campaign budget).
- **Concentration cap:** Per-creator allocation capped at `≤28%` of budget (configurable) to avoid over-concentrating spend in one creator.
- **Pinned/Excluded constraints:** Honor manual manager overrides and conversational exclusions.

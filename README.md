# CausalTwin — Causal Decision Intelligence System (SNH-AI-01)

CausalTwin answers three core decision-intelligence questions that predictive-only AI cannot:

1. **WHY is the system failing?** — Discovers candidate cause-and-effect structure and highlights upstream root causes separately from downstream symptoms and correlational confounds.
2. **WHAT happens if we intervene on a potential root cause?** — Fits a Structural Causal Model (SCM) and evaluates $P(Y \mid \operatorname{do}(X = x))$ via graph mutilation and topological downstream propagation with bootstrap 95% confidence intervals.
3. **WHAT is the smallest feasible intervention that reduces failure risk?** — Solves a constrained minimum-cost optimization problem (SciPy `brentq` / `minimize_scalar` / `SLSQP`) to identify the lowest-cost feasible action satisfying the target threshold, or reports infeasibility honestly.

---

## Architecture

```text
CausalTwin_AI/
├── backend/
│   ├── main.py                  # FastAPI (+ Starlette fallback) ASGI server
│   ├── api/
│   │   └── routes.py                # REST controllers (/datasets, /discover, /simulate, /optimize)
│   ├── ingestion/
│   │   ├── sanitizer.py             # Delimiter/decimal detection, sentinel masking, pruning, interpolation
│   │   └── semantic_profiler.py     # LLM structured-JSON role & prior generator (+ offline fallback) + MI cap
│   ├── causal/
│   │   ├── discovery.py             # DirectLiNGAM (with prior_knowledge), PC (Fisher-Z), BIC + bootstraps
│   │   ├── scm.py                   # Structural Causal Model, Pearl do(X=x) propagation, bootstrap 95% CI
│   │   └── optimizer.py             # SciPy minimum-cost feasible intervention optimizer
│   ├── services/
│   │   ├── synthetic.py             # Synthetic manufacturing line with hidden ground-truth DAG
│   │   ├── profiler.py              # Dataset-agnostic profiler (types, missingness, sanitized stats)
│   │   └── store.py                 # Session registry
│   ├── utils/
│   │   └── preprocessing.py         # CSV/TSV/XLSX readers & encoding utilities
│   ├── data/
│   │   └── synthetic_manufacturing.csv
│   └── test_backend.py              # 10 end-to-end ASGI tests (synthetic demo + arbitrary CSV/XLSX)
├── tests/
│   └── test_universal_ingestion.py  # UCI Air Quality, LLM prior-knowledge, Manufacturing & SaaS MI-cap tests
├── frontend/
│   ├── package.json
│   ├── vite.config.js               # Proxies /api -> http://127.0.0.1:8000
│   └── src/
│       ├── App.jsx                  # Soft light pastel bento 3-section CausalTwin UI
│       ├── hooks/useCausalTwin.js
│       ├── services/api.js
│       └── components/
│           ├── Header.jsx
│           ├── DataSystemPanel.jsx      # Section A: Data, Auto-Sanitizer Notes & Semantic Setup
│           ├── CausalGraphPanel.jsx     # Section B: Interactive React Flow DAG (centerpiece)
│           ├── CustomCausalNode.jsx
│           └── InterventionPanel.jsx    # Section C: What-If do(X) & Min-Cost Recommendation
├── requirements.txt
└── README.md
```

---

## Quick Start (Local Development)

### 1. Backend (Python / FastAPI)

```powershell
# Optional: create & activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Python dependencies
pip install -r requirements.txt

# Optional: enable LLM semantic profiling (works automatically offline via deterministic fallback if unset)
# $env:GEMINI_API_KEY="your-key"   # or OPENAI_API_KEY

# Start the API server on http://127.0.0.1:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend (React / Vite / Tailwind / React Flow)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

### 3. Run Verification Tests

```powershell
# End-to-end backend ASGI tests (10 tests)
python -m backend.test_backend

# Universal ingestion, UCI Air Quality & semantic causal-guardrail tests (3 tests)
python -m unittest tests.test_universal_ingestion -v
```

---

## End-to-End Demonstration Walkthrough (Synthetic Manufacturing Line)

1. Click **Load Manufacturing Demo** (or **Run Manufacturing Demo**).
   - Generates 720 ten-minute telemetry records across `Machine Load`, `Lubrication`, `RPM`, `Pressure`, `Friction`, `Temperature`, `Vibration`, and `Failure Risk`.
   - The final 44 intervals exhibit an abnormal degradation episode driven by lubrication starvation (mean `Failure Risk ≈ 71.6%`, vs. `35.9%` normal baseline).
2. **Discover Root Causes (Section B — Causal Graph)**:
   - Runs **DirectLiNGAM** strictly on the observational data (the known synthetic ground truth is never passed to discovery).
   - Recovers the DAG (`F1 = 1.0`, `SHD = 0` on the default seed) and highlights **Lubrication** (`-0.77σ`) and **Machine Load** (`+0.52σ`) as primary upstream root causes.
   - Click **Ground Truth** to inspect the post-hoc accuracy comparison against the known synthetic structural equations, or click any node/edge to inspect structural weights, partial correlations, p-values, and bootstrap stability.
   - Use **+ Domain Edge** or **Remove Edge** to test explicit domain assumptions (visually tagged as dashed `Domain Assumption` edges distinct from discovered edges).
3. **Simulate Intervention `do(X = x)` (Section C — Simulate tab)**:
   - Select `Lubrication` and adjust from baseline `2.66` to `10.0 mL/min`, then click **Simulate Intervention**.
   - The SCM severs incoming edges to `Lubrication`, propagates effects through `Friction → Temperature & Vibration → Failure Risk` (`71.6% → 27.6%`, 95% CI `[26.5, 28.7]`), and leaves non-descendants (`Machine Load`, `RPM`, `Pressure`) strictly unchanged (`Δ = 0.00`).
4. **Recommend Minimum-Cost Action (Section C — Recommend tab)**:
   - With target `Failure Risk ≤ 25.0`, click **Find Minimum-Cost Intervention**.
   - Identifies restoring `Lubrication` (`2.66 → 10.44 mL/min`) as the lowest-cost feasible action (`$108.33` demo operational cost) over far costlier load-throttling or symptom-cooling alternatives.
   - Lower the target to `≤ 12.0` to see multi-variable optimization (`Lubrication + RPM`), or set `Max Variables = 1` and target `≤ 5.0` to observe honest infeasibility reporting with the closest achievable risk (`15.66%`).

---

## Arbitrary Dataset Generalization & Scientific Safeguards

1. Click **Load Manufacturing Demo** to generate 720 ten-minute telemetry records (`Machine Load`, `Lubrication`, `RPM`, `Pressure`, `Friction`, `Temperature`, `Vibration`, `Failure Risk`; normal risk `35.9%`, abnormal episode `71.6%`).
2. **Discover Root Causes (Section B — Causal Graph)**: DirectLiNGAM runs strictly on observational data (`F1 = 1.0`, `SHD = 0`), highlighting **Lubrication** (`-0.77σ`) and **Machine Load** (`+0.52σ`). Toggle **Ground Truth** for post-hoc verification or click any node/edge to inspect structural weights and bootstrap stability.
3. **Simulate `do(X = x)` (Section C — Simulate tab)**: Set `do(Lubrication = 10.0)` to see `Failure Risk` drop from `71.6% → 27.6%` (`95% CI: [26.5, 28.7]`) through `Friction → Temperature & Vibration`, while non-descendants (`Machine Load`, `RPM`, `Pressure`) remain unchanged (`Δ = 0.00`).
4. **Recommend Best Action (Section C — Recommend tab)**: Target `Failure Risk ≤ 25.0` → recommends `Lubrication: 2.66 → 10.44 mL/min` (`$108.33`), or lower to `≤ 12.0` for multi-variable optimization (`Lubrication + RPM`), or set `Max Variables = 1` and `≤ 5.0` to see honest infeasibility reporting (`best achievable = 15.66%`).

---

## REST API Reference

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Service & runtime health status |
| `/api/datasets/synthetic` | `POST` | Generate & profile synthetic manufacturing demo |
| `/api/datasets/upload` | `POST` | Sanitize, semantically profile & register arbitrary CSV/TSV/XLSX |
| `/api/datasets/{id}` | `GET` | Retrieve stored dataset profile & status |
| `/api/discover` | `POST` | Run causal discovery (`direct_lingam`, `pc`, `bic_score`) with prior knowledge & fit SCM |
| `/api/simulate` | `POST` | Compute $P(Y \mid \operatorname{do}(X = x))$ with downstream propagation & 95% CI |
| `/api/optimize` | `POST` | Solve minimum-cost feasible intervention under bounds & cost constraints |

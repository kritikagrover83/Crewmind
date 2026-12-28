# Crewmind

**Agentic AI-Based ML Workflow Bug Detection, Diagnosis, Automatic Repair and Improvement System**

Crewmind is a research-oriented multi-agent system orchestrated with **LangGraph** and **FastAPI**, paired with a **React + Vite + Tailwind CSS** dashboard. It autonomously inspects ML datasets, detects workflow bugs using Pandas, NumPy, and Deepchecks, retrieves evidence-based repair strategies from a local knowledge base, diagnoses root causes, applies non-destructive repairs on isolated copies, validates outcomes, recovers from failed repairs via checkpoint rollback and alternative strategies, evaluates downstream Scikit-learn models before and after repair, and generates explainable audit reports.

## Architecture Overview

10 LangGraph-coordinated agents share a unified `DeepFixState`:
1. **Manager Agent** — Initializes workflow state, manages transitions, tracks progress and failures.
2. **Workflow Analyzer Agent** — Profiles rows, columns, dtypes, target variable, and task type (regression/classification).
3. **Detection Agent** — Runs Pandas, NumPy, and Deepchecks checks (missing values, duplicates, outliers, invalid values, dtype mismatches, categorical inconsistencies, distribution shift, leakage risk).
4. **Research / RAG Agent** — Queries a local TF-IDF/keyword knowledge base to match issues with repair strategies and rationale.
5. **Diagnosis Agent** — Separates root causes from symptoms, selects repair strategies, and computes evidence-backed confidence scores.
6. **Repair Agent** — Executes approved repairs on a copy of the dataset, preserves original data, logs before/after diffs, and saves checkpoints.
7. **Validation Agent** — Re-runs checks, verifies repair effectiveness, detects regressions, and decides usability.
8. **Recovery Agent** — Restores safe checkpoints on failed validation and triggers alternative repair strategies up to `max_retries`.
9. **Improvement Agent** — Recommends preprocessing, validation splits, leakage mitigations, and feature engineering prioritized by impact.
10. **Report Agent** — Compiles final explainable report, ML evaluation (before vs. after), and detection-only baseline comparison, exportable as JSON, CSV, and PDF.

## Quick Start

### Backend
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

### Frontend
```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`.

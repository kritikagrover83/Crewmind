# Crewmind: Agentic AI-Based ML Workflow Bug Detection, Diagnosis, Automatic Repair and Improvement System

## 1. Abstract
Machine learning (ML) pipelines frequently suffer from silent data quality defects, schema violations, distribution anomalies, and leakage risks that degrade downstream predictive performance. Existing automated testing tools primarily detect and report anomalies, leaving root-cause diagnosis, repair selection, execution, and post-repair verification to manual engineering effort. This document presents **Crewmind**, a modular multi-agent system orchestrated via LangGraph that integrates automated bug detection (Pandas, NumPy, Deepchecks), local retrieval-augmented repair knowledge, root-cause diagnosis, non-destructive dataset repair with checkpointing, post-repair validation, iterative recovery, downstream Scikit-learn evaluation, and explainable reporting. We describe the system architecture, agent coordination protocol, repair and recovery mechanisms, and an experimental evaluation methodology comparing Crewmind against a detection-only baseline without making unverified empirical claims.

## 2. Introduction
Production and research ML workflows span data ingestion, cleaning, preprocessing, feature engineering, model training, evaluation, and inference. Errors introduced early—such as corrupted missing-value sentinels, duplicate training rows, extreme numerical outliers, inconsistent category labels, or type coercion bugs—propagate downstream and invalidate model metrics. While static validators and ML testing frameworks flag symptoms, translating alerts into safe, verified repairs remains time-consuming and error-prone. Crewmind investigates how stateful multi-agent orchestration can close the loop from detection to verified repair while preserving auditability and human oversight.

## 3. Problem Statement
Given a tabular dataset $D_{\text{raw}}$ and a target column $y$ intended for supervised ML (regression or classification), conventional validation produces a static list of warnings $I = \{i_1, \dots, i_k\}$. Developers must manually determine:
1. Which warnings share a common root cause versus representing independent defects.
2. Which repair transformation $T_j$ is safe and appropriate without silently discarding valid signal or introducing data leakage.
3. Whether applying $T_j$ actually resolves $i_j$ without degrading dataset integrity or downstream model generalization.
4. How to roll back and try an alternative strategy if a repair fails validation.

## 4. Research Motivation
The design of Crewmind is motivated by prior ML data-debugging and workflow-testing research (such as DeepFix-style iterative repair concepts and BPeX-inspired workflow inspection ideas) that highlight the gap between anomaly detection and automated remediation. Rather than treating data cleaning as a one-shot heuristic script, Crewmind models repair as a closed-loop, stateful, recoverable agentic process with explicit validation gates and before/after empirical verification.

## 5. Existing Approach
Traditional ML data-testing workflows rely on:
- **Rule-based or statistical validators** (e.g., schema assertions, Deepchecks suites) that emit diagnostic reports without executing repairs.
- **Ad-hoc manual notebooks** where engineers write imperative Pandas scripts lacking standardized audit trails, rollback checkpoints, or systematic re-validation.
- **Single-pass automated cleaners** that apply fixed imputation or outlier dropping without root-cause differentiation, recovery loops, or leakage checks.

## 6. Proposed Approach
Crewmind introduces a 10-agent LangGraph state machine (`Manager`, `Workflow Analyzer`, `Detection`, `Research/RAG`, `Diagnosis`, `Repair`, `Validation`, `Recovery`, `Improvement`, `Report`) operating over a shared `DeepFixState`. Key properties:
- **Non-destructive execution**: $D_{\text{raw}}$ is immutable; all transformations operate on isolated copies with persisted rollback checkpoints.
- **Evidence-grounded repair selection**: A local retrieval knowledge base maps detected issue signatures to candidate strategies and trade-offs.
- **Closed-loop validation and recovery**: Failed post-repair validations trigger state restoration and alternative strategy selection within a bounded retry budget.
- **Human-in-the-loop option**: Repairs can pause at diagnosis for user approval before execution.
- **Baseline comparability**: Every run computes a detection-only baseline alongside repaired-data metrics.

## 7. System Architecture
```
[User Upload / Demo Dataset]
            |
            v
     (1) Manager Agent
            |
            v
 (2) Workflow Analyzer Agent
            |
            v
    (3) Detection Agent (Pandas + NumPy + Deepchecks)
            |
            v
  (4) Research / RAG Agent (Local Repair KB)
            |
            v
    (5) Diagnosis Agent (Root Cause + Strategy Plan)
            |
   [Optional Human Approval Gate]
            |
            v
      (6) Repair Agent (Copy + Checkpoint + Diff Log)
            |
            v
    (7) Validation Agent (Re-check + Quality Score)
       /            \
  [Failed &          [Passed or
   retries left]      budget reached]
     |                    |
     v                    v
(8) Recovery Agent   (9) Improvement Agent
     |                    |
     +--> (Alt Repair)    v
                     (10) Report Agent (JSON/CSV/PDF + ML Eval)
```

## 8. Agent Responsibilities
| # | Agent | Primary Responsibility | Key Inputs | Key Outputs |
|---|-------|------------------------|------------|-------------|
| 1 | Manager | Initialize workflow, manage transitions, track status/errors | Dataset metadata, config | Initialized state, execution status |
| 2 | Workflow Analyzer | Profile shape, dtypes, target variable, task type | Raw DataFrame | Dataset profile, inferred task |
| 3 | Detection | Identify missing values, duplicates, outliers, leakage, shifts | Profiled DataFrame | Structured issues with evidence & severity |
| 4 | Research/RAG | Retrieve candidate repair strategies from local KB | Issue list | Ranked strategies, rationale, caveats |
| 5 | Diagnosis | Separate causes from symptoms, select primary & fallback plans | Issues + KB matches | Root-cause map, repair plan, confidence |
| 6 | Repair | Execute repairs on copied DataFrame, save checkpoints | Repair plan + DataFrame | Repaired DataFrame, diff audit log |
| 7 | Validation | Re-run detectors, check regressions, compute quality score | Repaired vs. Original DF | Pass/fail verdict, remaining issues |
| 8 | Recovery | Roll back to safe checkpoint, switch to fallback strategy | Failed validation + history | Restored state, alternative plan |
| 9 | Improvement | Recommend preprocessing, CV, leakage guards, feature engineering | Validation + profile | Prioritized improvement list |
| 10 | Report | Run ML eval, detection-only baseline, compile exportable report | All state artifacts | Complete report (JSON/CSV/PDF) |

## 9. Technology Stack
- **Orchestration**: LangGraph (`StateGraph`, conditional routing, shared typed state)
- **Backend API**: Python 3.11, FastAPI, Uvicorn, Pydantic
- **Data & Validation**: Pandas, NumPy, SciPy, Deepchecks
- **Machine Learning**: Scikit-learn (train/test split, preprocessing pipelines, RandomForest/Logistic/Ridge evaluators)
- **Persistence**: SQLite for workflow metadata, agent logs, audit trail, checkpoints, and report history; local filesystem for immutable raw and repaired CSVs
- **Frontend**: React, Vite, Tailwind CSS, Lucide React, Recharts

## 10. Methodology
1. **Ingestion & Immutability**: Uploaded CSV/Excel files are validated for size and schema, persisted as immutable raw artifacts, and profiled without modification.
2. **Multi-Signal Detection**: Deterministic statistical detectors and Deepchecks tabular checks execute against the raw dataset.
3. **Retrieval & Diagnosis**: Detected issues are vectorized with TF-IDF/keyword matching against a curated local repair knowledge base; diagnosis assigns primary strategies and pre-computes fallback strategies.
4. **Checkpointed Repair**: Before applying any transformation, a dataset checkpoint is saved. Each operation records affected rows, columns, before/after statistics, and exact transformation parameters.
5. **Post-Repair Validation**: Detectors re-run on the repaired copy. Validation fails if critical issues persist unexpectedly, new missing/invalid values are introduced, or row loss exceeds safe thresholds.
6. **Iterative Recovery**: On validation failure, the Recovery Agent restores the last valid checkpoint, logs the failed attempt, and substitutes the alternative strategy (e.g., switching from IQR capping to Winsorization/median imputation or preserving rows).
7. **Leakage-Safe ML Evaluation**: Both raw (detection-only baseline with minimal encoding) and repaired datasets undergo identical `train_test_split` partitioning; transformers inside the ML evaluator fit exclusively on training splits.

## 11. Detection Methods
- **Missing Values**: Null counts, empty strings, and sentinel strings (`"NA"`, `"N/A"`, `"null"`, `"?"`, `"-999"`).
- **Duplicate Records**: Exact full-row duplicates and near-duplicate checks via Pandas & Deepchecks `DataDuplicates`.
- **Numerical Outliers**: IQR ($Q_1 - 1.5\cdot\text{IQR}, Q_3 + 1.5\cdot\text{IQR}$) and robust Modified Z-score (MAD-based) checks, plus Deepchecks `OutlierSampleDetection` where supported.
- **Incorrect Data Types**: Numeric values stored as strings/objects (e.g., `"$450,000"`, `"1,200"`, mixed numeric/text), flagged via regex/coercion tests and Deepchecks `MixedDataTypes`.
- **Categorical Inconsistencies**: Whitespace padding, casing variants (`"Urban"`, `"urban"`, `"URBAN"`), and rare typo-like variants.
- **Invalid Values**: Domain-violating negative values in non-negative columns (e.g., age, price, area, bedrooms) or infinite values.
- **Data Leakage & Train/Test Inconsistency**: High single-feature target correlation ($|r| > 0.95$), ID-like quasi-unique predictors, and split feature drift (`KS` test / Deepchecks `TrainTestFeatureDrift`).

## 12. Repair Techniques
- **Type Parsing & Normalization**: Safe stripping of currency/comma formatting and numeric casting when parse rate exceeds safety threshold.
- **Categorical Canonicalization**: Whitespace trimming and consistent casing/mapping while recording exact value mappings.
- **Duplicate Removal**: Deterministic deduplication (`keep="first"`) with exact dropped-row count logging.
- **Missing-Value Imputation**: Skew-aware numerical imputation (median for skewed distributions, mean for symmetric) and mode or explicit `"Missing"` category for categoricals; target-missing rows are handled conservatively and explicitly reported.
- **Outlier & Invalid-Value Mitigation**: Winsorization/IQR clipping or median replacement of impossible negative values without silently dropping valid records.

## 13. Validation and Recovery
Validation computes a composite **Data Quality Score (0–100)** combining completeness, uniqueness, type consistency, outlier rate, and categorical cleanliness, and checks four hard gates:
1. No unexpected increase in missing values.
2. Zero remaining exact duplicate rows (if deduplication was executed).
3. No newly introduced `NaN`/`Inf` values from type casting or repair operations.
4. Row retention above configured safety threshold (e.g., $\ge 70\%$ unless duplicates exceeded that share).

If any gate fails, the **Recovery Agent** restores the pre-repair checkpoint, records the failure reason in `recovery_history`, selects the next fallback strategy from the diagnosis plan, and re-enters `Repair -> Validation` until validation passes or `retry_count == max_retries`.

## 14. Experimental Setup
Experiments should evaluate Crewmind on:
1. **Built-in Housing Demo Dataset**: A synthetic/curated tabular dataset with explicitly tagged injected defects (missing values, duplicates, outliers, categorical casing inconsistencies, numeric-as-string formatting) alongside natural variance.
2. **External Benchmark Datasets**: Standard public regression and classification datasets (to be supplied by the researcher) with controlled defect injection rates (e.g., 5%, 15%, 30%).
3. **Baselines**:
   - *Baseline A (Detection-Only)*: Runs `Detection Agent` and evaluates raw data with minimal drop/indicator handling without Crewmind repair.
   - *Baseline B (Crewmind Auto-Repair)*: Full 10-agent pipeline with validation and recovery.

## 15. Evaluation Metrics
- **Data Quality Metrics**: Completeness rate, duplicate rate, outlier rate, type-validity rate, composite quality score ($\Delta Q = Q_{\text{after}} - Q_{\text{before}}$).
- **Repair & Recovery Metrics**: Issue resolution rate (%), validation pass rate on first attempt vs. after recovery, number of recovery retries, execution latency (s).
- **Downstream ML Metrics** (on held-out test split):
  - *Regression*: $R^2$, MAE, RMSE.
  - *Classification*: Accuracy, Precision (weighted), Recall (weighted), F1-score (weighted).

## 16. Results Template
*Note: The table below is a template for recording actual experimental runs. Values must only be populated from real executions.*

| Dataset | Mode | Issues Detected | Issues Resolved | Quality Score Before -> After | Primary ML Metric Before -> After | Recovery Retries | Runtime (s) |
|---------|------|-----------------|-----------------|-------------------------------|-----------------------------------|------------------|-------------|
| Demo Housing | Detection-Only | *TBD* | 0 | *TBD* | *TBD* | 0 | *TBD* |
| Demo Housing | Crewmind | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## 17. Limitations
- Automated repairs focus on tabular datasets (CSV/Excel); unstructured image/text/time-series sequence pipelines are out of scope in the current MVP.
- Without an external LLM API key configured, narrative explanations are generated via deterministic templates grounded in statistical evidence and the local KB rather than free-form LLM synthesis.
- Deepchecks checks depend on dataset size and column cardinality; checks incompatible with small or single-class subsets are guarded and logged rather than crashing the pipeline.
- Semantic domain errors (e.g., plausible-looking but factually wrong measurements) cannot be detected without external domain constraints.

## 18. Future Scope
- Automated hyperparameter-aware pipeline repair (feature scaling, encoding, and imbalance resampling tuned via cross-validation).
- Multi-table relational dataset profiling and join-key leakage detection.
- Expanded repair knowledge base backed by vector embeddings and user-approved organizational repair policies.
- Interactive code-patch generation for Python/Scikit-learn training scripts alongside dataset repair.

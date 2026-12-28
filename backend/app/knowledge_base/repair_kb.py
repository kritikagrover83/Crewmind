"""Local Repair Knowledge Base with TF-IDF retrieval for ML workflow issues."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
import math
import re
from collections import Counter


@dataclass(frozen=True)
class KnowledgeEntry:
    kb_id: str
    issue_type: str
    title: str
    primary_strategy: str
    alternative_strategy: str
    applicable_when: str
    rationale: str
    caveats: str
    keywords: str


REPAIR_KNOWLEDGE_BASE: List[KnowledgeEntry] = [
    KnowledgeEntry(
        kb_id="KB-001",
        issue_type="missing_numeric",
        title="Skew-Aware Numerical Imputation",
        primary_strategy="median_imputation",
        alternative_strategy="mean_imputation",
        applicable_when="Numerical column contains missing values or sentinel placeholders.",
        rationale=(
            "Median imputation preserves sample size without distorting central tendency under skewed "
            "distributions or residual outliers. Mean imputation serves as an alternative for roughly symmetric features."
        ),
        caveats="High missingness (>40%) reduces feature variance; consider adding missingness indicators.",
        keywords="missing null nan numeric numerical imputation median mean sentinel",
    ),
    KnowledgeEntry(
        kb_id="KB-002",
        issue_type="missing_categorical",
        title="Categorical Mode or Explicit Unknown Imputation",
        primary_strategy="mode_imputation",
        alternative_strategy="constant_unknown_imputation",
        applicable_when="Categorical/string feature contains null or empty values.",
        rationale=(
            "Mode imputation preserves existing category vocabulary when missingness is low, whereas an explicit "
            "'Not_Specified' category preserves the missingness signal when missingness may be informative."
        ),
        caveats="Mode imputation can inflate the majority class if missingness exceeds 20%.",
        keywords="missing null nan categorical string object mode unknown category",
    ),
    KnowledgeEntry(
        kb_id="KB-003",
        issue_type="missing_target",
        title="Conservative Target Missing-Row Exclusion",
        primary_strategy="drop_missing_target",
        alternative_strategy="drop_missing_target",
        applicable_when="Target/label column contains missing values.",
        rationale=(
            "Imputing supervised learning labels introduces artificial label noise and invalidates evaluation metrics. "
            "Rows without ground-truth labels must be explicitly logged and excluded from supervised training."
        ),
        caveats="Reduces labeled row count; always log exact excluded row indices.",
        keywords="target label missing null nan supervised regression classification",
    ),
    KnowledgeEntry(
        kb_id="KB-004",
        issue_type="duplicates",
        title="Exact Duplicate Record Deduplication",
        primary_strategy="drop_exact_duplicates",
        alternative_strategy="drop_exact_duplicates",
        applicable_when="Dataset contains identical full-row duplicate records.",
        rationale=(
            "Duplicate records leak across train/test splits and over-weight repeated observations during model fitting, "
            "artificially inflating evaluation scores."
        ),
        caveats="Verify whether identical rows represent legitimately repeated events before dropping in time-series logs.",
        keywords="duplicate duplicates repeated identical rows leakage train test",
    ),
    KnowledgeEntry(
        kb_id="KB-005",
        issue_type="outliers",
        title="IQR Winsorization / Percentile Clipping",
        primary_strategy="iqr_clipping",
        alternative_strategy="percentile_winsorization",
        applicable_when="Continuous numerical feature exhibits extreme statistical outliers beyond 1.5*IQR.",
        rationale=(
            "IQR clipping bounds extreme values to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] without discarding entire rows, "
            "preserving valid data in other columns. Percentile winsorization (1st-99th) is a softer alternative."
        ),
        caveats="Avoid clipping legitimate heavy-tailed target variables unless verified as measurement errors.",
        keywords="outlier outliers extreme spike iqrs zscore mad winsorize clip numerical",
    ),
    KnowledgeEntry(
        kb_id="KB-006",
        issue_type="incorrect_dtype",
        title="Safe Numeric String Parsing & Type Coercion",
        primary_strategy="safe_numeric_parse",
        alternative_strategy="strip_and_coerce_numeric",
        applicable_when="Numeric values are stored as object/string with currency symbols, commas, or whitespace.",
        rationale=(
            "Parsing formatted numeric strings (e.g., '$450,000', ' 1,250 ') restores quantitative structure so "
            "downstream ML models can use numerical magnitudes rather than high-cardinality categorical encoding."
        ),
        caveats="Only coerce when non-null parse success exceeds safety threshold (>=80%) to prevent silent data loss.",
        keywords="dtype type string object numeric parse currency comma coercion mixed",
    ),
    KnowledgeEntry(
        kb_id="KB-007",
        issue_type="categorical_inconsistency",
        title="Categorical Whitespace & Case Canonicalization",
        primary_strategy="canonicalize_categories",
        alternative_strategy="whitespace_trim_only",
        applicable_when="Categorical column has inconsistent casing, leading/trailing spaces, or synonym formatting.",
        rationale=(
            "Normalizing whitespace and casing collapses fragmented duplicate categories (e.g., 'Urban', 'urban', "
            "' URBAN ') into canonical labels, reducing one-hot sparsity and improving statistical power."
        ),
        caveats="Record exact old-to-new value mappings for full auditability.",
        keywords="categorical inconsistency casing whitespace typo label normalization",
    ),
    KnowledgeEntry(
        kb_id="KB-008",
        issue_type="invalid_values",
        title="Domain-Constraint Invalid Value Replacement",
        primary_strategy="replace_invalid_with_median",
        alternative_strategy="clip_invalid_to_zero",
        applicable_when="Non-negative domain columns (price, area, age, count) contain negative or infinite values.",
        rationale=(
            "Replacing impossible negative or infinite values with the valid non-negative median removes corrupted "
            "measurements while retaining the rest of the observation."
        ),
        caveats="If invalid values exceed 30% of the column, inspect upstream ingestion pipelines.",
        keywords="invalid negative inf infinite domain constraint impossible value",
    ),
    KnowledgeEntry(
        kb_id="KB-009",
        issue_type="data_leakage",
        title="Potential Leakage & Identifier Feature Warning",
        primary_strategy="flag_for_review",
        alternative_strategy="drop_leakage_column",
        applicable_when="Feature exhibits near-perfect target correlation (|r|>0.95) or unique ID-like cardinality.",
        rationale=(
            "Leakage columns cause unrealistic offline accuracy that collapses in production. Because removing a "
            "predictive feature is high-impact, flagging or human-approved dropping is safer than silent removal."
        ),
        caveats="Confirm domain semantics before dropping high-correlation predictors.",
        keywords="leakage correlation target id identifier unique train test split",
    ),
    KnowledgeEntry(
        kb_id="KB-010",
        issue_type="distribution_shift",
        title="Train/Test Distribution Shift & Split Inconsistency Mitigation",
        primary_strategy="flag_distribution_shift",
        alternative_strategy="stratified_resplit_recommendation",
        applicable_when="Statistical drift (KS test / categorical unseen labels) detected across data partitions.",
        rationale=(
            "Distribution shift between early/late slices or train/test subsets indicates non-stationary data or "
            "unstratified splitting. Reporting shift guides stratified or time-aware validation."
        ),
        caveats="Cannot be fixed solely by single-row cleaning; requires split strategy adjustment.",
        keywords="distribution shift drift ks train test inconsistency split",
    ),
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class LocalRepairKB:
    """Lightweight local TF-IDF retrieval engine over REPAIR_KNOWLEDGE_BASE."""

    def __init__(self, entries: List[KnowledgeEntry] | None = None) -> None:
        self.entries = entries or REPAIR_KNOWLEDGE_BASE
        self.docs = [
            _tokenize(f"{e.issue_type} {e.title} {e.applicable_when} {e.rationale} {e.keywords}")
            for e in self.entries
        ]
        self.idf = self._compute_idf(self.docs)
        self.doc_vectors = [self._tfidf_vec(doc) for doc in self.docs]

    @staticmethod
    def _compute_idf(docs: List[List[str]]) -> Dict[str, float]:
        n = len(docs)
        df: Counter[str] = Counter()
        for doc in docs:
            for term in set(doc):
                df[term] += 1
        return {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()}

    def _tfidf_vec(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        return {t: (c / total) * self.idf.get(t, 1.0) for t, c in tf.items()}

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def retrieve(self, query_text: str, issue_category: str = "", top_k: int = 2) -> List[Dict[str, Any]]:
        q_tokens = _tokenize(f"{issue_category} {query_text}")
        q_vec = self._tfidf_vec(q_tokens)

        scored = []
        for entry, d_vec in zip(self.entries, self.doc_vectors):
            sim = self._cosine(q_vec, d_vec)
            # Exact category match boost so unambiguous issue types always retrieve their canonical entry
            if issue_category and entry.issue_type == issue_category:
                sim += 0.5
            scored.append((sim, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, entry in scored[:top_k]:
            results.append(
                {
                    "kb_id": entry.kb_id,
                    "issue_type": entry.issue_type,
                    "title": entry.title,
                    "primary_strategy": entry.primary_strategy,
                    "alternative_strategy": entry.alternative_strategy,
                    "applicable_when": entry.applicable_when,
                    "rationale": entry.rationale,
                    "caveats": entry.caveats,
                    "retrieval_score": round(min(score, 1.5), 4),
                }
            )
        return results

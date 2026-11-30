# Research Protocol — Phase 1

**Title (fixed):** Shift-Robust Conformal Context Filtering for Retrieval-Augmented Generation: Group-Conditional Evidence Coverage Across General and Biomedical Domains
**Target:** Springer *Discover Computing* — collection "Reliable and Efficient Large Language Models for NLP Applications" (deadline 20 Mar 2027)
**Platform:** Kaggle Notebooks (CPU-compatible; GPU optional)

---

## 1. Novelty verification

### 1.1 Closest prior work

| Work | What it does | What it does NOT do |
|---|---|---|
| TRAQ (Li et al., NAACL 2024) | End-to-end conformal guarantee for RAG (retriever + generator), Bonferroni combination | No domain shift, no group-conditional or weighted calibration |
| Conformal-RAG (Feng et al., SIGIR 2025, arXiv 2506.20978) | Post-generation sub-claim filtering; group-conditional (sub-domain) coverage of **claims** | Filters generated claims, not retrieved evidence; no covariate-shift weighting; no general→biomedical transfer |
| Principled Context Engineering (Chakraborty et al., arXiv 2511.17908) | Pre-generation split-CP context filtering; snippet-level marginal coverage P(s ∈ K_q \| r=1) ≥ 1−α | Marginal only; assumes exchangeability; LLM-generated labels; shift left as future work |
| Two-Sided Conformal Evidence Sets (arXiv 2611.10335) | Existential and universal evidence coverage for claim verification (VitaminC/FEVER) | No weighted CP; group stratification only exploratory and outside guarantee; documents up to 12.7 pp undercoverage under FEVER shift; no biomedical data |
| Weighted CP (Tibshirani et al., NeurIPS 2019); Lei & Candès 2021 | Coverage under covariate shift with likelihood ratio; bound for estimated weights | Generic; not applied to evidence filtering |
| Mondrian / group-conditional CP (Vovk 2003+) | Per-group validity | Generic |
| DS-CP (Lin et al., ICML 2026, arXiv 2510.05566) | Embedding-proximity reweighting of calibration samples for LLM QA under domain shift (MMLU) | Not retrieval / evidence filtering |
| CP adaptive to subpopulation shift (arXiv 2506.05583) | Domain-classifier weighting across known domains | Generic; not retrieval |

### 1.2 Novelty assessment (honest)

* **Not new:** Mondrian CP, weighted CP, classifier-based density ratios, ESS diagnostics, the combination "weighted within strata" (close to 2506.05583 and DS-CP). We **do not** claim any of these as methodological novelty.
* **Defensible contribution (what the paper will claim):**
  1. A **query-level evidence-coverage formulation** for pre-generation context filtering with multi-relevant queries, separating (a) evidence never retrieved and (b) evidence removed by the filter, with existential and universal targets.
  2. The **first systematic study of conformal context filtering under general→biomedical retrieval shift** using human relevance judgments (not LLM labels), quantifying how marginal guarantees fail.
  3. A **group-aware, shift-weighted calibration procedure (GASW-CF)** adapted to retrieval: Mondrian over a label-free domain function g(q), weighted CP within groups for residual within-domain mixture shift, ESS diagnostics and a documented fallback — with a precise statement of which parts carry a guarantee and which are empirical.
  4. A **label-budget analysis**: how many labelled biomedical calibration queries are needed to restore group coverage, and what weighting can/cannot recover with zero target labels.
* **Identified risk before implementation (required by protocol §3A):** pure cross-domain weighting (general calibration → biomedical test, zero target labels) is expected to fail because (i) general and biomedical query embeddings have near-zero support overlap → weights collapse, ESS → 0, threshold → keep-all; and (ii) relevance definitions differ across datasets (concept shift: P(S\|X) changes), violating the covariate-shift assumption. We will **report this as a finding**, not hide it. The method that carries a guarantee in the cross-domain case is group-conditional calibration with a small labelled target set.

---

## 2. Mathematical framework

### 2.1 Objects
* Query q ∈ 𝒬, document d ∈ 𝒟 (corpus of the dataset the query belongs to).
* Query embedding φ(q) ∈ ℝ^m (normalized dense embedding; used only for weighting/grouping).
* Retriever R_k(q) = (d_1,…,d_k): top-k list (BM25, dense, or hybrid; k = 20 default).
* Relevance label r(q,d) ∈ {0,1} from official qrels (graded qrels binarized by threshold ρ; default ρ = 1, sensitivity ρ = 2).
* Full evidence set E*(q) = {d ∈ 𝒟 : r(q,d)=1}; retrieved evidence E(q) = E*(q) ∩ R_k(q).
* Relevance scorer s(q,d) ∈ ℝ (cross-encoder logit; higher = more relevant). Scorer trained on external data (MS MARCO) and frozen ⇒ independent of our calibration/test splits.
* Filter with threshold t: F_t(q) = {d ∈ R_k(q) : s(q,d) ≥ t}.

### 2.2 Coverage targets (evaluation unit = query)
* **Universal (all-retrieved-evidence):** U_t(q) = 1{E(q) ⊆ F_t(q)}.
* **Existential (any-evidence):** X_t(q) = 1{E(q) ∩ F_t(q) ≠ ∅}.
* Both are defined on the **non-vacuous population** 𝒬⁺ = {q : E(q) ≠ ∅}. Queries with E(q)=∅ are *retrieval failures*; the filter cannot recover them and they are reported separately.

### 2.3 Nonconformity scores
* Universal: S_U(q) = − min_{d∈E(q)} s(q,d). Then U_t(q)=1 ⇔ S_U(q) ≤ −t.
* Existential: S_X(q) = − max_{d∈E(q)} s(q,d). Then X_t(q)=1 ⇔ S_X(q) ≤ −t.

### 2.4 Split conformal (marginal)
Calibration non-vacuous queries q_1..q_n with scores S_1..S_n. Let k_α = ⌈(n+1)(1−α)⌉.
Q̂ = S_(k_α) (k_α-th order statistic) if k_α ≤ n, else +∞. Threshold t̂ = −Q̂.
**Theorem 1.** If (q_1..q_n, q_{n+1}) are exchangeable draws from 𝒬⁺, then P(S_{n+1} ≤ Q̂) ≥ 1−α; if scores are a.s. distinct, ≤ 1−α + 1/(n+1).
Because calibration is restricted to 𝒬⁺ and the test query is also drawn from 𝒬⁺, this is a **conditional guarantee P(cover | E(q)≠∅) ≥ 1−α** — applying t̂ to vacuous queries cannot break it.

### 2.5 Group-conditional (Mondrian)
Group map g: 𝒬 → 𝒢, a **function of the query text only** (dataset/domain tag, or a domain classifier trained on a disjoint split). Q̂_g computed from calibration queries with g(q_i)=g.
**Theorem 2.** If exchangeability holds within each group, P(S_{n+1} ≤ Q̂_{g} | g(q_{n+1}) = g) ≥ 1−α for every g with n_g ≥ ⌈1/α⌉ − 1; otherwise Q̂_g = +∞ (keep all) and coverage is trivially 1.

### 2.6 Importance-weighted (covariate shift)
Assumption CS: calibration q ~ P, test q ~ P̃, P̃ ≪ P, and the conditional law of S given q is identical (same retriever, scorer **and relevance definition**). Likelihood ratio w(q) = dP̃/dP(q).
Weighted quantile for test query x:
p_i(x) = w(q_i)/(Σ_j w(q_j) + w(x)), p_{n+1}(x) = w(x)/(Σ_j w(q_j) + w(x)),
Q̂(x) = Quantile_{1−α}( Σ_i p_i(x) δ_{S_i} + p_{n+1}(x) δ_{+∞} ).
**Theorem 3 (Tibshirani et al. 2019).** Under CS with the true w, P(S_{n+1} ≤ Q̂(q_{n+1})) ≥ 1−α.
**Estimated weights.** ŵ(q) = (n_P/n_P̃)·ĉ(q)/(1−ĉ(q)), ĉ = probabilistic domain classifier (logistic regression on φ(q)) trained on a **disjoint** unlabelled split. Validity becomes approximate; by Lei & Candès (2021) the coverage loss is bounded by ½·E_P|ŵ/E_Pŵ − w| (TV error of the reweighted law). Clipping at quantile c of ŵ trades bias for variance.
**Diagnostics:** ESS(x) = (Σ_i w_i)² / Σ_i w_i²; max normalized weight p_max; classifier AUC (≈1 ⇒ no overlap).

### 2.7 Proposed: Group-Aware Shift-Weighted Conformal Filtering (GASW-CF)
For a test query x:
1. g = g(x) (label-free group map).
2. Calibration subset C_g = {i : g(q_i) = g}.
3. Within-group weights ŵ_g(q) from a domain classifier between C_g's queries and the group's unlabelled deployment queries (corrects mixture/sub-domain shift inside the group, e.g. SciFact-heavy calibration vs NFCorpus-heavy deployment).
4. If ESS_g(x) ≥ m_min: Q̂ = weighted quantile on C_g; else Q̂ = unweighted Mondrian quantile on C_g (fallback); if n_g < ⌈1/α⌉−1: Q̂ = +∞.
5. Keep d ∈ R_k(x) with s(x,d) ≥ −Q̂.

**Proposition 4 (what is guaranteed).** With g label-free and true within-group ratios w_g, and CS holding *within* each group, step 3–4 without fallback gives P(cover | g) ≥ 1−α for all g (Theorem 3 applied to the conditional law given g). **What is not guaranteed:** (a) estimated weights (approximate, Lei–Candès bound); (b) the ESS-triggered fallback, a data-dependent switch, is an empirical safeguard without a formal guarantee; (c) any cross-group borrowing. GASW-CF is therefore presented as *a guaranteed core plus empirical safeguards*, and every result table states which regime applies.

### 2.8 Metrics distinguished
| Quantity | Definition |
|---|---|
| Retrieval recall@k | \|E(q)\| / \|E*(q)\| averaged over q (needs only qrels) |
| Retrieval-hit rate | P(E(q) ≠ ∅) |
| Evidence coverage (universal/existential) | mean of U/X over 𝒬⁺ test queries — the guaranteed quantity |
| End-to-end evidence coverage | mean over all test queries of 1{E*(q)∩F≠∅} — not guaranteed |
| Filter-removed evidence | \|E(q) \ F(q)\| ; Never-retrieved evidence: \|E*(q) \ R_k(q)\| |
| Group coverage / gap | coverage within group g; gap = (1−α) − coverage_g |
| Context reduction | 1 − \|F(q)\|/k ; token reduction analogous |
| Evidence precision / recall | \|E∩F\|/\|F\| ; \|E∩F\|/\|E\| |
| Downstream answer correctness | optional generator experiment only |

### 2.9 Distribution-shift measurement
Domain-classifier AUC on φ(q); MMD (RBF) between query embeddings; Kolmogorov–Smirnov and Wasserstein-1 distance between calibration and test nonconformity scores (score shift; uses labels → reported post hoc, never used for calibration).

---

## 3. Dataset plan (feasibility; verification in Phase 2)

| Dataset | Domain | Role | Plan |
|---|---|---|---|
| HotpotQA (distractor) | General | Calibration/test, multi-evidence (2 supporting paragraphs) | Pooled corpus = union of context paragraphs of sampled questions; Kaggle-size |
| MS MARCO (passage) | General | Calibration/test, single-evidence | Pooled corpus from sampled queries' candidate passages |
| Natural Questions | General | **Excluded from core** | BEIR-NQ corpus 2.68M passages — too large for CPU embedding/BM25 on Kaggle; may be revisited |
| BEIR SciFact | Biomedical | Calibration/test | 5,183 abstracts; full corpus feasible |
| BEIR NFCorpus | Biomedical | Calibration/test (graded qrels) | 3,633 docs; full corpus feasible |
| TREC-COVID | Biomedical | Stress test only (50 queries — too few for calibration) | 171k docs; dense indexing GPU-recommended; optional |
| PubMedQA | Biomedical QA | Downstream generation only | Contexts provided |
| BioASQ | Biomedical | **Excluded** | Requires registration; not a public, account-free download |

Incompatibility notes: HotpotQA labels = "supporting paragraph", MS MARCO = "answer-bearing passage" (sparse, false negatives), SciFact = "abstract supports/refutes claim", NFCorpus = graded medical relevance. These are **not merged into one label space**; dataset identity is a group, and the concept-shift caveat (§1.2) is reported.

## 4. Splits and leakage
Per dataset: proper-train (for domain classifiers / density ratios, unlabeled use only) / calibration / test, disjoint by query ID, seeded; near-duplicate queries (normalized-text hash) collapsed before splitting. Cross-encoder is external and frozen. Test labels are never read by any calibration routine (enforced by function signatures and tests).

## 5. Fixed experimental settings
α ∈ {0.05, 0.10, 0.15, 0.20}; seeds {0..9} (random calibration/test re-splits); k ∈ {10, 20, 50}; calibration sizes {25, 50, 100, 200, 500, 1000}; weight clipping quantiles {none, 0.99, 0.95}; m_min (ESS) = 20.

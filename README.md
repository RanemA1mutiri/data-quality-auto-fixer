<div align="center">

<img src="docs/assets/banner.svg" alt="Data Quality Auto-Fixer — Arabic-first multi-agent data cleaning, measured quality lift 83 to 97" width="100%">

[![tests](https://github.com/RanemA1mutiri/data-quality-auto-fixer/actions/workflows/tests.yml/badge.svg)](https://github.com/RanemA1mutiri/data-quality-auto-fixer/actions)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-live_app-FF4B4B?logo=streamlit&logoColor=white)](https://data-quality-auto-fixer.streamlit.app/)
[![LLM](https://img.shields.io/badge/LLM-Gemini-4F46E5)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/License-MIT-16A34A)](LICENSE)

**An AI multi-agent system that repairs messy datasets through an evaluator–optimizer loop —<br>the LLM plans, deterministic pandas executes, and a human approves every change.**

### 🔴 [**Try the live demo →**](https://data-quality-auto-fixer.streamlit.app/)

*One click on "Try with sample data" shows the full pipeline: profile → AI plan → your approval → clean file.*

</div>

<!-- screenshots: drop 1-profile.png / 2-plan.png / 3-result.png into docs/screenshots/ and this section goes live
## In action

| Profile & score | Review the AI plan | Result |
|---|---|---|
| ![Profile](docs/screenshots/1-profile.png) | ![Plan review](docs/screenshots/2-plan.png) | ![Result](docs/screenshots/3-result.png) |
-->

> ✅ **Phases 0–4 shipped** — the full evaluator–optimizer loop is live: watch the quality score climb iteration by iteration. Roadmap below.

---

## The Problem

Data analysts spend **45–60% of their time** cleaning data instead of analyzing it — and 76% call it the worst part of their job (CrowdFlower 2016, Anaconda 2020). Poor data quality costs the average organization **$12.9M per year** (Gartner), and Gartner predicts **60% of AI projects through 2026 will be abandoned** due to data that isn't AI-ready.

Existing tools either **detect** problems (Great Expectations) or hand you **manual** transformation tools (OpenRefine, pandas). None of them *decides* the fix, *explains* it, and *verifies* the result — and almost none of them handle **Arabic data** (alef variants, Hindi/Arabic numerals, mixed-script text, inconsistent city names).

## The Solution

Upload a messy CSV → the system profiles it, proposes cleaning transformations, **scores the result numerically**, and iterates until quality passes a threshold — with **human approval required before any change is applied**.

The output is a number — **measured, never generated**. On the demo dataset the system raises the overall quality score from **83 → 97**, with the validity dimension jumping from **59% → 97%** (phones normalized to +966 E.164, mixed dates to ISO, amounts to real numbers). Plus: a clean file and a full audit log of every change. *(Reproduce it: `pytest` — `test_sample_headline_score_still_holds` asserts these exact numbers.)*

## What it fixes — real output from the demo dataset

| Before | After | What happened |
|---|---|---|
| `٠٥٥٩٨٧٦٥٤٣` | `+966559876543` | Hindi numerals unified, then Saudi phone normalized to E.164 |
| `15/01/2026` · `Jan 20 2026` · `2026/02/05` | `2026-01-15` · `2026-01-20` · `2026-02-05` | Mixed date formats → ISO (ISO parsed first — a correct date can never be flipped) |
| `N/A` · `-` · `غير معروف` | ∅ true nulls | Hidden-null tokens detected, Arabic ones included |
| `أحمد` / `احمد` (false mismatch) | `احمد` = `احمد` | Alef-variant normalization — duplicates become detectable |
| `"١٢٠٠"` | `1200.0` | Numeric-looking strings (incl. Hindi digits) → real numbers |
| `05044455566` (11 digits — invalid) | **left untouched** | The never-guess principle: unconvertible values are never altered |

## Architecture — Evaluator–Optimizer Pattern

**Core principle: the LLM never edits the data.** It proposes a plan (JSON from a closed operation registry) and explains decisions; it sees computed statistics plus a 5-row sample whose identifying columns are shape-masked first. Deterministic pandas code is the only thing that transforms rows and computes scores — making every run reproducible and hallucination-free.

```mermaid
flowchart TD
    A[📄 Messy CSV/Excel] --> B["1 · Profiler<br/>(pandas — deterministic)"]
    B --> D["2 · Rule Planner<br/>(LLM: cleaning plan as JSON)"]
    D --> V["Plan Validator<br/>(code: whitelist + schema)"]
    V --> E["3 · Executor<br/>(pandas on a copy + change-log)"]
    E --> F["4 · Quality Judge<br/>(code — computes the score and<br/>the weakness vector, no LLM)"]
    F -->|score < threshold| G["5 · Optimizer<br/>(LLM: targeted plan improvements)"]
    G --> D
    F -->|score ≥ threshold| H["🧍 Human Approval Gate"]
    H --> I[✅ Clean file + Arabic report + audit log]
```

### Quality Score (computed, never generated)

Standard data-quality dimensions, each measured in code and normalized to [0, 1], combined as a weighted sum. Four are live today; two are on the roadmap:

| Dimension | Formula | Status |
|---|---|---|
| Completeness | 1 − (empty cells ÷ total) | ✅ live |
| Validity | share of values matching the column's detected target format (phone → +9665XXXXXXXX, date → ISO, numeric → real numbers) | ✅ live |
| Uniqueness | 1 − (duplicate rows ÷ total) | ✅ live |
| Consistency | share of text cells free of representation noise (alef variants, Hindi numerals, untrimmed whitespace) | ✅ live |
| Accuracy | reference/range checks | not implemented |
| Timeliness | records within SLA | not implemented |

**An honest note on completeness.** On the demo dataset completeness *falls* from 97% to 94% after cleaning — and that is the system working, not failing. `standardize_nulls` converts disguised placeholders (`-`, `—`, `N/A`, `null`, `غير معروف`, `لا يوجد`, `غير متوفر`) into real empty cells, so gaps that were hiding as text become visible and countable. The overall score still climbs because validity and consistency gain far more than completeness gives up. A cleaner that only ever moved every bar upward would be lying to you.

Column kinds (phone / date / numeric / text) are detected deterministically from name hints + content shape — no LLM involved in scoring. Non-applicable dimensions are dropped and weights renormalized. The optimizer loop stops on: threshold reached, diminishing returns, iteration cap, or regression (best-so-far plan is always kept).

### Governance

- **Human-in-the-loop:** nothing is written without explicit approval; destructive ops approved individually
- **No data loss:** the uploaded file is never modified — all work happens on copies, so the original is always the way back
- **Exportable audit log:** every applied transformation recorded (op, column, params, rows affected, real before→after samples, and the model's reason) — a complete written record of what ran, exportable as JSON
- **Privacy by design:** the LLM sees computed profiles and a 5-row sample, never the full dataset — and columns that look like names, phones, emails, national IDs or IBANs (by name *or* by content) are shape-masked before they leave

## Arabic-First 🇸🇦

Most data-quality tools break on Arabic. This system is built for it:

- Alef variants normalization (ا / أ / إ / آ) and Persian/Urdu letter forms (ی → ي, ک → ك) — ة/ه and ى/ي are deliberately left alone, since they distinguish real words
- Hindi ↔ Arabic numeral unification (٠١٢٣ ↔ 0123)
- Mixed Arabic/English text handling
- City-name variant resolution: encoding variants (الریاض → الرياض) deterministically; transliterations (Riyadh → الرياض) via an explicit, human-approved mapping
- Auto-generated **Arabic executive quality report**

## Tech Stack

| Layer | Choice |
|---|---|
| UI | Streamlit |
| Agent loop | Python + Gemini API (model-agnostic design — swappable endpoint) |
| Data engine | pandas (all transformations — deterministic, closed op registry) |
| Profiling | Custom Arabic-aware profiler (pandas, mostly vectorized) |
| Tests | pytest — every reviewed bug is pinned by a test |
| Deployment | Streamlit Community Cloud |

## Roadmap

- [x] **Phase 0** — Repo, scaffolding, architecture design
- [x] **Phase 1** — MVP: upload (or one-click sample) → profile → LLM cleaning plan → per-op human approval → apply → download. Closed op-registry + plan validator + pytest suite live. **AI-only by design:** if the AI is unavailable (model-chain exhausted), the system stops with a clear message — it never plans without AI
- [x] **Phase 2a** — Validity & consistency dimensions with deterministic column-kind detection: cleaning now measurably raises the score (83 → 97 on the demo dataset)
- [x] **Phase 2b** — Full evaluator–optimizer loop, live: Planner proposes → Executor applies (on copies) → Judge measures and emits a targeted weakness vector → Optimizer improves the plan → repeat. Stops on threshold / diminishing returns / stagnation / iteration cap, always keeping the best-so-far plan. Live iteration log in the UI
- [x] **Phase 3** — Informed approval: per-op dry-run preview (affected count + real before→after examples on every checkbox) and changed-cell highlighting in the after view
- [x] **Phase 4** — Arabic executive report (self-contained RTL HTML, print-to-PDF, every number computed & every sentence a code template — zero LLM) + full export row: clean CSV, clean Excel, report, audit log JSON
- [x] **CI** — GitHub Actions test badge live; a scheduled real-browser visit keeps the demo awake
- [ ] **Phase 5** — Polish: demo video/GIF, Saudi open-data demo

## Run Locally

Requires Python 3.12 — the same version the CI and the live deployment run.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set your LLM API key in `.streamlit/secrets.toml` (never committed):

```toml
GEMINI_API_KEY = "your-key-here"
```

---

*Built with AI-assisted development — architecture, quality dimensions, guardrails and evaluation design by [Ranem Almutiri](https://www.linkedin.com/in/ran8/).*


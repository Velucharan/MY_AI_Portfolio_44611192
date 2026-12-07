# Supplier Performance Evaluator (AI-38)

A single-file Streamlit + Pandas + Groq AI application that evaluates suppliers on **delivery**, **quality**, and **cost**, ranks them deterministically in Python/Pandas, and generates grounded quarterly review notes, a one-paragraph supplier-base summary, and a neutral performance improvement email for the lowest-scoring supplier.

---

## Problem & 200-Item Dataset Source

Procurement teams need an objective, auditable way to rank suppliers from purchase-order history without relying on subjective LLM math.

- **Dataset files:**
  - `data/dataset.json` (200 purchase orders across 15 suppliers, sourced from `supplier_performance_evaluator.json`)
  - `data/purchase_orders.csv` (CSV version of the same 200 purchase orders)
- **Required columns:** `po_id`, `supplier`, `order_date`, `expected_date`, `received_date`, `units_ordered`, `units_rejected`, `unit_price`

---

## AI Workflow (`JSON Extraction -> Pandas Filter & Scoring -> Groq Output -> Python Verification`)

1. **Dataset Validation (`app.py`):** Loads `.json` or `.csv`, validates all 8 required columns and non-negative numeric values, and handles missing `received_date` values as pending/unreceived orders.
2. **Step 1 AI — Filter Extraction (`FILTER_EXTRACTION_PROMPT`):** Converts an optional plain-English request into strict JSON filter parameters, populated into editable Streamlit widgets.
3. **Deterministic Pandas Filtering & Scoring:** Filters purchase orders and computes per-supplier metrics (`on_time_rate_pct`, `rejection_rate_pct`, `avg_unit_price`), sub-scores, and the coded **Weighted Score** (`0.40 × Delivery + 0.35 × Quality + 0.25 × Cost`) strictly in Pandas — **never by the LLM**.
4. **Step 2 AI — Grounded Review & Email Generation (`REVIEW_GENERATION_PROMPT`):** Sends only the compact Pandas-aggregated scorecard rows (never all raw purchase orders) to Groq to draft:
   - One-paragraph overall supplier base summary
   - Per-supplier review cards (strengths, issues, quarterly note)
   - Neutral performance improvement email for the Pandas-ranked lowest-scoring supplier
5. **No-Hallucination Check (`validate_ai_reviews`):** Rejects any supplier name not present in the Pandas scorecard and enforces the Pandas-ranked lowest-scoring supplier on the improvement email.

---

## Model Used

- **`openai/gpt-oss-20b`** via the Groq API (`groq` Python SDK), reading `GROQ_API_KEY` safely from `.streamlit/secrets.toml`, environment variables, or `.env`.

---

## Test Results Summary

See [`test-log.md`](test-log.md) for all 10 test cases and manual verification of `DeltaCore Trading` and `Harborview Packaging`:
- All offline Pandas, CSV/JSON loading, edge-case (`1` order, unreceived `received_date: null`, impossible filter, empty/missing columns), and Python anti-hallucination validation tests **passed** (`9/9` pytest cases + Streamlit `AppTest` smoke check).
- Live Groq API generation tests are marked pending until run with your personal `GROQ_API_KEY`.

---

## Prompt Improvement & Re-test

- **Change:** Tightened `REVIEW_GENERATION_PROMPT` with `"If a supplier has pending_orders > 0 or delivered_orders == 0, note pending deliveries neutrally without penalizing unverified metrics."` so suppliers with unreceived orders are reviewed accurately and fairly.

---

## Responsible AI Checks

- **Critical AI Rule:** Rankings and metrics are computed solely in Pandas; the formula and weights are displayed transparently in the UI.
- **Neutral Communication:** Prompts enforce objective, business-professional language in the improvement email.
- **Hand Verification:** Scores for 2 suppliers (`DeltaCore Trading` and `Harborview Packaging`) were verified manually against the coded formula.
- **Data & Secret Safety:** `.streamlit/secrets.toml` and `.env` are gitignored; no real API keys or confidential data are committed.

---

## Run Locally

```bash
pip install -r requirements.txt
# Add your key to .streamlit/secrets.toml: GROQ_API_KEY = "gsk_..."
streamlit run app.py
```

---

## Live App Link

- `[PASTE YOUR STREAMLIT.APP URL]` *(Local build ready — not yet pushed to GitHub or deployed to Streamlit Community Cloud.)*

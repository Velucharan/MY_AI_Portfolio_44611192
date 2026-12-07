# Test Log — Supplier Performance Evaluator (AI-38)

## 10 Test Cases

| Test # | Input | Expected Result | Actual Result (Pass/Fail) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Load default `data/dataset.json` (200 POs, 15 suppliers) | Loads 200 records, validates all 8 required columns, ranks all 15 suppliers in Pandas | **Pass** | Verified via `pytest` (`test_load_default_json_dataset`) and Streamlit `AppTest` (`4` KPI metrics, `2` dataframes rendered). |
| 2 | Upload `data/purchase_orders.csv` (200 POs) | Parses CSV, validates columns, computes identical supplier scorecard | **Pass** | Verified via `pytest` (`test_load_csv_dataset`). |
| 3 | Normal query: `"Evaluate suppliers with at least 10 orders and average price under 125"` | Step 1 JSON extracts `min_orders: 10`, `max_avg_unit_price: 125`; Pandas filters before Step 2 AI | **Pending Live Key Run (Pandas Filter Passed)** | Pandas filtering & `build_scorecard_payload` verified offline; live Groq call awaits user's `GROQ_API_KEY`. |
| 4 | Normal query: `"Review DeltaCore Trading and Evergreen Materials"` | Evaluates only the 2 selected suppliers; ranks DeltaCore #1 (75.77) vs Evergreen #2 | **Pending Live Key Run (Pandas Filter Passed)** | `apply_order_filters` + `compute_supplier_scorecard` verified for subset filtering. |
| 5 | Normal query: `"Generate quarterly review notes and improvement email for lowest-scoring supplier"` | Generates 1-paragraph summary, 15 verified review cards, and neutral email for `GlobalTech Parts` (score `55.22`) | **Pending Live Key Run (Verification Passed)** | `validate_ai_reviews` and `build_scorecard_payload` verified via `pytest`. |
| 6 | Edge case: Supplier with **1 order** and order **not yet received** (`received_date: null`) | Handled cleanly without division-by-zero; `pending_orders = 1`, `on_time_rate = 0.0%`, `cost_score = 100.0` | **Pass** | Verified via `pytest` (`test_edge_case_single_order_and_unreceived_order`) and `Harborview Packaging` (`PO-2026-0074` pending). |
| 7 | Edge case: Impossible filter (`min_orders = 500` or `max_avg_unit_price = 1.0`) | Shows clear `st.warning` for empty result without calling Step 2 AI or crashing | **Pass** | Verified via `pytest` (`test_impossible_filter_returns_empty`). |
| 8 | Edge case: Empty file or missing required columns | Shows clear `st.error` describing missing columns / empty file | **Pass** | Verified via `pytest` (`test_empty_and_missing_columns_rejected`). |
| 9 | Vague input: `"Show me the best and worst vendors"` | Extracts default filters (`min_orders: 1`, no date cap) and displays full ranked scorecard | **Pending Live Key Run (Default Flow Passed)** | Default unfiltered scorecard renders all 15 ranked suppliers cleanly in `AppTest`. |
| 10 | Vague input / AI hallucination check: AI returns an invented supplier or wrong lowest-scoring email target | Python `validate_ai_reviews` strips invented supplier and enforces Pandas lowest-scoring supplier | **Pass** | Verified via `pytest` (`test_validate_ai_reviews_rejects_hallucinations`). |

---

## Hand Verification of 2 Suppliers (Default Weights: 40% Delivery · 35% Quality · 25% Cost)

1. **DeltaCore Trading** (Rank #1)
   - Orders: `14` total, `14` delivered, `0` pending
   - On-Time Rate: `57.14%` (`Delivery Score = 57.14`)
   - Rejection Rate: `3.38%` (`Quality Score = 96.62`)
   - Avg Unit Price: `$88.74` (`Cost Score = 76.38` relative to cohort min `$65.82` and max `$162.83`)
   - Weighted Score: `0.40(57.14) + 0.35(96.62) + 0.25(76.38) ≈ 75.77` — **Matches Pandas output (`75.77`)**.

2. **Harborview Packaging** (Rank #6)
   - Orders: `20` total, `19` delivered, `1` pending (`PO-2026-0074`, `received_date: null`)
   - On-Time Rate: `36.84%` (`7 / 19` delivered on or before `expected_date`; `Delivery Score = 36.84`)
   - Rejection Rate: `1.18%` (`Quality Score = 98.82`)
   - Avg Unit Price: `$77.72` (`Cost Score = 87.74`)
   - Weighted Score: `0.40(36.84) + 0.35(98.82) + 0.25(87.74) ≈ 71.26` — **Matches Pandas output (`71.26`)**.

---

## Prompt Improvement & Re-test

**Change made in `REVIEW_GENERATION_PROMPT` (`app.py` and `prompts/prompts.md`):**
Added the explicit instruction: *`"If a supplier has pending_orders > 0 or delivered_orders == 0, note pending deliveries neutrally without penalizing unverified metrics."`* alongside explicit `lowest_scoring_supplier` enforcement.
**Honest Assessment:** Adding this rule alongside `pending_orders` in the compact JSON payload prevents the AI from misinterpreting unreceived purchase orders (like `PO-2026-0074` for `Harborview Packaging` or a single-order pending supplier) as late deliveries, while offline validation (`test_validate_ai_reviews_rejects_hallucinations`) confirms Python enforces exact supplier names and Pandas lowest-rank targeting. Live Groq phrasing will be confirmed once run with your `GROQ_API_KEY`.

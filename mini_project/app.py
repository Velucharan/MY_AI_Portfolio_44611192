"""Supplier Performance Evaluator — Streamlit + Pandas + Groq AI."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from groq import Groq

GROQ_MODEL = "openai/gpt-oss-20b"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = APP_DIR / "data" / "dataset.json"
REQUIRED_COLUMNS = [
    "po_id",
    "supplier",
    "order_date",
    "expected_date",
    "received_date",
    "units_ordered",
    "units_rejected",
    "unit_price",
]
PLACEHOLDER_KEYS = {
    "",
    "gsk_paste_your_real_key_here",
    "gsk_your_real_key_here",
    "your_groq_api_key_here",
}

FILTER_EXTRACTION_PROMPT = """You are a strict JSON extraction assistant for a procurement Supplier Performance Evaluator.
Given the user's plain-English request and the available supplier names and date range, extract structured filter parameters as valid raw JSON ONLY (no markdown, no explanation).

Return a single JSON object with these exact keys:
{
  "supplier_filter": list of matching exact supplier names from the provided list, or null if all suppliers should be included,
  "start_date": "YYYY-MM-DD" or null,
  "end_date": "YYYY-MM-DD" or null,
  "min_orders": integer >= 1 (default 1),
  "max_avg_unit_price": float or null,
  "min_on_time_rate_pct": float between 0 and 100 or null,
  "max_rejection_rate_pct": float between 0 and 100 or null,
  "exclude_pending_orders": boolean (default false)
}

Rules:
- Only include supplier names that appear in the provided available suppliers list.
- If a constraint is not mentioned by the user, set it to null (or default: min_orders=1, exclude_pending_orders=false).
- Never invent fields or return prose outside the JSON object."""

REVIEW_GENERATION_PROMPT = """You are a procurement analyst writing quarterly supplier performance reviews grounded strictly in Pandas-computed metrics.
You will receive:
1. A compact JSON list of supplier scorecard rows (all metrics and rankings were already computed by Pandas).
2. The exact name of the lowest-scoring supplier determined by Pandas.

Return valid raw JSON ONLY (no markdown fences, no extra text) with this exact schema:
{
  "overall_summary": "One concise, objective paragraph summarizing overall supplier base performance, referencing exact metric ranges.",
  "supplier_reviews": [
    {
      "supplier": "Exact supplier name from input",
      "strengths": ["1-2 short bullet points citing exact metrics"],
      "issues": ["1-2 short bullet points citing exact metrics, or 'No major issues observed'"],
      "review_note": "2-3 sentence quarterly review note grounded strictly in the input numbers."
    }
  ],
  "lowest_supplier_email": {
    "supplier": "Exact lowest-scoring supplier name from input",
    "subject": "Professional email subject line",
    "body": "Neutral, professional, constructive performance improvement email referencing exact metrics and requesting a corrective action plan."
  }
}

Strict Rules:
- Include one review entry per supplier in the provided scorecard; NEVER invent or omit suppliers.
- NEVER recalculate or alter ranks, scores, rates, or prices; cite only the provided numbers.
- If a supplier has pending_orders > 0 or delivered_orders == 0, note pending deliveries neutrally without penalizing unverified metrics.
- Keep the improvement email strictly neutral, respectful, and business-professional (no blame or emotional language)."""


def read_env_key(env_path: Path = APP_DIR / ".env") -> str:
    """Read GROQ_API_KEY from a local .env file if present."""
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == "GROQ_API_KEY":
            return value.strip().strip('"').strip("'")
    return ""


def get_groq_api_key(session_override: str = "") -> str:
    """Resolve GROQ_API_KEY safely from st.secrets, environment, or .env."""
    if session_override and session_override.strip() not in PLACEHOLDER_KEYS:
        return session_override.strip()

    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""
    if isinstance(secret_key, str) and secret_key.strip() not in PLACEHOLDER_KEYS:
        return secret_key.strip()

    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key not in PLACEHOLDER_KEYS:
        return env_key

    dotenv_key = read_env_key()
    if dotenv_key not in PLACEHOLDER_KEYS:
        return dotenv_key

    return ""


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON from an LLM response, stripping optional code fences."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Model JSON output must be a JSON object.")
    return parsed


def call_groq_json(api_key: str, system_prompt: str, user_payload: str) -> dict[str, Any]:
    """Call Groq API using openai/gpt-oss-20b and return parsed JSON."""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.1,
        max_tokens=8192,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
    )
    content = response.choices[0].message.content or ""
    return parse_llm_json(content)


def load_purchase_orders(
    uploaded_file: Any | None,
    use_default: bool,
    default_path: Path = DEFAULT_DATASET_PATH,
) -> tuple[pd.DataFrame | None, str | None]:
    """Load purchase orders from uploaded JSON/CSV or the default dataset."""
    try:
        if uploaded_file is not None:
            filename = uploaded_file.name.lower()
            if filename.endswith(".json"):
                raw_data = json.load(uploaded_file)
                if not isinstance(raw_data, list):
                    return None, "Uploaded JSON must be a list of purchase-order objects."
                df = pd.DataFrame(raw_data)
            elif filename.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                return None, "Unsupported file type. Please upload a .json or .csv file."
        elif use_default:
            if not default_path.exists():
                return None, f"Default dataset not found at {default_path}."
            with default_path.open("r", encoding="utf-8") as handle:
                raw_data = json.load(handle)
            if not isinstance(raw_data, list):
                return None, "Default dataset JSON must contain a list of records."
            df = pd.DataFrame(raw_data)
        else:
            return None, "Upload a JSON/CSV file or check 'Load default dataset' to begin."
    except Exception as exc:
        return None, f"Failed to parse dataset file: {exc}"

    return validate_and_clean_dataframe(df)


def validate_and_clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """Validate required columns, check non-empty rows, and normalize types."""
    if df is None or df.empty:
        return None, "Dataset is empty. Please provide at least one purchase order."

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return None, f"Missing required column(s): {', '.join(missing_cols)}"

    cleaned = df.copy()
    cleaned["po_id"] = cleaned["po_id"].astype(str).str.strip()
    cleaned["supplier"] = cleaned["supplier"].astype(str).str.strip()
    cleaned = cleaned[(cleaned["po_id"] != "") & (cleaned["supplier"] != "") & (cleaned["supplier"].str.lower() != "nan")]
    if cleaned.empty:
        return None, "No valid purchase order rows remain after removing blank supplier/PO IDs."

    for date_col in ("order_date", "expected_date", "received_date"):
        cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce")

    if cleaned["order_date"].isna().all() or cleaned["expected_date"].isna().all():
        return None, "Invalid dates detected in 'order_date' or 'expected_date'."

    for num_col in ("units_ordered", "units_rejected", "unit_price"):
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    if cleaned[["units_ordered", "units_rejected", "unit_price"]].isna().any().any():
        return None, "Numeric columns (units_ordered, units_rejected, unit_price) contain invalid values."

    if (cleaned["units_ordered"] < 0).any() or (cleaned["units_rejected"] < 0).any() or (cleaned["unit_price"] < 0).any():
        return None, "Units and unit_price must be non-negative."

    return cleaned, None


def apply_order_filters(
    df: pd.DataFrame,
    suppliers: list[str] | None = None,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    exclude_pending: bool = False,
) -> pd.DataFrame:
    """Filter raw purchase orders in Pandas before aggregation."""
    filtered = df.copy()
    if suppliers:
        filtered = filtered[filtered["supplier"].isin(suppliers)]
    if start_date is not None:
        filtered = filtered[filtered["order_date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["order_date"] <= pd.Timestamp(end_date)]
    if exclude_pending:
        filtered = filtered[filtered["received_date"].notna()]
    return filtered


def compute_supplier_scorecard(
    df: pd.DataFrame,
    w_delivery: float = 0.40,
    w_quality: float = 0.35,
    w_cost: float = 0.25,
    min_orders: int = 1,
    max_avg_unit_price: float | None = None,
    min_on_time_rate_pct: float | None = None,
    max_rejection_rate_pct: float | None = None,
) -> pd.DataFrame:
    """Aggregate supplier metrics in Pandas, filter suppliers, and compute weighted scores."""
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["is_delivered"] = work["received_date"].notna()
    work["is_on_time"] = work["is_delivered"] & (work["received_date"] <= work["expected_date"])

    grouped = (
        work.groupby("supplier", as_index=False)
        .agg(
            total_orders=("po_id", "count"),
            delivered_orders=("is_delivered", "sum"),
            on_time_orders=("is_on_time", "sum"),
            total_units_ordered=("units_ordered", "sum"),
            total_units_rejected=("units_rejected", "sum"),
            avg_unit_price=("unit_price", "mean"),
        )
    )
    grouped["pending_orders"] = grouped["total_orders"] - grouped["delivered_orders"]
    grouped["on_time_rate"] = grouped.apply(
        lambda row: (row["on_time_orders"] / row["delivered_orders"]) if row["delivered_orders"] > 0 else 0.0,
        axis=1,
    )
    grouped["rejection_rate"] = grouped.apply(
        lambda row: (row["total_units_rejected"] / row["total_units_ordered"]) if row["total_units_ordered"] > 0 else 0.0,
        axis=1,
    )
    grouped["on_time_rate_pct"] = (grouped["on_time_rate"] * 100.0).round(2)
    grouped["rejection_rate_pct"] = (grouped["rejection_rate"] * 100.0).round(2)
    grouped["avg_unit_price"] = grouped["avg_unit_price"].round(2)

    # Supplier-level Pandas filters before scoring cohort
    if min_orders > 1:
        grouped = grouped[grouped["total_orders"] >= min_orders]
    if max_avg_unit_price is not None:
        grouped = grouped[grouped["avg_unit_price"] <= max_avg_unit_price]
    if min_on_time_rate_pct is not None:
        grouped = grouped[grouped["on_time_rate_pct"] >= min_on_time_rate_pct]
    if max_rejection_rate_pct is not None:
        grouped = grouped[grouped["rejection_rate_pct"] <= max_rejection_rate_pct]

    if grouped.empty:
        return pd.DataFrame()

    # Deterministic sub-scores (0-100)
    grouped["delivery_score"] = (grouped["on_time_rate"] * 100.0).round(2)
    grouped["quality_score"] = ((1.0 - grouped["rejection_rate"]).clip(lower=0.0) * 100.0).round(2)

    min_price = float(grouped["avg_unit_price"].min())
    max_price = float(grouped["avg_unit_price"].max())
    if max_price == min_price:
        grouped["cost_score"] = 100.0
    else:
        grouped["cost_score"] = (
            ((max_price - grouped["avg_unit_price"]) / (max_price - min_price)) * 100.0
        ).round(2)

    # Normalize weights defensively so they always sum to 1.0
    total_weight = w_delivery + w_quality + w_cost
    wd, wq, wc = (
        (w_delivery / total_weight, w_quality / total_weight, w_cost / total_weight)
        if total_weight > 0
        else (0.40, 0.35, 0.25)
    )

    grouped["weighted_score"] = (
        wd * grouped["delivery_score"]
        + wq * grouped["quality_score"]
        + wc * grouped["cost_score"]
    ).round(2)

    grouped = grouped.sort_values(
        by=["weighted_score", "supplier"], ascending=[False, True]
    ).reset_index(drop=True)
    grouped.insert(0, "rank", range(1, len(grouped) + 1))
    return grouped


def validate_ai_reviews(
    ai_payload: dict[str, Any],
    scorecard: pd.DataFrame,
) -> tuple[dict[str, Any], list[str]]:
    """Reject any invented supplier names or mismatched lowest-supplier targets."""
    warnings: list[str] = []
    valid_suppliers = set(scorecard["supplier"].tolist())
    pandas_lowest = str(scorecard.iloc[-1]["supplier"])

    raw_reviews = ai_payload.get("supplier_reviews", [])
    if not isinstance(raw_reviews, list):
        raw_reviews = []
        warnings.append("AI 'supplier_reviews' was not a list and was reset.")

    verified_reviews: list[dict[str, Any]] = []
    seen_suppliers: set[str] = set()
    for entry in raw_reviews:
        if not isinstance(entry, dict):
            continue
        sup_name = str(entry.get("supplier", "")).strip()
        if sup_name not in valid_suppliers:
            warnings.append(f"Rejected hallucinated or out-of-scope supplier from AI output: '{sup_name}'.")
            continue
        if sup_name in seen_suppliers:
            continue
        seen_suppliers.add(sup_name)
        verified_reviews.append(
            {
                "supplier": sup_name,
                "strengths": entry.get("strengths", []) if isinstance(entry.get("strengths"), list) else [],
                "issues": entry.get("issues", []) if isinstance(entry.get("issues"), list) else [],
                "review_note": str(entry.get("review_note", "")).strip(),
            }
        )

    missing_suppliers = [s for s in scorecard["supplier"].tolist() if s not in seen_suppliers]
    if missing_suppliers:
        warnings.append(
            f"AI did not return review entries for: {', '.join(missing_suppliers)}."
        )

    email_obj = ai_payload.get("lowest_supplier_email", {})
    if not isinstance(email_obj, dict):
        email_obj = {}
    email_supplier = str(email_obj.get("supplier", "")).strip()
    if email_supplier != pandas_lowest:
        warnings.append(
            f"AI targeted '{email_supplier or 'unknown'}' for the improvement email instead of "
            f"Pandas-ranked lowest supplier '{pandas_lowest}'. Enforcing Pandas ranking."
        )
        email_obj = {
            "supplier": pandas_lowest,
            "subject": f"Quarterly Supplier Performance Review — {pandas_lowest}",
            "body": (
                f"Dear {pandas_lowest} Team,\n\n"
                "We recently completed our quarterly supplier performance evaluation. "
                "Please review the attached delivery, quality, and pricing metrics from our scorecard "
                "and share a corrective action plan ahead of our next review cycle.\n\n"
                "Best regards,\nProcurement Team"
            ),
        }

    overall_summary = str(ai_payload.get("overall_summary", "")).strip()
    if not overall_summary:
        warnings.append("AI returned an empty overall supplier base summary.")

    return {
        "overall_summary": overall_summary,
        "supplier_reviews": verified_reviews,
        "lowest_supplier_email": {
            "supplier": str(email_obj.get("supplier", pandas_lowest)),
            "subject": str(email_obj.get("subject", "")).strip(),
            "body": str(email_obj.get("body", "")).strip(),
        },
    }, warnings


def format_reviews_markdown(scorecard: pd.DataFrame, ai_result: dict[str, Any]) -> str:
    """Format verified quarterly reviews and summary into downloadable Markdown."""
    lines = ["# Quarterly Supplier Performance Reviews", ""]
    if ai_result.get("overall_summary"):
        lines.extend(["## Overall Supplier Base Summary", ai_result["overall_summary"], ""])

    review_map = {item["supplier"]: item for item in ai_result.get("supplier_reviews", [])}
    lines.append("## Supplier-by-Supplier Reviews")
    for _, row in scorecard.iterrows():
        sup = row["supplier"]
        lines.append(
            f"### #{int(row['rank'])} {sup} — Weighted Score: {row['weighted_score']:.2f}/100"
        )
        lines.append(
            f"- **Orders:** {int(row['total_orders'])} (Delivered: {int(row['delivered_orders'])}, "
            f"Pending: {int(row['pending_orders'])}) | **On-Time:** {row['on_time_rate_pct']:.2f}% | "
            f"**Rejection:** {row['rejection_rate_pct']:.2f}% | **Avg Unit Price:** ${row['avg_unit_price']:.2f}"
        )
        review = review_map.get(sup)
        if review:
            if review["strengths"]:
                lines.append(f"- **Strengths:** {'; '.join(str(x) for x in review['strengths'])}")
            if review["issues"]:
                lines.append(f"- **Issues:** {'; '.join(str(x) for x in review['issues'])}")
            if review["review_note"]:
                lines.append(f"- **Quarterly Note:** {review['review_note']}")
        lines.append("")
    return "\n".join(lines)


def build_scorecard_payload(scorecard: pd.DataFrame) -> str:
    """Serialize only the aggregated Pandas scorecard rows for the Step 2 AI prompt."""
    cols = [
        "rank",
        "supplier",
        "total_orders",
        "delivered_orders",
        "pending_orders",
        "on_time_rate_pct",
        "rejection_rate_pct",
        "avg_unit_price",
        "delivery_score",
        "quality_score",
        "cost_score",
        "weighted_score",
    ]
    compact_rows = scorecard[cols].to_dict(orient="records")
    lowest_row = compact_rows[-1]
    return json.dumps(
        {
            "total_suppliers_evaluated": len(compact_rows),
            "lowest_scoring_supplier": lowest_row["supplier"],
            "scorecard": compact_rows,
        },
        indent=2,
    )


def render_app() -> None:
    """Render the Supplier Performance Evaluator Streamlit application."""
    st.set_page_config(
        page_title="Supplier Performance Evaluator",
        page_icon="📊",
        layout="wide",
    )
    st.title("Supplier Performance Evaluator")
    st.caption(
        "Deterministic Pandas scoring (Delivery · Quality · Cost) + Groq AI quarterly reviews (`openai/gpt-oss-20b`)."
    )

    with st.sidebar:
        st.header("1. Dataset & API Configuration")
        use_default = st.checkbox(
            "Load default dataset (data/dataset.json)",
            value=True,
        )
        uploaded_file = st.file_uploader(
            "Or upload purchase orders (.json or .csv)",
            type=["json", "csv"],
        )

        st.divider()
        st.header("2. Scoring Weights")
        st.caption("Supplier ranking comes strictly from this coded formula (never AI).")
        w_delivery = st.slider("Delivery Weight", 0.0, 1.0, 0.40, 0.05)
        w_quality = st.slider("Quality Weight", 0.0, 1.0, 0.35, 0.05)
        w_cost = st.slider("Cost Weight", 0.0, 1.0, 0.25, 0.05)
        weight_sum = round(w_delivery + w_quality + w_cost, 4)
        if weight_sum <= 0:
            st.error("At least one weight must be greater than 0.")
            st.stop()
        if abs(weight_sum - 1.0) > 1e-6:
            st.info(f"Weights sum to {weight_sum:.2f}; they will be normalized to 100%.")

        st.divider()
        st.header("3. Groq API Key")
        session_key = st.text_input(
            "Optional session Groq API key",
            type="password",
            help="Reads GROQ_API_KEY from .streamlit/secrets.toml or environment first.",
        )
        api_key = get_groq_api_key(session_key)
        if api_key:
            st.success("Groq API key detected.")
        else:
            st.warning(
                "No Groq API key found yet. Pandas scoring works offline; add your key in "
                "`.streamlit/secrets.toml` or above to enable AI features."
            )

    norm_d = w_delivery / weight_sum
    norm_q = w_quality / weight_sum
    norm_c = w_cost / weight_sum

    with st.expander("Transparent Scoring Formula & Critical AI Rule", expanded=True):
        st.markdown(
            f"""
- **Critical AI Rule:** Supplier ranking is computed **100% deterministically in Pandas** — never by the LLM.
- **Delivery Score (0–100):** `(On-Time Delivered Orders / Total Delivered Orders) × 100` *(Orders with missing `received_date` are tracked as Pending.)*
- **Quality Score (0–100):** `(1 - (Total Units Rejected / Total Units Ordered)) × 100`
- **Cost Score (0–100):** `((Max Cohort Avg Price - Supplier Avg Price) / (Max Cohort Avg Price - Min Cohort Avg Price)) × 100` *(100.0 if all suppliers have the same average price.)*
- **Weighted Score:** `{norm_d:.2f} × Delivery Score + {norm_q:.2f} × Quality Score + {norm_c:.2f} × Cost Score`
            """
        )

    df, load_err = load_purchase_orders(uploaded_file, use_default)
    if load_err:
        st.error(load_err)
        st.stop()

    assert df is not None
    with st.expander(f"Raw Purchase Orders Preview ({len(df)} records)", expanded=False):
        st.dataframe(df, width="stretch")

    # Step 1: Natural Language Request -> Strict JSON Filters -> Editable Widgets
    st.subheader("Step 1: Scope & Filter Criteria")
    all_suppliers = sorted(df["supplier"].unique().tolist())
    min_date = df["order_date"].min().date()
    max_date = df["order_date"].max().date()

    if "filter_state" not in st.session_state:
        st.session_state["filter_state"] = {
            "supplier_filter": [],
            "use_date_filter": False,
            "start_date": min_date,
            "end_date": max_date,
            "min_orders": 1,
            "use_max_price": False,
            "max_avg_unit_price": float(df["unit_price"].max()),
            "use_min_ot": False,
            "min_on_time_rate_pct": 0.0,
            "use_max_rej": False,
            "max_rejection_rate_pct": 100.0,
            "exclude_pending_orders": False,
        }

    nl_col, btn_col = st.columns([4, 1])
    with nl_col:
        nl_query = st.text_input(
            "Optional plain-English request (Groq extracts structured filter rules as JSON)",
            placeholder="e.g., Evaluate suppliers with at least 10 orders and average price under 125",
        )
    with btn_col:
        st.write("")
        st.write("")
        extract_clicked = st.button("Extract Filters (AI)", width="stretch")

    if extract_clicked:
        if not nl_query.strip():
            st.warning("Enter a plain-English request before clicking 'Extract Filters (AI)'.")
        elif not api_key:
            st.error("Groq API key is required for AI filter extraction.")
        else:
            payload = json.dumps(
                {
                    "user_request": nl_query.strip(),
                    "available_suppliers": all_suppliers,
                    "dataset_date_range": {"min": str(min_date), "max": str(max_date)},
                }
            )
            try:
                with st.spinner("Extracting structured filter JSON via Groq..."):
                    extracted = call_groq_json(api_key, FILTER_EXTRACTION_PROMPT, payload)

                raw_sups = extracted.get("supplier_filter") or []
                valid_sups = [s for s in raw_sups if s in all_suppliers] if isinstance(raw_sups, list) else []

                parsed_start = pd.to_datetime(extracted.get("start_date"), errors="coerce")
                parsed_end = pd.to_datetime(extracted.get("end_date"), errors="coerce")
                has_dates = pd.notna(parsed_start) or pd.notna(parsed_end)

                st.session_state["filter_state"] = {
                    "supplier_filter": valid_sups,
                    "use_date_filter": has_dates,
                    "start_date": parsed_start.date() if pd.notna(parsed_start) else min_date,
                    "end_date": parsed_end.date() if pd.notna(parsed_end) else max_date,
                    "min_orders": max(1, int(extracted.get("min_orders") or 1)),
                    "use_max_price": extracted.get("max_avg_unit_price") is not None,
                    "max_avg_unit_price": float(
                        extracted.get("max_avg_unit_price") or df["unit_price"].max()
                    ),
                    "use_min_ot": extracted.get("min_on_time_rate_pct") is not None,
                    "min_on_time_rate_pct": float(extracted.get("min_on_time_rate_pct") or 0.0),
                    "use_max_rej": extracted.get("max_rejection_rate_pct") is not None,
                    "max_rejection_rate_pct": float(extracted.get("max_rejection_rate_pct") or 100.0),
                    "exclude_pending_orders": bool(extracted.get("exclude_pending_orders", False)),
                }
                st.success("Filters extracted into editable controls below.")
            except Exception as exc:
                st.error(f"AI filter extraction failed: {exc}")

    fs = st.session_state["filter_state"]
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_suppliers = st.multiselect(
            "Filter Suppliers (leave empty for all)",
            options=all_suppliers,
            default=[s for s in fs["supplier_filter"] if s in all_suppliers],
        )
        exclude_pending = st.checkbox(
            "Exclude unreceived/pending orders",
            value=bool(fs["exclude_pending_orders"]),
        )
    with c2:
        min_orders = st.number_input(
            "Minimum Orders per Supplier",
            min_value=1,
            max_value=500,
            value=int(fs["min_orders"]),
            step=1,
        )
        use_date_filter = st.checkbox("Filter by Order Date Range", value=bool(fs["use_date_filter"]))
        if use_date_filter:
            start_val = st.date_input("Start Order Date", value=fs["start_date"], min_value=min_date, max_value=max_date)
            end_val = st.date_input("End Order Date", value=fs["end_date"], min_value=min_date, max_value=max_date)
        else:
            start_val, end_val = None, None
    with c3:
        use_max_price = st.checkbox("Cap Max Avg Unit Price", value=bool(fs["use_max_price"]))
        max_price_val = (
            st.number_input("Max Avg Unit Price ($)", min_value=0.0, value=float(fs["max_avg_unit_price"]), step=5.0)
            if use_max_price
            else None
        )
        use_min_ot = st.checkbox("Require Min On-Time Rate (%)", value=bool(fs["use_min_ot"]))
        min_ot_val = (
            st.number_input("Min On-Time Rate (%)", min_value=0.0, max_value=100.0, value=float(fs["min_on_time_rate_pct"]), step=5.0)
            if use_min_ot
            else None
        )
        use_max_rej = st.checkbox("Cap Max Rejection Rate (%)", value=bool(fs["use_max_rej"]))
        max_rej_val = (
            st.number_input("Max Rejection Rate (%)", min_value=0.0, max_value=100.0, value=float(fs["max_rejection_rate_pct"]), step=0.5)
            if use_max_rej
            else None
        )

    if use_date_filter and start_val and end_val and start_val > end_val:
        st.error("Start Order Date cannot be after End Order Date.")
        st.stop()

    # Pandas Filtering & Scoring BEFORE any Step 2 AI call
    filtered_orders = apply_order_filters(
        df,
        suppliers=selected_suppliers or None,
        start_date=pd.Timestamp(start_val) if start_val else None,
        end_date=pd.Timestamp(end_val) if end_val else None,
        exclude_pending=exclude_pending,
    )
    if filtered_orders.empty:
        st.warning("No purchase orders match the selected filters. Adjust the filters and try again.")
        st.stop()

    scorecard = compute_supplier_scorecard(
        filtered_orders,
        w_delivery=norm_d,
        w_quality=norm_q,
        w_cost=norm_c,
        min_orders=int(min_orders),
        max_avg_unit_price=max_price_val,
        min_on_time_rate_pct=min_ot_val,
        max_rejection_rate_pct=max_rej_val,
    )
    if scorecard.empty:
        st.warning("No suppliers meet the post-aggregation filter thresholds.")
        st.stop()

    # KPI Summary Row (computed strictly in Pandas)
    st.subheader("Step 2: Ranked Supplier Scorecard (Pandas)")
    total_pos = int(scorecard["total_orders"].sum())
    total_pending = int(scorecard["pending_orders"].sum())
    top_supplier = str(scorecard.iloc[0]["supplier"])
    top_score = float(scorecard.iloc[0]["weighted_score"])
    lowest_supplier = str(scorecard.iloc[-1]["supplier"])
    lowest_score = float(scorecard.iloc[-1]["weighted_score"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Suppliers Ranked", len(scorecard))
    k2.metric("Filtered POs (Pending)", f"{total_pos} ({total_pending})")
    k3.metric("Top Supplier", top_supplier, f"{top_score:.2f} / 100")
    k4.metric("Lowest Supplier", lowest_supplier, f"{lowest_score:.2f} / 100")

    display_df = scorecard.rename(
        columns={
            "rank": "Rank",
            "supplier": "Supplier",
            "total_orders": "Orders",
            "delivered_orders": "Delivered",
            "pending_orders": "Pending",
            "on_time_rate_pct": "On-Time (%)",
            "rejection_rate_pct": "Rejection (%)",
            "avg_unit_price": "Avg Price ($)",
            "delivery_score": "Delivery Score",
            "quality_score": "Quality Score",
            "cost_score": "Cost Score",
            "weighted_score": "Weighted Score",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.download_button(
        "Download Ranked Scorecard (CSV)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="supplier_scorecard.csv",
        mime="text/csv",
    )

    # Comparison Charts
    chart_col1, chart_col2 = st.columns(2)
    chart_df = scorecard.set_index("supplier")
    with chart_col1:
        st.markdown("**Weighted Score by Supplier**")
        st.bar_chart(chart_df[["weighted_score"]])
    with chart_col2:
        st.markdown("**On-Time Rate (%) & Rejection Rate (%)**")
        st.bar_chart(chart_df[["on_time_rate_pct", "rejection_rate_pct"]])

    st.markdown("**Average Unit Price ($) by Supplier**")
    st.bar_chart(chart_df[["avg_unit_price"]])

    # Step 3: Groq AI Quarterly Reviews, Summary & Improvement Email
    st.subheader("Step 3: AI Quarterly Reviews & Improvement Email (Groq)")
    if st.button("Generate Quarterly Reviews & Email Draft", type="primary"):
        if not api_key:
            st.error("Please configure GROQ_API_KEY in `.streamlit/secrets.toml` or the sidebar.")
        else:
            payload = build_scorecard_payload(scorecard)
            try:
                with st.spinner("Generating grounded supplier reviews via Groq..."):
                    raw_ai = call_groq_json(api_key, REVIEW_GENERATION_PROMPT, payload)
                verified_ai, val_warnings = validate_ai_reviews(raw_ai, scorecard)
                st.session_state["ai_result"] = verified_ai
                st.session_state["ai_warnings"] = val_warnings
            except Exception as exc:
                st.error(f"Groq AI generation failed: {exc}")

    ai_result = st.session_state.get("ai_result")
    ai_warnings = st.session_state.get("ai_warnings", [])
    if ai_result:
        for warn in ai_warnings:
            st.warning(warn)

        st.success(
            f"Verification Passed: {len(ai_result['supplier_reviews'])} / {len(scorecard)} "
            "supplier reviews matched the Pandas scorecard; lowest-scoring target verified."
        )

        st.markdown("#### Overall Supplier Base Summary")
        st.info(ai_result.get("overall_summary", ""))

        st.markdown("#### Supplier Quarterly Review Cards")
        review_lookup = {r["supplier"]: r for r in ai_result.get("supplier_reviews", [])}
        for _, row in scorecard.iterrows():
            sup = row["supplier"]
            rev = review_lookup.get(sup)
            with st.container(border=True):
                st.markdown(
                    f"**#{int(row['rank'])} {sup}** — Weighted Score: `{row['weighted_score']:.2f}/100` "
                    f"| On-Time: `{row['on_time_rate_pct']:.1f}%` | Rejection: `{row['rejection_rate_pct']:.2f}%` "
                    f"| Avg Price: `${row['avg_unit_price']:.2f}` | Orders: `{int(row['total_orders'])}` "
                    f"(Pending: `{int(row['pending_orders'])}`)"
                )
                if rev:
                    col_s, col_i = st.columns(2)
                    with col_s:
                        st.markdown("**Strengths:**")
                        for s_item in rev["strengths"]:
                            st.markdown(f"- {s_item}")
                    with col_i:
                        st.markdown("**Issues:**")
                        for i_item in rev["issues"]:
                            st.markdown(f"- {i_item}")
                    st.markdown(f"**Quarterly Review Note:** {rev['review_note']}")
                else:
                    st.caption("No AI review returned for this supplier.")

        email_data = ai_result["lowest_supplier_email"]
        st.markdown(f"#### Performance Improvement Email Draft — {email_data['supplier']}")
        email_text = f"Subject: {email_data['subject']}\n\n{email_data['body']}"
        st.text_area("Editable Email Draft", value=email_text, height=220)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Quarterly Reviews (.md)",
                data=format_reviews_markdown(scorecard, ai_result).encode("utf-8"),
                file_name="quarterly_supplier_reviews.md",
                mime="text/markdown",
            )
        with dl2:
            st.download_button(
                "Download Improvement Email (.txt)",
                data=email_text.encode("utf-8"),
                file_name="performance_improvement_email.txt",
                mime="text/plain",
            )

    st.divider()
    st.caption(
        "**Responsible AI & Governance Notice:** All supplier metrics, rankings, counts, totals, and weighted scores "
        "are calculated deterministically in Python/Pandas — never by the LLM. Groq (`openai/gpt-oss-20b`) only receives "
        "aggregated scorecard summaries and outputs are checked against Pandas supplier records to prevent hallucinations. "
        "Upload no personal or confidential data, and review all drafted supplier emails before sending."
    )


if __name__ == "__main__":
    render_app()

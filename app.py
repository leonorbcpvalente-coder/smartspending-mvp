import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO

st.set_page_config(page_title="SmartSpending MVP", layout="wide")

# ----------------------------
# Helper functions
# ----------------------------
ESSENTIAL_CATEGORIES = {
    "housing", "rent", "groceries", "transport", "transportation",
    "utilities", "health", "education"
}

NON_ESSENTIAL_CATEGORIES = {
    "food", "dining", "dining out", "entertainment", "subscriptions",
    "shopping", "nightlife", "delivery", "coffee", "miscellaneous"
}

CATEGORY_KEYWORDS = {
    "food": ["uber eats", "glovo", "bolt food", "mcdonald", "burger king", "restaurant", "cafe", "coffee"],
    "groceries": ["lidl", "continente", "pingo doce", "aldi", "auchan", "supermarket"],
    "transport": ["uber", "bolt", "cp", "metro", "bus", "fuel", "galp", "repsol"],
    "subscriptions": ["spotify", "netflix", "disney", "youtube", "prime", "apple subscription"],
    "entertainment": ["cinema", "movie", "bar", "club", "concert", "steam", "playstation"],
    "housing": ["rent", "landlord", "housing", "room"],
    "utilities": ["electricity", "water", "internet", "vodafone", "meo", "nos"],
    "education": ["books", "university", "tuition", "course"],
    "shopping": ["zara", "hm", "amazon", "shein", "store"],
}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

def parse_amount(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("€", "").replace(" ", "")
    # Handle formats like 1.234,56 and 1234.56
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    else:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return np.nan

def infer_category(merchant: str) -> str:
    merchant = str(merchant).lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in merchant for keyword in keywords):
            return category
    return "miscellaneous"

def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    required = ["date", "merchant", "amount"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = df["amount"].apply(parse_amount)

    if "category" not in df.columns:
        df["category"] = df["merchant"].apply(infer_category)
    else:
        df["category"] = df["category"].astype(str).str.strip().str.lower()
        empty_mask = df["category"].isin(["", "nan", "none"])
        df.loc[empty_mask, "category"] = df.loc[empty_mask, "merchant"].apply(infer_category)

    df["merchant"] = df["merchant"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip().str.lower()

    # Keep expenses only (positive values). If your file stores expenses as negative, convert them.
    if (df["amount"] < 0).sum() > (df["amount"] > 0).sum():
        df["amount"] = df["amount"].abs()

    df = df.dropna(subset=["date", "amount", "merchant"])
    df = df[df["amount"] > 0]
    df = df.drop_duplicates()
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["week"] = df["date"].dt.to_period("W").astype(str)
    df["is_non_essential"] = df["category"].isin(NON_ESSENTIAL_CATEGORIES)
    return df.sort_values("date")

def compute_kpis(df: pd.DataFrame):
    total_spend = df["amount"].sum()
    non_essential_spend = df.loc[df["is_non_essential"], "amount"].sum()
    non_essential_ratio = (non_essential_spend / total_spend * 100) if total_spend > 0 else 0

    monthly_spend = df.groupby("month")["amount"].sum().sort_index()
    monthly_avg = monthly_spend.mean() if not monthly_spend.empty else 0
    latest_month = monthly_spend.index[-1] if not monthly_spend.empty else None
    latest_month_spend = monthly_spend.iloc[-1] if not monthly_spend.empty else 0
    budget_variance = latest_month_spend - monthly_avg if monthly_avg else 0

    return {
        "total_spend": total_spend,
        "non_essential_spend": non_essential_spend,
        "non_essential_ratio": non_essential_ratio,
        "monthly_avg": monthly_avg,
        "latest_month": latest_month,
        "latest_month_spend": latest_month_spend,
        "budget_variance": budget_variance,
    }

def waste_trigger_analysis(df: pd.DataFrame, threshold_pct: float = 15.0):
    non_ess = df[df["is_non_essential"]].copy()
    if non_ess.empty:
        return pd.DataFrame(columns=["category", "baseline", "current", "increase_pct", "flagged"])

    monthly_category = (
        non_ess.groupby(["month", "category"])["amount"]
        .sum()
        .reset_index()
        .sort_values(["category", "month"])
    )

    rows = []
    for category, grp in monthly_category.groupby("category"):
        grp = grp.sort_values("month")
        current = grp.iloc[-1]["amount"]
        baseline = grp.iloc[:-1]["amount"].mean() if len(grp) > 1 else grp.iloc[-1]["amount"]
        increase_pct = ((current - baseline) / baseline * 100) if baseline > 0 else 0
        rows.append({
            "category": category,
            "baseline": round(float(baseline), 2),
            "current": round(float(current), 2),
            "increase_pct": round(float(increase_pct), 2),
            "flagged": increase_pct > threshold_pct,
        })

    result = pd.DataFrame(rows).sort_values(["flagged", "increase_pct"], ascending=[False, False])
    return result

def generate_prescriptions(flags_df: pd.DataFrame):
    messages = []
    flagged = flags_df[flags_df["flagged"]]
    for _, row in flagged.iterrows():
        category = row["category"].replace("_", " ").title()
        suggested_cut = min(max(row["increase_pct"], 15), 30)
        messages.append(
            f"Reduce **{category}** spending by about **{suggested_cut:.0f}%** this period "
            f"to move closer to your normal baseline."
        )

    if not messages:
        messages.append(
            "Your non-essential categories are currently close to your usual baseline. "
            "Keep monitoring your subscriptions, dining, and entertainment spending."
        )
    return messages

def load_sample_data() -> pd.DataFrame:
    csv = """date,merchant,amount,category
2025-01-03,Lidl,42.70,groceries
2025-01-04,Uber,8.40,transport
2025-01-05,Netflix,11.99,subscriptions
2025-01-08,McDonalds,14.20,food
2025-01-10,Rent,350,housing
2025-01-12,Spotify,6.99,subscriptions
2025-01-15,Continente,38.10,groceries
2025-01-18,Bolt,7.50,transport
2025-01-20,Cinema,12.00,entertainment
2025-01-23,Glovo,18.40,food
2025-02-02,Lidl,45.10,groceries
2025-02-03,Uber,10.20,transport
2025-02-05,Netflix,11.99,subscriptions
2025-02-09,McDonalds,16.80,food
2025-02-10,Rent,350,housing
2025-02-13,Spotify,6.99,subscriptions
2025-02-16,Continente,41.25,groceries
2025-02-18,Bolt,7.90,transport
2025-02-20,Cinema,10.00,entertainment
2025-02-24,Glovo,20.50,food
2025-03-01,Lidl,43.20,groceries
2025-03-04,Uber,9.50,transport
2025-03-05,Netflix,11.99,subscriptions
2025-03-07,McDonalds,25.90,food
2025-03-10,Rent,350,housing
2025-03-12,Spotify,6.99,subscriptions
2025-03-15,Continente,39.70,groceries
2025-03-18,Bolt,8.10,transport
2025-03-21,Cinema,18.00,entertainment
2025-03-24,Glovo,29.90,food
"""
    return pd.read_csv(StringIO(csv))

# ----------------------------
# App UI
# ----------------------------
st.title("SmartSpending MVP")
st.caption("Data-driven personal finance optimization for students")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Waste trigger (%)", min_value=5, max_value=50, value=15, step=1)
    budget_target = st.number_input("Optional monthly budget target (€)", min_value=0.0, value=500.0, step=10.0)
    use_sample = st.checkbox("Use sample data", value=True)

uploaded_file = st.file_uploader("Upload your transactions CSV", type=["csv"])

try:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    elif use_sample:
        raw_df = load_sample_data()
    else:
        raw_df = None

    if raw_df is None:
        st.info("Upload a CSV file or enable sample data in the sidebar.")
        st.markdown(
            """
            **Expected columns**
            - `date`
            - `merchant`
            - `amount`
            - `category` *(optional)*

            **Example**
            ```csv
            date,merchant,amount,category
            2025-03-01,Lidl,43.20,groceries
            2025-03-04,Uber,9.50,transport
            2025-03-05,Netflix,11.99,subscriptions
            ```
            """
        )
        st.stop()

    df = clean_transactions(raw_df)
    kpis = compute_kpis(df)
    flags = waste_trigger_analysis(df, threshold_pct=threshold)
    prescriptions = generate_prescriptions(flags)

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Spend (€)", f"{kpis['total_spend']:.2f}")
    col2.metric("Non-Essential Ratio", f"{kpis['non_essential_ratio']:.1f}%")
    col3.metric("Latest Month Spend (€)", f"{kpis['latest_month_spend']:.2f}")
    variance_text = f"{kpis['budget_variance']:.2f}"
    col4.metric("Budget Variance (€)", variance_text)

    if budget_target > 0 and kpis["latest_month_spend"] > 0:
        delta_to_budget = kpis["latest_month_spend"] - budget_target
        st.metric("Difference vs Budget Target (€)", f"{delta_to_budget:.2f}")

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Waste Trigger", "Recommendations", "Data"])

    with tab1:
        st.subheader("Spending overview")

        c1, c2 = st.columns(2)

        with c1:
            category_spend = df.groupby("category")["amount"].sum().sort_values(ascending=False)
            st.bar_chart(category_spend)

        with c2:
            monthly_spend = df.groupby("month")["amount"].sum().sort_index()
            st.line_chart(monthly_spend)

        st.subheader("Weekly spending trend")
        weekly_spend = df.groupby("week")["amount"].sum().sort_index()
        st.line_chart(weekly_spend)

    with tab2:
        st.subheader("15% waste trigger analysis")
        st.write(
            "This table compares the latest month in each non-essential category with the historical baseline."
        )
        if flags.empty:
            st.success("No non-essential spending categories found.")
        else:
            st.dataframe(flags, use_container_width=True)

    with tab3:
        st.subheader("Prescriptive recommendations")
        for msg in prescriptions:
            st.markdown(f"- {msg}")

        if budget_target > 0 and kpis["latest_month_spend"] > budget_target:
            overspend = kpis["latest_month_spend"] - budget_target
            st.warning(
                f"You are currently **€{overspend:.2f}** above your monthly budget target. "
                "Consider reducing food, entertainment, or subscriptions."
            )
        else:
            st.success("You are within your budget target or no target was set.")

    with tab4:
        st.subheader("Processed transaction data")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download processed data as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="smartspending_processed.csv",
            mime="text/csv",
        )

except Exception as e:
    st.error(f"Error: {e}")
    st.info("Check your CSV format and make sure it contains at least: date, merchant, amount.")

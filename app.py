import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


st.set_page_config(
    page_title="Company Dashboard",
    page_icon="📈",
    layout="wide",
)

# Paths and company mapping
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data Files" / "Processed Data"

COMPANY_FILES = {
    "Apple": DATA_DIR / "apple_combined_df.csv",
    "Google": DATA_DIR / "google_combined_df.csv",
    "Meta": DATA_DIR / "meta_combined_df.csv",
}


@st.cache_data(show_spinner=False)
def load_company_data(company: str) -> pd.DataFrame:
    path = COMPANY_FILES.get(company)
    if not path or not path.exists():
        return pd.DataFrame()
    # Try to parse a date column if present
    df = pd.read_csv(path)
    for col in ["Date", "date", "DATE"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            break
    return df


def find_date_column(df: pd.DataFrame):
    for col in ["filing_date", "report_period", "Date", "date", "DATE"]:
        if col in df.columns:
            return col
    return None


def find_default_value_column(df: pd.DataFrame):
    # Prefer financial totals if present
    for col in ["revenues", "gross_profit", "operating_income", "net_income"]:
        if col in df.columns:
            return col
    # Prefer common price columns
    for col in ["Close", "Adj Close", "Price", "Value"]:
        if col in df.columns:
            return col
    # Otherwise first numeric column
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    return num_cols[0] if num_cols else None


def kpi_card(label: str, value, helper: str = ""):
    st.metric(label=label, value=value, help=helper if helper else None)


st.sidebar.title("Company Selector")
company = st.sidebar.selectbox("Choose a company", list(COMPANY_FILES.keys()), index=0)
companies_count = len(COMPANY_FILES)

df = load_company_data(company)

st.title(f"📊 {company} Dashboard")
st.caption("Interactive, visually pleasing dashboard for quick exploration")
st.write("")

if df.empty:
    st.warning("No data found for the selected company. Please check your data files.")
    st.stop()

date_col = find_date_column(df)
value_col_default = find_default_value_column(df)
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

with st.sidebar:
    st.subheader("Display Options")
    value_col = st.selectbox(
        "Value column",
        numeric_cols if numeric_cols else [""],
        index=(numeric_cols.index(value_col_default) if value_col_default in numeric_cols else 0),
        help="Pick a numeric column to visualize"
    )

    if date_col:
        df_valid_dates = df[df[date_col].notna()].copy()
        min_date = df_valid_dates[date_col].min()
        max_date = df_valid_dates[date_col].max()
        date_range = st.date_input(
            "Date range",
            value=(min_date.date(), max_date.date()) if pd.notna(min_date) and pd.notna(max_date) else None,
            min_value=min_date.date() if pd.notna(min_date) else None,
            max_value=max_date.date() if pd.notna(max_date) else None,
            help="Filter data by date",
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_dt = pd.to_datetime(date_range[0])
            end_dt = pd.to_datetime(date_range[1])
            df = df[(df[date_col] >= start_dt) & (df[date_col] <= end_dt)]

    smooth = st.checkbox("Show 20-period rolling average", value=True)


# KPIs
col0, col1, col2, col3, col4 = st.columns(5)
with col0:
    kpi_card("Companies", f"{companies_count}", helper="Available in selector")
with col1:
    kpi_card("Rows", f"{len(df):,}")
with col2:
    if date_col:
        kpi_card("Date start", df[date_col].min().date() if df[date_col].notna().any() else "—")
    else:
        kpi_card("Date start", "N/A")
with col3:
    if date_col:
        kpi_card("Date end", df[date_col].max().date() if df[date_col].notna().any() else "—")
    else:
        kpi_card("Date end", "N/A")
with col4:
    if value_col and value_col in df.columns:
        kpi_card("Average", f"{df[value_col].mean():.2f}")
    else:
        kpi_card("Average", "N/A")


st.divider()

left, right = st.columns([3, 2])

with left:
    st.subheader("Trend")
    if value_col and value_col in df.columns:
        if smooth:
            df["_smooth"] = df[value_col].rolling(20, min_periods=1).mean()
        fig = None
        if date_col:
            fig = px.line(
                df,
                x=date_col,
                y=value_col,
                title=f"{value_col} over time",
                template="plotly",
            )
            if smooth:
                fig.add_scatter(x=df[date_col], y=df["_smooth"], mode="lines", name="Rolling avg", line=dict(width=2))
        else:
            fig = px.line(
                df.reset_index(),
                x="index",
                y=value_col,
                title=f"{value_col} over index",
                template="plotly",
            )
            if smooth:
                fig.add_scatter(x=df.reset_index()["index"], y=df["_smooth"], mode="lines", name="Rolling avg", line=dict(width=2))

        fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select a numeric column to visualize.")

with right:
    st.subheader("Distribution")
    if value_col and value_col in df.columns:
        hist = px.histogram(df, x=value_col, nbins=40, title=f"Distribution of {value_col}")
        hist.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(hist, use_container_width=True)
    else:
        st.info("No numeric column selected.")


st.divider()

st.subheader("Data Preview")
st.dataframe(df.head(50), use_container_width=True)
def find_column(df: pd.DataFrame, candidates):
    cols = df.columns.tolist()
    for c in candidates:
        if c in cols:
            return c
    lower = [c.lower() for c in cols]
    for c in candidates:
        if c.lower() in lower:
            return cols[lower.index(c.lower())]
    return None

def latest_numeric(df: pd.DataFrame, col: str):
    if not col or col not in df.columns:
        return None
    series = pd.to_numeric(df[col], errors="coerce")
    for v in reversed(series.dropna().tolist()):
        return float(v)
    return None

def format_compact(n):
    if n is None:
        return "—"
    abs_n = abs(n)
    sign = "-" if n < 0 else ""
    if abs_n >= 1_000_000_000:
        return f"{sign}{abs_n/1_000_000_000:.2f}B"
    if abs_n >= 1_000_000:
        return f"{sign}{abs_n/1_000_000:.2f}M"
    if abs_n >= 1_000:
        return f"{sign}{abs_n/1_000:.2f}K"
    return f"{sign}{abs_n:.2f}"
st.subheader("Financials")
fcol1, fcol2, fcol3, fcol4, fcol5 = st.columns(5)

revenue_col = find_column(df, ["revenues"])  # exact mapping
cost_of_rev_col = find_column(df, ["cost_of_revenue"])  # used as Expenses
gross_col = find_column(df, ["gross_profit"])  # exact
op_income_col = find_column(df, ["operating_income"])  # exact
net_income_col = find_column(df, ["net_income"])  # exact

revenue_v = latest_numeric(df, revenue_col)
expenses_v = latest_numeric(df, cost_of_rev_col)
gross_v = latest_numeric(df, gross_col)
op_income_v = latest_numeric(df, op_income_col)
net_income_v = latest_numeric(df, net_income_col)

if gross_v is None and revenue_v is not None and cost_of_rev_col:
    cogs_v = latest_numeric(df, cost_of_rev_col)
    if cogs_v is not None:
        gross_v = revenue_v - cogs_v

if op_income_v is None and gross_v is not None and expenses_v is not None:
    op_income_v = gross_v - expenses_v

with fcol1:
    kpi_card("Revenue", format_compact(revenue_v), helper="Latest")
with fcol2:
    kpi_card("Expenses", format_compact(expenses_v), helper="Latest")
with fcol3:
    kpi_card("Gross Profit", format_compact(gross_v), helper="Latest")
with fcol4:
    kpi_card("Operating Income", format_compact(op_income_v), helper="Latest")
with fcol5:
    kpi_card("Net Income", format_compact(net_income_v), helper="Latest")

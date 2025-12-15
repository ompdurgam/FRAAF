import os
import pandas as pd
import numpy as np


def finalize(series: pd.Series) -> pd.Series:
    """Replace +/-inf with NaN, then fill NaN with 0 (as per user example)."""
    return series.replace([np.inf, -np.inf], np.nan).fillna(0)


def to_num(df: pd.DataFrame, col: str) -> pd.Series:
    """Coerce a column to numeric; if missing, return NaN series."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def compute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    ratios_df = pd.DataFrame()

    # Date/index columns (if present)
    for c in ("filing_date", "report_period"):
        if c in df.columns:
            ratios_df[c] = df[c]

    # Numeric inputs
    revenues = to_num(df, "revenues")
    gross_profit = to_num(df, "gross_profit")
    operating_income = to_num(df, "operating_income")
    net_income = to_num(df, "net_income")
    total_debt = to_num(df, "total_debt")
    total_equity = to_num(df, "total_equity")
    total_assets = to_num(df, "total_assets")
    total_liabilities = to_num(df, "total_liabilities")
    current_assets = to_num(df, "current_assets")
    current_liabilities = to_num(df, "current_liabilities")
    cash = to_num(df, "cash_and_cash_equivalents")
    accounts_receivable = to_num(df, "accounts_receivable_net")
    quick_assets = to_num(df, "quick_assets") if "quick_assets" in df.columns else (
        current_assets - to_num(df, "inventories") if "inventories" in df.columns else pd.Series(np.nan, index=df.index)
    )
    cash_from_operations = to_num(df, "cash_from_operations")
    capital_expenditures = to_num(df, "capital_expenditures")

    # 1. PROFITABILITY RATIOS
    ratios_df["gross_profit_margin"] = finalize(gross_profit / revenues * 100)
    ratios_df["operating_profit_margin"] = finalize(operating_income / revenues * 100)
    ratios_df["net_profit_margin"] = finalize(net_income / revenues * 100)
    ratios_df["return_on_assets"] = finalize(net_income / total_assets * 100)
    ratios_df["return_on_equity"] = finalize(net_income / total_equity * 100)
    ratios_df["return_on_invested_capital"] = finalize(operating_income / (total_debt + total_equity) * 100)
    ratios_df["cash_flow_margin"] = finalize(cash_from_operations / revenues * 100)
    ratios_df["free_cash_flow_margin"] = finalize((cash_from_operations - capital_expenditures) / revenues * 100)

    # 2. LIQUIDITY RATIOS
    ratios_df["current_ratio"] = finalize(current_assets / current_liabilities)
    ratios_df["quick_ratio"] = finalize(quick_assets / current_liabilities)
    ratios_df["cash_ratio"] = finalize(cash / current_liabilities)
    ratios_df["operating_cash_flow_ratio"] = finalize(cash_from_operations / current_liabilities)
    ratios_df["net_working_capital"] = finalize(current_assets - current_liabilities)
    ratios_df["working_capital_ratio"] = finalize(((current_assets - current_liabilities) / total_assets) * 100)

    # 3. LEVERAGE/SOLVENCY RATIOS
    ratios_df["debt_to_equity"] = finalize(total_debt / total_equity)
    ratios_df["debt_to_assets"] = finalize(total_debt / total_assets * 100)
    ratios_df["equity_ratio"] = finalize(total_equity / total_assets * 100)
    ratios_df["debt_ratio"] = finalize(total_liabilities / total_assets * 100)
    ratios_df["financial_leverage"] = finalize(total_assets / total_equity)
    ratios_df["equity_multiplier"] = finalize(total_assets / total_equity)
    ratios_df["debt_to_capital"] = finalize(total_debt / (total_debt + total_equity) * 100)

    # 4. EFFICIENCY/ACTIVITY RATIOS
    ratios_df["asset_turnover"] = finalize(revenues / total_assets)
    ratios_df["receivables_turnover"] = finalize(revenues / accounts_receivable)
    ratios_df["days_sales_outstanding"] = finalize(accounts_receivable / (revenues / 365))
    ratios_df["working_capital_turnover"] = finalize(revenues / (current_assets - current_liabilities))
    ratios_df["equity_turnover"] = finalize(revenues / total_equity)
    ratios_df["capex_to_revenue"] = finalize(capital_expenditures / revenues * 100)

    # 5. CASH FLOW RATIOS
    ratios_df["operating_cf_to_sales"] = finalize(cash_from_operations / revenues * 100)
    ratios_df["free_cf_to_sales"] = finalize((cash_from_operations - capital_expenditures) / revenues * 100)
    ratios_df["cash_flow_to_debt"] = finalize(cash_from_operations / total_debt * 100)
    ratios_df["free_cf_to_equity"] = finalize((cash_from_operations - capital_expenditures) / total_equity * 100)
    ratios_df["cf_return_on_assets"] = finalize(cash_from_operations / total_assets * 100)
    ratios_df["cash_flow_coverage"] = finalize(cash_from_operations / total_debt)
    ratios_df["reinvestment_rate"] = finalize(capital_expenditures / cash_from_operations * 100)
    ratios_df["free_cash_flow"] = finalize(cash_from_operations - capital_expenditures)

    # 6. DuPONT ANALYSIS
    ratios_df["net_margin_dupont"] = finalize(net_income / revenues)
    ratios_df["asset_turnover_dupont"] = finalize(revenues / total_assets)
    ratios_df["equity_multiplier_dupont"] = finalize(total_assets / total_equity)
    ratios_df["roe_dupont"] = finalize(net_income / total_equity * 100)

    # 7. OPERATIONAL EFFICIENCY
    ratios_df["operating_expense_ratio"] = finalize((gross_profit - operating_income) / revenues * 100)

    # 8. QUALITY OF EARNINGS
    ratios_df["accrual_ratio"] = finalize((net_income - cash_from_operations) / total_assets * 100)
    ratios_df["cash_flow_to_net_income"] = finalize(cash_from_operations / net_income)
    ratios_df["quality_of_earnings"] = finalize(cash_from_operations / net_income)
    ratios_df["fcf_to_net_income"] = finalize((cash_from_operations - capital_expenditures) / net_income)

    # 9. CAPITAL STRUCTURE
    ratios_df["total_capital"] = finalize(total_debt + total_equity)
    ratios_df["invested_capital"] = finalize(total_debt + total_equity)
    ratios_df["capital_employed"] = finalize(total_assets - current_liabilities)

    # 10. ADDITIONAL METRICS
    ratios_df["cash_to_current_assets"] = finalize(cash / current_assets * 100)
    ratios_df["quick_assets_to_current_assets"] = finalize(quick_assets / current_assets * 100)
    ratios_df["current_assets_to_total_assets"] = finalize(current_assets / total_assets * 100)
    ratios_df["current_liabilities_to_total_assets"] = finalize(current_liabilities / total_assets * 100)

    # 11. GROWTH RATIOS (YoY)
    ratios_df["revenue_growth_rate"] = finalize(revenues.pct_change() * 100)
    ratios_df["net_income_growth_rate"] = finalize(net_income.pct_change() * 100)
    ratios_df["total_assets_growth_rate"] = finalize(total_assets.pct_change() * 100)
    ratios_df["equity_growth_rate"] = finalize(total_equity.pct_change() * 100)

    # 12. RISK ASSESSMENT RATIOS (Altman Z-Score approximation)
    working_capital = current_assets - current_liabilities
    retained_earnings = total_equity  # approximation
    market_value_equity = total_equity * 1.5  # approximation

    X1 = finalize(working_capital / total_assets)
    X2 = finalize(retained_earnings / total_assets)
    X3 = finalize(operating_income / total_assets)
    X4 = finalize(market_value_equity / total_liabilities)
    X5 = finalize(revenues / total_assets)
    ratios_df["altman_z_score"] = finalize(1.2 * X1 + 1.4 * X2 + 3.3 * X3 + 0.6 * X4 + 1.0 * X5)

    # 13. VALUATION SUPPORT RATIOS
    if "eps" in df.columns:
        ratios_df["eps"] = df["eps"]
    ratios_df["book_value_per_share"] = finalize(total_equity / 1_000_000_000)

    # 14. WORKING CAPITAL METRICS
    ratios_df["working_capital"] = finalize(current_assets - current_liabilities)
    ratios_df["working_capital_turnover_ratio"] = finalize(revenues / (current_assets - current_liabilities))

    # 15. BANKRUPTCY PREDICTION - Zmijewski Score
    Z_X1 = finalize(ratios_df["return_on_assets"] / 100)  # ROA in fraction
    Z_X2 = finalize(ratios_df["debt_ratio"] / 100)        # Debt ratio in fraction
    Z_X3 = finalize(ratios_df["current_ratio"])           # Liquidity
    ratios_df["zmijewski_score"] = finalize(-4.3 - 4.5 * Z_X1 + 5.7 * Z_X2 - 0.004 * Z_X3)

    return ratios_df


def discover_extracted_files(data_root: str) -> list[tuple[str, str, str]]:
    files = []
    extracted_dir = os.path.join(data_root, "Raw Data", "Extractred Data")
    for root, _, filenames in os.walk(extracted_dir):
        for fn in filenames:
            if fn.startswith("extracted_data_10K_") and fn.endswith(".csv"):
                ticker = fn.replace("extracted_data_10K_", "").replace(".csv", "")
                files.append((ticker, "10K", os.path.join(root, fn)))
            if fn.startswith("extracted_data_10Q_") and fn.endswith(".csv"):
                ticker = fn.replace("extracted_data_10Q_", "").replace(".csv", "")
                files.append((ticker, "10Q", os.path.join(root, fn)))
    return sorted(files, key=lambda x: (x[0], x[1]))


def main():
    project_root = os.getcwd()
    data_dir = os.path.join(project_root, "Data Files")
    out_dir = os.path.join(data_dir, "Financial Ratios")
    os.makedirs(out_dir, exist_ok=True)

    extracted = discover_extracted_files(data_dir)
    if not extracted:
        print("No extracted 10-K/10-Q CSV files found under Data Files/Raw Data/Extracted Data.")
        return

    print(f"Found {len(extracted)} extracted CSV files (10-K/10-Q).")

    for ticker, dtype, path in extracted:
        try:
            df = pd.read_csv(path)
            ratios_df = compute_ratios(df)
            out_path = os.path.join(out_dir, f"{ticker}_{dtype}_ratios.csv")
            ratios_df.to_csv(out_path, index=False)
            print(f"Wrote {len(ratios_df)} rows x {len(ratios_df.columns)} cols -> {out_path}")
        except Exception as e:
            print(f"Failed for {ticker} {dtype}: {e}")


if __name__ == "__main__":
    main()

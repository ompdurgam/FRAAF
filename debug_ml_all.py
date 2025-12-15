import pandas as pd
from pathlib import Path
import numpy as np

def safe_div(a, b, default=0.0):
    return np.where(b != 0, a / b, default)

def calculate_metrics(df):
    # Liquidity Ratios
    df['current_ratio'] = safe_div(df['current_assets'], df['current_liabilities'], np.nan)
    df['quick_ratio'] = safe_div(df['quick_assets'], df['current_liabilities'], np.nan)
    df['cash_ratio'] = safe_div(df['cash_and_cash_equivalents'], df['current_liabilities'], np.nan)
    df['working_capital'] = df['current_assets'] - df['current_liabilities']
    
    # Leverage Ratios
    df['debt_to_equity'] = safe_div(df['total_debt'], df['total_equity'], np.nan)
    df['debt_to_assets'] = safe_div(df['total_debt'], df['total_assets'], np.nan)
    df['equity_ratio'] = safe_div(df['total_equity'], df['total_assets'], np.nan)
    df['interest_coverage'] = safe_div(df['operating_income'], df['total_debt'] * 0.05, np.nan)
    
    # Profitability Ratios
    df['gross_profit_margin'] = safe_div(df['gross_profit'], df['revenues'], np.nan) * 100
    df['operating_margin'] = safe_div(df['operating_income'], df['revenues'], np.nan) * 100
    df['net_profit_margin'] = safe_div(df['net_income'], df['revenues'], np.nan) * 100
    df['roa'] = safe_div(df['net_income'], df['total_assets'], np.nan) * 100
    df['roe'] = safe_div(df['net_income'], df['total_equity'], np.nan) * 100
    df['roic'] = safe_div(df['operating_income'], df['total_equity'] + df['total_debt'], np.nan) * 100
    
    # Cash Flow Ratios
    df['operating_cash_flow_ratio'] = safe_div(df['cash_from_operations'], df['current_liabilities'], np.nan)
    df['cash_flow_margin'] = safe_div(df['cash_from_operations'], df['revenues'], np.nan) * 100
    df['free_cash_flow'] = df['cash_from_operations'] - df['capital_expenditures']
    df['fcf_margin'] = safe_div(df['free_cash_flow'], df['revenues'], np.nan) * 100
    
    # Efficiency Ratios
    df['asset_turnover'] = safe_div(df['revenues'], df['total_assets'], np.nan)
    df['receivables_turnover'] = safe_div(df['revenues'], df['accounts_receivable_net'], np.nan)
    
    # Growth Metrics
    df['revenue_growth'] = df['revenues'].pct_change() * 100
    df['net_income_growth'] = df['net_income'].pct_change() * 100
    df['assets_growth'] = df['total_assets'].pct_change() * 100
    
    # Risk Scores - Altman Z-Score
    df['retained_earnings'] = df['total_equity'] - df['total_debt']
    df['z_score'] = (
        6.56 * safe_div(df['working_capital'], df['total_assets'], 0) +
        3.26 * safe_div(df['retained_earnings'], df['total_assets'], 0) +
        6.72 * safe_div(df['operating_income'], df['total_assets'], 0) +
        1.05 * safe_div(df['total_equity'], df['total_liabilities'], 0)
    )
    
    # Piotroski F-Score
    df['f_score'] = 0
    df['f_score'] += (df['roa'] > 0).astype(int)
    df['f_score'] += (df['operating_cash_flow_ratio'] > 0).astype(int)
    df['f_score'] += (df['roa'] > df['roa'].shift(1)).astype(int)
    df['f_score'] += (df['debt_to_assets'] < df['debt_to_assets'].shift(1)).astype(int)
    df['f_score'] += (df['current_ratio'] > df['current_ratio'].shift(1)).astype(int)
    df['f_score'] += (df['gross_profit_margin'] > df['gross_profit_margin'].shift(1)).astype(int)
    
    # Composite Health Score (0-100)
    df['health_score'] = (
        (df['z_score'].clip(0, 10) / 10 * 30) +
        (df['f_score'] / 6 * 20) +
        (df['current_ratio'].clip(0, 3) / 3 * 15) +
        ((5 - df['debt_to_equity'].clip(0, 5)) / 5 * 15) +
        (df['roe'].clip(0, 50) / 50 * 20)
    )
    
    # Risk Indicators (loosen thresholds to create variance)
    df['liquidity_risk'] = ((df['current_ratio'] < 2.0) | (df['quick_ratio'] < 1.2)).astype(int)
    df['leverage_risk'] = ((df['debt_to_equity'] > 1.0) | (df['debt_to_assets'] > 0.5)).astype(int)
    df['profitability_risk'] = ((df['net_profit_margin'] < 8) | (df['roe'] < 12)).astype(int)
    df['cash_flow_risk'] = ((df['operating_cash_flow_ratio'] < 0.7) | (df['fcf_margin'] < 7)).astype(int)
    df['bankruptcy_risk'] = (df['z_score'] < 3.0).astype(int)
    
    df['risk_score'] = (df['liquidity_risk'] + df['leverage_risk'] + df['profitability_risk'] + 
                       df['cash_flow_risk'] + df['bankruptcy_risk'])
    df['financial_distress'] = (df['risk_score'] >= 2).astype(int)  # keep original threshold
    
    # Replace any remaining inf / nan with nan for sklearn compatibility
    df = df.replace([np.inf, -np.inf], np.nan)
    return df

if __name__ == "__main__":
    files = [
        "Data Files/Processed Data/amzn_combined_df.csv",
        "Data Files/Processed Data/appl_combined_df.csv",
        "Data Files/Processed Data/googl_combined_df.csv",
        "Data Files/Processed Data/msft_combined_df.csv",
        "Data Files/Processed Data/nvda_combined_df.csv",
        "Data Files/Processed Data/tsla_combined_df.csv"
    ]
    for f in files:
        df = pd.read_csv(Path(f))
        print(f"\n=== {f.split('/')[-1]} ===")
        print("Rows before calc:", len(df))
        df = calculate_metrics(df)
        print("Rows after calc:", len(df))
        vc = df['financial_distress'].value_counts().sort_index()
        print("financial_distress counts:")
        print(vc.to_dict())
        print("Any NaN in financial_distress?", df['financial_distress'].isna().any())
        print("Clean rows (no NaN in feature cols):", df[['current_ratio','quick_ratio','debt_to_equity','debt_to_assets','gross_profit_margin','operating_margin','net_profit_margin','roa','roe','operating_cash_flow_ratio','fcf_margin','asset_turnover','revenue_growth','z_score','f_score','financial_distress']].dropna().shape[0])
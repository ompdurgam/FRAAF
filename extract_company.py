from edgar import set_identity
from edgar import Company
import pandas as pd
import os
import sys
from compute_all_ratios import compute_ratios  # compute ratios for freshly extracted company

# Fix: Corrected the set_identity call with proper email
set_identity("OM email@gmail.com")

# Standardize project directories used by the dashboard
OUTPUT_ROOT = os.path.join("Data Files")
RAW_FILINGS_DIR = os.path.join(OUTPUT_ROOT, "Raw Data", "Filings")
EXTRACTED_DATA_DIR = os.path.join(OUTPUT_ROOT, "Raw Data", "Extracted Data")
PROCESSED_DIR = os.path.join(OUTPUT_ROOT, "Processed Data")
os.makedirs(RAW_FILINGS_DIR, exist_ok=True)
os.makedirs(EXTRACTED_DATA_DIR, exist_ok=True)  
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Company Symbol & company name get From Dashboard Input 
Company_Symbol = (sys.argv[1].strip().upper() if len(sys.argv) >= 2 else input("Enter the Company Symbol: ").strip().upper())
Company_Name = Company(Company_Symbol)
filings_10Q_Company_Name = Company_Name.get_filings(form="10-Q")
filings_10K_Company_Name = Company_Name.get_filings(form="10-K")

# Save 10-K filings metadata
filings_10K_Company_Name_df = filings_10K_Company_Name.to_pandas()
filings_10K_Company_Name_df.to_csv(
    os.path.join(RAW_FILINGS_DIR, f"filings_10K_{Company_Symbol.lower()}.csv"), index=False
)

# Save 10-Q filings metadata
filings_10Q_Company_Name_df = filings_10Q_Company_Name.to_pandas()
filings_10Q_Company_Name_df.to_csv(
    os.path.join(RAW_FILINGS_DIR, f"filings_10Q_{Company_Symbol.lower()}.csv"), index=False
)

# Define helper function once (used for both 10-Q and 10-K)
def get_value(dataframe, concepts, period):
    """Safely extracts a value for a concept from a DataFrame for a given period.
    Checks for multiple possible concept names."""
    if dataframe is None:
        return 0
    for concept in concepts:
        row = dataframe[dataframe['concept'] == concept]
        if not row.empty:
            # Check if the period column exists in the row
            if period in row.columns:
                value = row[period].iloc[0]
                # Handle None/NaN values
                if pd.isna(value):
                    return 0
                return value
            else:
                # Handle case where the period column is missing for this specific row
                return 0
    return 0  # Return 0 if none of the concepts are found

# Process 10-Q filings
print("\n=== Processing 10-Q Filings ===")
financial_statements_10Q_Company_Name = {}

for filing in filings_10Q_Company_Name:
    try:
        xbrl_doc = filing.xbrl()

        # Check if xbrl_doc is not None before proceeding
        if xbrl_doc:
            income_statement = xbrl_doc.statements.income_statement()
            balance_sheet = xbrl_doc.statements.balance_sheet()
            cash_flow_statement = xbrl_doc.statements.cashflow_statement()

            financial_statements_10Q_Company_Name[filing.accession_no] = {
                'filing_date': filing.filing_date,
                'income_statement': income_statement,
                'balance_sheet': balance_sheet,
                'cash_flow_statement': cash_flow_statement
            }
            print(f"Extracted statements for filing: {filing.accession_no}")
        else:
            print(f"Skipping filing {filing.accession_no} due to missing XBRL data.")
    except Exception as e:
        print(f"Error processing filing {filing.accession_no}: {str(e)}")

print("Finished extracting financial statements for all recent 10-Q filings.")

# Extract data from 10-Q statements
extracted_data_10Q_Company_Name = []

for accession_no, statements in financial_statements_10Q_Company_Name.items():
    try:
        income_statement_df = statements['income_statement'].to_dataframe()
        balance_sheet_df = statements['balance_sheet'].to_dataframe()
        cash_flow_statement_df = statements['cash_flow_statement'].to_dataframe()

        # Determine the latest reporting period from the balance sheet DataFrame
        period_columns = [col for col in balance_sheet_df.columns if col not in 
                         ['concept', 'label', 'level', 'abstract', 'dimension', 'balance', 'weight', 'preferred_sign']]
        latest_period_balance_sheet = max(period_columns) if period_columns else None

        if latest_period_balance_sheet:
            latest_period_income = latest_period_balance_sheet
            latest_period_cashflow = latest_period_balance_sheet

            # Income statement items
            revenues = get_value(income_statement_df, ['us-gaap_Revenues', 'us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax'], latest_period_income)
            cost_of_revenue = get_value(income_statement_df, ['us-gaap_CostOfRevenue'], latest_period_income)
            gross_profit = get_value(income_statement_df, ['us-gaap_GrossProfit'], latest_period_income)
            operating_income = get_value(income_statement_df, ['us-gaap_OperatingIncomeLoss'], latest_period_income)
            net_income = get_value(income_statement_df, ['us-gaap_NetIncomeLoss'], latest_period_income)
            eps = get_value(income_statement_df, ['us-gaap_EarningsPerShareDiluted'], latest_period_income)

            # Calculate Gross Profit if it's not directly available or is zero
            if gross_profit == 0 and revenues != 0 and cost_of_revenue != 0:
                gross_profit = revenues - cost_of_revenue

            # Balance sheet items
            long_term_debt = get_value(balance_sheet_df, ['us-gaap_LongTermDebtNoncurrent', 'us-gaap_LongTermDebtAndCapitalLeaseObligations'], latest_period_balance_sheet)
            short_term_debt = get_value(balance_sheet_df, ['us-gaap_ShortTermDebt'], latest_period_balance_sheet)
            total_debt = long_term_debt + short_term_debt

            total_equity = get_value(balance_sheet_df, ['us-gaap_StockholdersEquity'], latest_period_balance_sheet)
            total_assets = get_value(balance_sheet_df, ['us-gaap_Assets'], latest_period_balance_sheet)
            total_liabilities = get_value(balance_sheet_df, ['us-gaap_Liabilities'], latest_period_balance_sheet)
            current_assets = get_value(balance_sheet_df, ['us-gaap_AssetsCurrent'], latest_period_balance_sheet)
            current_liabilities = get_value(balance_sheet_df, ['us-gaap_LiabilitiesCurrent'], latest_period_balance_sheet)
            accounts_receivable_net = get_value(balance_sheet_df, ['us-gaap_AccountsReceivableNetCurrent', 'us-gaap_AccountsReceivableNet'], latest_period_balance_sheet)
            cash_and_cash_equivalents = get_value(balance_sheet_df, ['us-gaap_CashAndCashEquivalentsAtCarryingValue'], latest_period_balance_sheet)
            quick_assets = cash_and_cash_equivalents + accounts_receivable_net

            # Cash flow items
            cash_from_operations = get_value(cash_flow_statement_df, ['us-gaap_NetCashProvidedByUsedInOperatingActivities'], latest_period_cashflow)
            capital_expenditures = get_value(cash_flow_statement_df, ['us-gaap_PaymentsToAcquirePropertyPlantAndEquipment'], latest_period_cashflow)

            extracted_data_10Q_Company_Name.append({
                'filing_date': statements['filing_date'],
                'report_period': latest_period_balance_sheet,
                'revenues': revenues,
                'cost_of_revenue': cost_of_revenue,
                'gross_profit': gross_profit,
                'operating_income': operating_income,
                'net_income': net_income,
                'eps': eps,
                'total_debt': total_debt,
                'total_equity': total_equity,
                'total_assets': total_assets,
                'total_liabilities': total_liabilities,
                'current_assets': current_assets,
                'current_liabilities': current_liabilities,
                'cash_and_cash_equivalents': cash_and_cash_equivalents,
                'accounts_receivable_net': accounts_receivable_net,
                'quick_assets': quick_assets,
                'cash_from_operations': cash_from_operations,
                'capital_expenditures': capital_expenditures
            })
    except Exception as e:
        print(f"Error extracting data from 10-Q filing {accession_no}: {str(e)}")

extracted_data_10Q_Company_Name_df = pd.DataFrame(extracted_data_10Q_Company_Name)

# Process 10-K filings
print("\n=== Processing 10-K Filings ===")
financial_statements_10K_Company_Name = {}

for filing in filings_10K_Company_Name:
    try:
        xbrl_doc = filing.xbrl()

        # Check if xbrl_doc is not None before proceeding
        if xbrl_doc:
            income_statement = xbrl_doc.statements.income_statement()
            balance_sheet = xbrl_doc.statements.balance_sheet()
            cash_flow_statement = xbrl_doc.statements.cashflow_statement()

            financial_statements_10K_Company_Name[filing.accession_no] = {  
                'filing_date': filing.filing_date,
                'income_statement': income_statement,
                'balance_sheet': balance_sheet,
                'cash_flow_statement': cash_flow_statement
            }
            print(f"Extracted statements for filing: {filing.accession_no}")
        else:
            print(f"Skipping filing {filing.accession_no} due to missing XBRL data.")
    except Exception as e:
        print(f"Error processing filing {filing.accession_no}: {str(e)}")

print("Finished extracting financial statements for all recent 10-K filings.")

# Extract data from 10-K statements
extracted_data_10K_Company_Name = []

for accession_no, statements in financial_statements_10K_Company_Name.items():
    try:
        income_statement_df = statements['income_statement'].to_dataframe()
        balance_sheet_df = statements['balance_sheet'].to_dataframe()
        cash_flow_statement_df = statements['cash_flow_statement'].to_dataframe()

        # Determine the latest reporting period from the balance sheet DataFrame
        period_columns = [col for col in balance_sheet_df.columns if col not in 
                         ['concept', 'label', 'level', 'abstract', 'dimension', 'balance', 'weight', 'preferred_sign']]
        latest_period_balance_sheet = max(period_columns) if period_columns else None

        if latest_period_balance_sheet:
            latest_period_income = latest_period_balance_sheet
            latest_period_cashflow = latest_period_balance_sheet

            # Income statement items
            revenues = get_value(income_statement_df, ['us-gaap_Revenues', 'us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax'], latest_period_income)
            cost_of_revenue = get_value(income_statement_df, ['us-gaap_CostOfRevenue'], latest_period_income)
            gross_profit = get_value(income_statement_df, ['us-gaap_GrossProfit'], latest_period_income)
            operating_income = get_value(income_statement_df, ['us-gaap_OperatingIncomeLoss'], latest_period_income)
            net_income = get_value(income_statement_df, ['us-gaap_NetIncomeLoss'], latest_period_income)
            eps = get_value(income_statement_df, ['us-gaap_EarningsPerShareDiluted'], latest_period_income)

            # Calculate Gross Profit if it's not directly available or is zero
            if gross_profit == 0 and revenues != 0 and cost_of_revenue != 0:
                gross_profit = revenues - cost_of_revenue

            # Balance sheet items
            long_term_debt = get_value(balance_sheet_df, ['us-gaap_LongTermDebtNoncurrent', 'us-gaap_LongTermDebtAndCapitalLeaseObligations'], latest_period_balance_sheet)
            short_term_debt = get_value(balance_sheet_df, ['us-gaap_ShortTermDebt'], latest_period_balance_sheet)
            total_debt = long_term_debt + short_term_debt

            total_equity = get_value(balance_sheet_df, ['us-gaap_StockholdersEquity'], latest_period_balance_sheet)
            total_assets = get_value(balance_sheet_df, ['us-gaap_Assets'], latest_period_balance_sheet)
            total_liabilities = get_value(balance_sheet_df, ['us-gaap_Liabilities'], latest_period_balance_sheet)
            current_assets = get_value(balance_sheet_df, ['us-gaap_AssetsCurrent'], latest_period_balance_sheet)
            current_liabilities = get_value(balance_sheet_df, ['us-gaap_LiabilitiesCurrent'], latest_period_balance_sheet)
            accounts_receivable_net = get_value(balance_sheet_df, ['us-gaap_AccountsReceivableNetCurrent', 'us-gaap_AccountsReceivableNet'], latest_period_balance_sheet)
            cash_and_cash_equivalents = get_value(balance_sheet_df, ['us-gaap_CashAndCashEquivalentsAtCarryingValue'], latest_period_balance_sheet)
            quick_assets = cash_and_cash_equivalents + accounts_receivable_net

            # Cash flow items
            cash_from_operations = get_value(cash_flow_statement_df, ['us-gaap_NetCashProvidedByUsedInOperatingActivities'], latest_period_cashflow)
            capital_expenditures = get_value(cash_flow_statement_df, ['us-gaap_PaymentsToAcquirePropertyPlantAndEquipment'], latest_period_cashflow)

            extracted_data_10K_Company_Name.append({
                'filing_date': statements['filing_date'],
                'report_period': latest_period_balance_sheet,
                'revenues': revenues,
                'cost_of_revenue': cost_of_revenue,
                'gross_profit': gross_profit,
                'operating_income': operating_income,
                'net_income': net_income,
                'eps': eps,
                'total_debt': total_debt,
                'total_equity': total_equity,
                'total_assets': total_assets,
                'total_liabilities': total_liabilities,
                'current_assets': current_assets,
                'current_liabilities': current_liabilities,
                'cash_and_cash_equivalents': cash_and_cash_equivalents,
                'accounts_receivable_net': accounts_receivable_net,
                'quick_assets': quick_assets,
                'cash_from_operations': cash_from_operations,
                'capital_expenditures': capital_expenditures
            })
    except Exception as e:
        print(f"Error extracting data from 10-K filing {accession_no}: {str(e)}")

extracted_data_10K_Company_Name_df = pd.DataFrame(extracted_data_10K_Company_Name)

# Save extracted data
print("\n=== Saving Processed Data ===")
output_dir = EXTRACTED_DATA_DIR
os.makedirs(output_dir, exist_ok=True)

output_filepath_10k = os.path.join(output_dir, f"extracted_data_10K_{Company_Symbol.lower()}.csv")
extracted_data_10K_Company_Name_df.to_csv(output_filepath_10k, index=False)
print(f"Extracted 10-K data saved to: {output_filepath_10k}")

output_filepath_10q = os.path.join(output_dir, f"extracted_data_10Q_{Company_Symbol.lower()}.csv")
extracted_data_10Q_Company_Name_df.to_csv(output_filepath_10q, index=False)
print(f"Extracted 10-Q data saved to: {output_filepath_10q}")

# Create and save a combined CSV sorted by report_period/filing_date
combined_df = pd.concat([
    extracted_data_10K_Company_Name_df,
    extracted_data_10Q_Company_Name_df
], ignore_index=True)

if "report_period" in combined_df.columns:
    combined_df["_sort_date"] = pd.to_datetime(combined_df["report_period"], errors="coerce")
elif "filing_date" in combined_df.columns:
    combined_df["_sort_date"] = pd.to_datetime(combined_df["filing_date"], errors="coerce")
else:
    combined_df["_sort_date"] = pd.NaT

combined_df = combined_df.sort_values(by="_sort_date").drop(columns=["_sort_date"]).reset_index(drop=True)
output_dir = PROCESSED_DIR
combined_out = os.path.join(output_dir, f"{Company_Symbol.lower()}_combined_df.csv")
combined_df.to_csv(combined_out, index=False)
print(f"Combined data saved to: {combined_out}")
print("\n=== Processing Complete ===")

# === Auto compute ratios for the extracted company ===
try:
    print("\n=== Computing Ratios for Extracted Company ===")
    ratios_out_dir = os.path.join(OUTPUT_ROOT, "Financial Ratios")
    os.makedirs(ratios_out_dir, exist_ok=True)
    ratios_10k = compute_ratios(extracted_data_10K_Company_Name_df)
    ratios_10q = compute_ratios(extracted_data_10Q_Company_Name_df)
    out_10k = os.path.join(ratios_out_dir, f"{Company_Symbol.lower()}_10K_ratios.csv")
    out_10q = os.path.join(ratios_out_dir, f"{Company_Symbol.lower()}_10Q_ratios.csv")
    ratios_10k.to_csv(out_10k, index=False)
    ratios_10q.to_csv(out_10q, index=False)
    print(f"Ratios saved to: {out_10k}")
    print(f"Ratios saved to: {out_10q}")
    print("=== Ratios Computation Complete ===")
except Exception as e:
    print(f"Failed to compute ratios automatically: {e}")

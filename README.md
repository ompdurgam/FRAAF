# FRAAF — Financial Reporting, Analysis And Forecasting

## Prerequisites
- Python 3.10+
- pip
- Windows PowerShell

## Setup
- `python -m venv venv`
- `venv\Scripts\activate`
- `pip install -r requirements.txt`

## Run Apps
- API server: `python run_api.py` → `http://localhost:5001/health`
- Static dashboard: `python -m http.server 8000 --bind 127.0.0.1` → `http://127.0.0.1:8000/dashboard.html`
- Streamlit analytics: `python -m streamlit run app.py --server.port 8511`
- Streamlit filings viewer: `python -m streamlit run "Data Files\Raw Data\Extractred Data\dash_10k10q.py" --server.port 8522`
  - Note: If you moved the viewer, update the path accordingly.
- Streamlit full dashboard: `python -m streamlit run "Data Files\Processed Data\dashboard.py" --server.port 8533`

## Data Extraction
- CLI: `python extract_company.py <SYMBOL>`
- Outputs:
  - `Data Files\Raw Data\Extracted Data\extracted_data_10K_<symbol>.csv`
  - `Data Files\Raw Data\Extracted Data\extracted_data_10Q_<symbol>.csv`
  - `Data Files\Processed Data\<symbol>_combined_df.csv`

## Ratios and Forecasts
- Ratios: `python compute_all_ratios.py` → `Data Files\Financial Ratios\<symbol>_<10K|10Q>_ratios.csv`
- Pipeline: `python scripts\pipeline.py --tickers <sym1> <sym2>`
- Forecast outputs:
  - `reports\forecasts\forecast_results.json`
  - `reports\forecasts\all_forecasts.csv`
  - `reports\forecasts\plots\...`

## Tips
- If the static dashboard shows nothing, ensure the API is running and there is at least one extracted CSV under `Data Files\Raw Data\Extractred Data\`.
- The analytics apps expect combined CSVs and ratio files for selected tickers. Use the CLI or the UI to add companies.

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data Files"
RATIOS_DIR = DATA_DIR / "Financial Ratios"
RAW_DIR = DATA_DIR / "Processed Data"
REPORTS_DIR = ROOT / "reports" / "forecasts"


def discover_tickers():
    tickers = set()
    if RATIOS_DIR.is_dir():
        for p in RATIOS_DIR.glob("*_ratios.csv"):
            tickers.add(p.name.split("_ratios.csv")[0])
    if RAW_DIR.is_dir():
        for p in RAW_DIR.glob("*_combined_df.csv"):
            tickers.add(p.name.split("_combined_df.csv")[0])
    return sorted(tickers)


def run_module(module_path, extra_args=None):
    """Run a Python module by path using current interpreter."""
    import subprocess
    cmd = [sys.executable, str(module_path)] + (extra_args or [])
    print(f"\n>>> Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd} (exit {result.returncode})")


def ensure_dirs():
    (REPORTS_DIR / "plots").mkdir(parents=True, exist_ok=True)


def summarize_outputs():
    summary = {
        "results_json": str(REPORTS_DIR / "forecast_results.json"),
        "forecasts_csv": str(REPORTS_DIR / "all_forecasts.csv"),
        "plots_dir": str(REPORTS_DIR / "plots")
    }
    print("\nPipeline outputs:")
    for k, v in summary.items():
        exists = Path(v).exists()
        print(f"- {k}: {v} {'(exists)' if exists else '(missing)'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="End-to-end FRAAF pipeline")
    parser.add_argument("--tickers", nargs="*", help="Limit pipeline to specific tickers (e.g., nvda msft)")
    parser.add_argument("--skip-extraction", action="store_true", help="Skip extraction step")
    parser.add_argument("--skip-ratios", action="store_true", help="Skip ratio computation step")
    parser.add_argument("--skip-forecasts", action="store_true", help="Skip forecasting step")
    args = parser.parse_args()

    print("=" * 80)
    print("FRAAF Pipeline: Extraction → Ratios → Forecasts")
    print("=" * 80)

    ensure_dirs()

    # Decide tickers
    tickers = args.tickers or discover_tickers()
    print(f"Tickers: {', '.join(tickers) if tickers else '(none found)'}")

    # 1) Extraction (optional; requires server tooling)
    if not args.skip_extraction:
        print("\n[1/3] Extraction step (skipped: not wired in CLI)")
        print("Hint: Use extract_company.py or the dashboard’s Fetch & Add to populate Raw/Processed Data.")
    else:
        print("\n[1/3] Extraction step skipped")

    # 2) Ratios
    if not args.skip_ratios:
        print("\n[2/3] Computing financial ratios")
        ratios_script = ROOT / "compute_all_ratios.py"
        if ratios_script.exists():
            try:
                run_module(ratios_script)
            except Exception as e:
                print(f"Ratios step failed: {e}")
        else:
            print("compute_all_ratios.py not found; skipping ratios.")
    else:
        print("\n[2/3] Ratios step skipped")

    # 3) Forecasts
    if not args.skip_forecasts:
        print("\n[3/3] Running forecasting models (ARIMA, SARIMA, Prophet)")
        models_script = ROOT / "models" / "modelsA_P.py"
        if models_script.exists():
            try:
                extra = []
                if args.tickers:
                    extra = ["--tickers", *args.tickers]
                run_module(models_script, extra_args=extra)
            except Exception as e:
                print(f"Forecasting step failed: {e}")
        else:
            print("models/modelsA_P.py not found; skipping forecasts.")
    else:
        print("\n[3/3] Forecasts step skipped")

    # Summary
    outputs = summarize_outputs()
    print("\nDone.")


if __name__ == "__main__":
    main()

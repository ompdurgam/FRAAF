"""
ARIMA & Prophet Time Series Forecasting for Financial Data
Forecast revenue, net income, risk scores, and other key metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
import json
import os

warnings.filterwarnings('ignore')

# Time Series Models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    print("Prophet not installed. Install with: pip install prophet")
    PROPHET_AVAILABLE = False

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    # Input directories (project-relative)
    RATIOS_DIR = os.path.join('Data Files', 'Financial Ratios')
    RAW_DIR = os.path.join('Data Files', 'Processed Data')
    EXTRACTED_DIR = os.path.join('Data Files', 'Raw Data', 'Extracted Data')
    
    # Output (under reports)
    OUTPUT_DIR = os.path.join('reports', 'forecasts')
    PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
    RESULTS_FILE = os.path.join(OUTPUT_DIR, 'forecast_results.json')
    FORECAST_CSV = os.path.join(OUTPUT_DIR, 'all_forecasts.csv')
    MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')
    
    # Forecasting parameters
    FORECAST_PERIODS = 8  # Number of periods to forecast (e.g., 8 quarters = 2 years)
    TRAIN_TEST_SPLIT = 0.8  # 80% train, 20% test
    
    # Metrics to forecast
    METRICS_TO_FORECAST = [
        'revenues',
        'net_income',
        'operating_income',
        'gross_profit',
        'total_assets',
        'total_equity',
        'free_cash_flow',
        'net_profit_margin',
        'return_on_equity',
        'debt_to_equity',
        'current_ratio',
        'risk_score'
    ]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def check_stationarity(series, name='Series'):
    """Check if time series is stationary using ADF test"""
    s = pd.Series(series).dropna()
    print(f"\n{'='*60}")
    print(f"Stationarity Test for {name}")
    print(f"{'='*60}")
    if len(s) == 0:
        print("Series has no valid values; treating as NON-STATIONARY")
        return False
    if s.nunique() <= 1:
        print("Series appears constant; treating as STATIONARY")
        return True
    try:
        result = adfuller(s)
    except Exception as e:
        print(f"ADF test failed: {e}. Treating as NON-STATIONARY")
        return False
    print(f"ADF Statistic: {result[0]:.6f}")
    print(f"p-value: {result[1]:.6f}")
    print(f"Critical Values:")
    for key, value in result[4].items():
        print(f"  {key}: {value:.3f}")
    if result[1] <= 0.05:
        print(f"✓ {name} is STATIONARY (p-value ≤ 0.05)")
        return True
    else:
        print(f"✗ {name} is NON-STATIONARY (p-value > 0.05)")
        print("  → Consider differencing or transformation")
        return False


def calculate_metrics(actual, predicted, model_name='Model'):
    """Calculate forecasting accuracy metrics"""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    
    # R-squared
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    print(f"\n{model_name} Performance Metrics:")
    print(f"  MAE:  {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")
    print(f"  R²:   {r2:.4f}")
    
    
def parse_metric_tag(tag):
    """Parse metric_tag like 'revenues_msft_10K' -> (metric, ticker, dtype)."""
    try:
        parts = str(tag).split('_')
        dtype = parts[-1]
        ticker = parts[-2]
        metric = '_'.join(parts[:-2])
        return metric, ticker, dtype
    except Exception:
        return None, None, None

    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'r2': r2
    }


def plot_forecast(train, test, forecast, title, filename):
    """Plot time series with forecast"""
    plt.figure(figsize=(14, 6))
    
    # Plot training data
    plt.plot(range(len(train)), train.values, label='Training Data', 
             color='blue', linewidth=2)
    
    # Plot test data
    test_index = range(len(train), len(train) + len(test))
    plt.plot(test_index, test.values, label='Actual Test Data', 
             color='green', linewidth=2, marker='o')
    
    # Plot forecast
    if len(forecast) == len(test):
        plt.plot(test_index, forecast, label='Forecast', 
                color='red', linewidth=2, linestyle='--', marker='x')
    else:
        # Future forecast beyond test data
        forecast_index = range(len(train), len(train) + len(forecast))
        plt.plot(forecast_index, forecast, label='Forecast', 
                color='red', linewidth=2, linestyle='--', marker='x')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Time Period', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    os.makedirs(Config.PLOTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(Config.PLOTS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# ARIMA MODELING
# ============================================================================

def auto_arima_order(series, max_p=3, max_d=2, max_q=3):
    """
    Find best ARIMA order using grid search on AIC
    """
    print("\nFinding optimal ARIMA parameters...")
    
    best_aic = np.inf
    best_order = None
    best_model = None
    
    # Grid search with reduced parameter space
    for p in range(max_p + 1):
        for d in range(max_d + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(series, order=(p, d, q))
                    # Add method and maxiter to help convergence
                    fitted = model.fit(method='lbfgs', maxiter=200, disp=False)
                    
                    # Check if converged
                    if hasattr(fitted, 'mle_retvals') and fitted.mle_retvals is not None:
                        if fitted.mle_retvals.get('converged', True):
                            if fitted.aic < best_aic:
                                best_aic = fitted.aic
                                best_order = (p, d, q)
                                best_model = fitted
                except Exception as e:
                    continue
    
    # Fallback to simple model if no convergence
    if best_order is None:
        print("⚠ No model converged. Using simple ARIMA(1,1,1)")
        try:
            model = ARIMA(series, order=(1, 1, 1))
            best_model = model.fit(method='lbfgs', maxiter=500, disp=False)
            best_order = (1, 1, 1)
            best_aic = best_model.aic
        except:
            print("⚠ Even simple model failed. Using ARIMA(0,1,0) - Random Walk")
            model = ARIMA(series, order=(0, 1, 0))
            best_model = model.fit(disp=False)
            best_order = (0, 1, 0)
            best_aic = best_model.aic
    
    print(f"Best ARIMA order: {best_order} with AIC: {best_aic:.2f}")
    return best_order, best_model


def forecast_arima(series, train_size, forecast_periods, metric_name):
    """
    ARIMA forecasting with automatic order selection and convergence handling
    """
    print(f"\n{'='*80}")
    print(f"ARIMA FORECASTING: {metric_name}")
    print(f"{'='*80}")
    
    # Clean data - more aggressive cleaning
    series_clean = series.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN with interpolation
    series_clean = series_clean.interpolate(method='linear', limit_direction='both')
    series_clean = series_clean.fillna(method='bfill').fillna(method='ffill')
    series_clean = series_clean.dropna()
    
    if len(series_clean) < 10:
        print(f"Insufficient data for {metric_name} (need at least 10 points)")
        return None
    
    # Remove extreme outliers
    q1 = series_clean.quantile(0.25)
    q3 = series_clean.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 3 * iqr
    upper_bound = q3 + 3 * iqr
    series_clean = series_clean.clip(lower_bound, upper_bound)
    
    # Split data
    train = series_clean[:train_size]
    test = series_clean[train_size:]
    
    print(f"Train size: {len(train)}, Test size: {len(test)}")
    
    # Check stationarity
    is_stationary = check_stationarity(train, metric_name)
    
    # Find best ARIMA order
    try:
        best_order, fitted_model = auto_arima_order(train)
        
        # Check convergence
        converged = True
        if hasattr(fitted_model, 'mle_retvals') and fitted_model.mle_retvals is not None:
            converged = fitted_model.mle_retvals.get('converged', True)
        
        if not converged:
            print("⚠ Model did not fully converge but will use results")
        
        # Forecast on test set
        if len(test) > 0:
            test_forecast = fitted_model.forecast(steps=len(test))
            metrics = calculate_metrics(test.values, test_forecast, 'ARIMA')
        else:
            test_forecast = np.array([])
            metrics = {}
        
        # Forecast future periods
        future_forecast = fitted_model.forecast(steps=forecast_periods)
        
        # Save model for 10K
        metric, ticker, dtype = parse_metric_tag(metric_name)
        if dtype == '10K':
            try:
                os.makedirs(Config.MODELS_DIR, exist_ok=True)
                model_path = os.path.join(Config.MODELS_DIR, f'arima_{metric}_{ticker}_{dtype}.pkl')
                fitted_model.save(model_path)
                print(f"Saved ARIMA model -> {model_path}")
            except Exception as e:
                print(f"Failed to save ARIMA model: {e}")
        
        # Plot
        plot_forecast(train, test, test_forecast, 
                     f'ARIMA{best_order} Forecast: {metric_name}',
                     f'arima_{metric_name.lower().replace(" ", "_")}.png')
        
        return {
            'model': 'ARIMA',
            'order': best_order,
            'converged': converged,
            'test_forecast': test_forecast.tolist() if len(test) > 0 else [],
            'future_forecast': future_forecast.tolist(),
            'metrics': metrics,
            'aic': fitted_model.aic
        }
    
    except Exception as e:
        print(f"ARIMA failed for {metric_name}: {e}")
        
        # Try simple exponential smoothing as fallback
        try:
            print("Trying simple exponential smoothing fallback...")
            from scipy import signal
            
            # Simple moving average forecast
            window = min(4, len(train))
            smoothed = train.rolling(window=window).mean()
            last_values = train.tail(window).mean()
            
            # Simple forecast: repeat last average
            test_forecast = np.array([last_values] * len(test))
            future_forecast = np.array([last_values] * forecast_periods)
            
            if len(test) > 0:
                metrics = calculate_metrics(test.values, test_forecast, 'Simple Average')
            else:
                metrics = {}

            # Plot fallback forecast to keep dashboard visuals consistent
            plot_forecast(
                train,
                test,
                test_forecast,
                f'Simple Average Forecast: {metric_name}',
                f'arima_{metric_name.lower().replace(" ", "_")}.png'
            )
            
            return {
                'model': 'ARIMA_FALLBACK',
                'order': 'Moving Average',
                'converged': True,
                'test_forecast': test_forecast.tolist(),
                'future_forecast': future_forecast.tolist(),
                'metrics': metrics
            }
        except:
            return None


# ============================================================================
# SARIMA MODELING (Seasonal ARIMA)
# ============================================================================

def forecast_sarima(series, train_size, forecast_periods, metric_name, seasonal_period=4):
    """
    SARIMA forecasting for seasonal data with convergence handling
    """
    print(f"\n{'='*80}")
    print(f"SARIMA FORECASTING: {metric_name}")
    print(f"{'='*80}")
    
    # Clean data
    series_clean = series.replace([np.inf, -np.inf], np.nan)
    series_clean = series_clean.interpolate(method='linear', limit_direction='both')
    series_clean = series_clean.fillna(method='bfill').fillna(method='ffill')
    series_clean = series_clean.dropna()
    
    if len(series_clean) < seasonal_period * 3:
        print(f"Insufficient data for SARIMA (need at least {seasonal_period * 3} points)")
        return None
    
    # Split data
    train = series_clean[:train_size]
    test = series_clean[train_size:]
    
    print(f"Train size: {len(train)}, Test size: {len(test)}")
    
    try:
        # Try simpler SARIMA first
        model = SARIMAX(train, 
                       order=(1, 1, 1),
                       seasonal_order=(1, 0, 1, seasonal_period),
                       enforce_stationarity=False,
                       enforce_invertibility=False)
        
        # Fit with better convergence settings
        fitted = model.fit(method='lbfgs', maxiter=500, disp=False)
        
        converged = True
        if hasattr(fitted, 'mle_retvals') and fitted.mle_retvals is not None:
            converged = fitted.mle_retvals.get('converged', True)
        
        if not converged:
            print("⚠ SARIMA did not fully converge, trying alternative...")
            # Try without seasonal differencing
            model = SARIMAX(train,
                           order=(1, 1, 1),
                           seasonal_order=(0, 0, 1, seasonal_period),
                           enforce_stationarity=False,
                           enforce_invertibility=False)
            fitted = model.fit(method='powell', maxiter=1000, disp=False)
        
        print(f"SARIMA - AIC: {fitted.aic:.2f}")
        
        # Forecast on test set
        if len(test) > 0:
            test_forecast = fitted.forecast(steps=len(test))
            metrics = calculate_metrics(test.values, test_forecast, 'SARIMA')
        else:
            test_forecast = np.array([])
            metrics = {}
        
        # Forecast future periods
        future_forecast = fitted.forecast(steps=forecast_periods)
        
        # Save model for 10Q
        metric, ticker, dtype = parse_metric_tag(metric_name)
        if dtype == '10Q':
            try:
                os.makedirs(Config.MODELS_DIR, exist_ok=True)
                model_path = os.path.join(Config.MODELS_DIR, f'sarima_{metric}_{ticker}_{dtype}.pkl')
                fitted.save(model_path)
                print(f"Saved SARIMA model -> {model_path}")
            except Exception as e:
                print(f"Failed to save SARIMA model: {e}")
        
        # Plot
        plot_forecast(train, test, test_forecast,
                     f'SARIMA Forecast: {metric_name}',
                     f'sarima_{metric_name.lower().replace(" ", "_")}.png')
        
        return {
            'model': 'SARIMA',
            'order': (1, 1, 1),
            'seasonal_order': (1, 0, 1, seasonal_period),
            'converged': converged,
            'test_forecast': test_forecast.tolist() if len(test) > 0 else [],
            'future_forecast': future_forecast.tolist(),
            'metrics': metrics,
            'aic': fitted.aic
        }
    
    except Exception as e:
        print(f"SARIMA failed for {metric_name}: {e}")
        print("Falling back to ARIMA...")
        return None


# ============================================================================
# PROPHET MODELING
# ============================================================================

def forecast_prophet(series, dates, train_size, forecast_periods, metric_name):
    """
    Prophet forecasting (handles trends, seasonality, holidays)
    """
    if not PROPHET_AVAILABLE:
        print("Prophet not available. Skipping Prophet forecast.")
        return None
    
    print(f"\n{'='*80}")
    print(f"PROPHET FORECASTING: {metric_name}")
    print(f"{'='*80}")
    
    # Clean data
    series_clean = series.replace([np.inf, -np.inf], np.nan).fillna(method='ffill').fillna(method='bfill')
    
    if len(series_clean) < 10:
        print(f"Insufficient data for {metric_name}")
        return None
    
    # Prepare data for Prophet (needs 'ds' and 'y' columns)
    df_prophet = pd.DataFrame({
        'ds': pd.to_datetime(dates[:len(series_clean)]),
        'y': series_clean.values
    })
    
    # Split data
    train_df = df_prophet[:train_size]
    test_df = df_prophet[train_size:]
    
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    
    try:
        # Initialize Prophet
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.05
        )
        
        # Fit model
        model.fit(train_df)
        
        # Create future dataframe with frequency based on dtype
        metric, ticker, dtype = parse_metric_tag(metric_name)
        freq = 'Y' if dtype == '10K' else 'Q'
        future = model.make_future_dataframe(periods=forecast_periods, freq=freq)
        
        # Predict
        forecast = model.predict(future)
        
        # Extract test forecast
        test_forecast = forecast.iloc[train_size:train_size + len(test_df)]['yhat'].values
        
        # Calculate metrics
        if len(test_df) > 0:
            metrics = calculate_metrics(test_df['y'].values, test_forecast, 'Prophet')
        else:
            metrics = {}
        
        # Future forecast
        future_forecast = forecast.iloc[-forecast_periods:]['yhat'].values
        
        # Plot with Prophet's built-in plotting (lightweight save)
        try:
            fig = model.plot(forecast)
            plt.title(f'Prophet Forecast: {metric_name}')
            plt.tight_layout()
            plt.savefig(os.path.join(Config.PLOTS_DIR, f'prophet_{metric_name.lower().replace(" ", "_")}.png'), 
                       dpi=150, bbox_inches='tight')
            plt.close()
            fig2 = model.plot_components(forecast)
            plt.tight_layout()
            plt.savefig(os.path.join(Config.PLOTS_DIR, f'prophet_components_{metric_name.lower().replace(" ", "_")}.png'),
                       dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Prophet plot save failed: {e}")
        
        # Save model for 10K
        if dtype == '10K':
            try:
                from prophet.serialize import model_to_json
                os.makedirs(Config.MODELS_DIR, exist_ok=True)
                model_json = model_to_json(model)
                out_path = os.path.join(Config.MODELS_DIR, f'prophet_{metric}_{ticker}_{dtype}.json')
                with open(out_path, 'w') as f:
                    f.write(model_json)
                print(f"Saved Prophet model -> {out_path}")
            except Exception as e:
                print(f"Failed to save Prophet model: {e}")
        
        return {
            'model': 'Prophet',
            'test_forecast': test_forecast.tolist() if len(test_df) > 0 else [],
            'future_forecast': future_forecast.tolist(),
            'metrics': metrics,
            'forecast_dates': forecast.iloc[-forecast_periods:]['ds'].dt.strftime('%Y-%m-%d').tolist()
        }
    
    except Exception as e:
        print(f"Prophet failed for {metric_name}: {e}")
        return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def discover_tickers(ratios_dir, raw_dir):
    """Discover tickers from ratios and extracted 10K/10Q sources (no combined)."""
    tickers = set()
    if os.path.isdir(ratios_dir):
        for root, _, files in os.walk(ratios_dir):
            for fn in files:
                if fn.endswith('_ratios.csv'):
                    tickers.add(fn.split('_ratios.csv')[0])
    if os.path.isdir(Config.EXTRACTED_DIR):
        for root, _, files in os.walk(Config.EXTRACTED_DIR):
            for fn in files:
                if fn.startswith('extracted_data_10K_') and fn.endswith('.csv'):
                    tickers.add(fn.replace('extracted_data_10K_','').replace('.csv',''))
                if fn.startswith('extracted_data_10Q_') and fn.endswith('.csv'):
                    tickers.add(fn.replace('extracted_data_10Q_','').replace('.csv',''))
    return sorted(tickers)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run forecasting models for selected tickers")
    parser.add_argument("--tickers", nargs="*", help="Limit forecasting to specific tickers")
    args = parser.parse_args()

    print("="*80)
    print("TIME SERIES FORECASTING: ARIMA & PROPHET")
    print("="*80)
    
    # Create output directories
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(Config.PLOTS_DIR, exist_ok=True)
    
    discovered = discover_tickers(Config.RATIOS_DIR, Config.RAW_DIR)
    if not discovered:
        print("ERROR: No ticker files found in Data Files directories.")
        return
    
    if args.tickers:
        wanted = {t.lower() for t in args.tickers}
        tickers = [t for t in discovered if t.lower() in wanted]
    else:
        tickers = discovered
    
    print(f"\nFound tickers: {', '.join(discovered)}")
    print(f"Running for: {', '.join(tickers)}")

    # Aggregated results across all tickers
    all_results = {}
    all_forecasts = []

    for ticker in tickers:
        print("\n" + "-"*80)
        print(f"Processing {ticker}")
        print("-"*80)

        paths = {
            '10K': os.path.join(Config.EXTRACTED_DIR, f"extracted_data_10K_{ticker}.csv"),
            '10Q': os.path.join(Config.EXTRACTED_DIR, f"extracted_data_10Q_{ticker}.csv"),
        }

        for dtype, raw_path in paths.items():
            if not os.path.exists(raw_path):
                print(f"Source {dtype} not found for {ticker}")
                continue
            try:
                df_raw = pd.read_csv(raw_path)
                print(f"Loaded {dtype} raw: {len(df_raw)} rows")
            except Exception as e:
                print(f"Failed to load {dtype} raw for {ticker}: {e}")
                continue
            df = df_raw.copy()
            ratio_path = os.path.join(Config.RATIOS_DIR, f"{ticker}_{dtype}_ratios.csv")
            df_ratios_dtype = None
            if os.path.exists(ratio_path):
                try:
                    df_ratios_dtype = pd.read_csv(ratio_path)
                except Exception:
                    df_ratios_dtype = None
            if df_ratios_dtype is not None and 'report_period' in df.columns and 'report_period' in df_ratios_dtype.columns:
                try:
                    df = df.merge(df_ratios_dtype, on='report_period', how='left', suffixes=('', '_ratio'))
                except Exception:
                    pass
            if 'free_cash_flow' not in df.columns and {'cash_from_operations','capital_expenditures'}.issubset(df.columns):
                df['free_cash_flow'] = df['cash_from_operations'] - df['capital_expenditures']

            date_col = None
            for c in ['report_period', 'filing_date', 'Date', 'date']:
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c], errors='coerce')
                    date_col = c
                    break
            if date_col:
                df = df.sort_values(by=date_col).reset_index(drop=True)
            dates = df[date_col] if date_col else pd.Series(pd.RangeIndex(len(df)))

            print(f"Rows: {len(df)} | Columns: {len(df.columns)} | Source: {dtype}")

            train_size = int(len(df) * Config.TRAIN_TEST_SPLIT)
            test_size = len(df) - train_size
            # Forecast horizons per dtype: 10K -> 3 years; 10Q -> 5 quarters
            forecast_periods = 3 if dtype == '10K' else 5
            print(f"Split: {train_size} train, {test_size} test | Horizon: {forecast_periods}")

            ticker_results = {}

            for metric in Config.METRICS_TO_FORECAST:
                if metric not in df.columns:
                    print(f"⚠ Metric '{metric}' not found for {ticker}. Skipping...")
                    continue

                series = df[metric]
                metric_tag = f"{metric}_{ticker}_{dtype}"

                print(f"\n# Forecasting {metric} for {ticker} ({dtype})")
                metric_results = {}

                # Models per dtype
                if dtype == '10K':
                    arima_result = forecast_arima(series, train_size, forecast_periods, metric_tag)
                    if arima_result:
                        metric_results['arima'] = arima_result
                    prophet_result = forecast_prophet(series, dates, train_size, forecast_periods, metric_tag)
                    if prophet_result:
                        metric_results['prophet'] = prophet_result
                elif dtype == '10Q':
                    sarima_result = forecast_sarima(series, train_size, forecast_periods, metric_tag)
                    if sarima_result:
                        metric_results['sarima'] = sarima_result

                if metric_results:
                    ticker_results[metric] = metric_results
                    for model_name, result in metric_results.items():
                        future = result.get('future_forecast', [])
                        for i, value in enumerate(future):
                            all_forecasts.append({
                                'ticker': f"{ticker}_{dtype}",
                                'metric': metric,
                                'model': model_name,
                                'period': i + 1,
                                'forecast_value': value
                            })

            all_results[f"{ticker}_{dtype}"] = ticker_results
    
    # Save results
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    # Save JSON
    with open(Config.RESULTS_FILE, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"✓ Results saved to {Config.RESULTS_FILE}")
    
    # Save CSV
    forecast_df = pd.DataFrame(all_forecasts)
    forecast_df.to_csv(Config.FORECAST_CSV, index=False)
    print(f"✓ Forecasts saved to {Config.FORECAST_CSV}")
    
    # Summary
    print("\n" + "="*80)
    print("FORECASTING SUMMARY")
    print("="*80)
    
    for metric, results in all_results.items():
        print(f"\n{metric}:")
        for model, result in results.items():
            if 'metrics' in result and result['metrics']:
                print(f"  {model.upper()}: MAPE = {result['metrics'].get('mape', 'N/A'):.2f}%")
    
    print("\n" + "="*80)
    print("EXECUTION COMPLETED!")
    print("="*80)
    print(f"\nCheck '{Config.PLOTS_DIR}' for forecast plots")
    print(f"Check '{Config.RESULTS_FILE}' for detailed results")


if __name__ == "__main__":
    main()

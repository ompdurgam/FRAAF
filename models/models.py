"""
Financial Risk Classification & Forecasting Script
Handles single-class error and provides multiple modeling approaches
"""

import pandas as pd
import numpy as np
import json
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                            mean_absolute_error, mean_squared_error, r2_score,
                            accuracy_score, precision_recall_fscore_support)

# Time Series
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    STATSMODELS_AVAILABLE = True
except:
    STATSMODELS_AVAILABLE = False
    print("Warning: statsmodels not available. ARIMA models will be skipped.")

# Deep Learning (optional)
try:
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TENSORFLOW_AVAILABLE = True
except:
    TENSORFLOW_AVAILABLE = False
    print("Warning: tensorflow not available. LSTM models will be skipped.")

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Project-relative directories
    DATA_DIR = os.path.join('Data Files', 'Financial Ratios')
    OUTPUT_DIR = os.path.join('reports')
    PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, 'predictions')
    METRICS_FILE = os.path.join(OUTPUT_DIR, 'metrics.json')
    
    # Risk scoring thresholds
    RISK_THRESHOLDS = {
        'current_ratio_low': 1.0,
        'current_ratio_medium': 1.5,
        'debt_to_equity_high': 2.0,
        'debt_to_equity_medium': 1.0,
        'net_margin_negative': 0,
        'net_margin_low': 5,
        'roe_low': 5,
        'fcf_negative': 0,
        'cf_to_debt_low': 20
    }

# ============================================================================
# RISK LABELING FUNCTIONS
# ============================================================================

def create_comprehensive_risk_score(df):
    """
    Create risk classification based on multiple financial indicators
    Returns: risk_class (0=Low, 1=Medium, 2=High) and risk_score (0-100)
    """
    risk_points = pd.Series(0, index=df.index, dtype=float)
    
    # 1. Liquidity Risk (0-25 points)
    if 'current_ratio' in df.columns:
        risk_points += np.where(df['current_ratio'] < Config.RISK_THRESHOLDS['current_ratio_low'], 25, 0)
        risk_points += np.where(
            (df['current_ratio'] >= Config.RISK_THRESHOLDS['current_ratio_low']) & 
            (df['current_ratio'] < Config.RISK_THRESHOLDS['current_ratio_medium']), 15, 0
        )
    
    if 'quick_ratio' in df.columns:
        risk_points += np.where(df['quick_ratio'] < 0.5, 10, 0)
    
    # 2. Leverage Risk (0-25 points)
    if 'debt_to_equity' in df.columns:
        risk_points += np.where(df['debt_to_equity'] > Config.RISK_THRESHOLDS['debt_to_equity_high'], 25, 0)
        risk_points += np.where(
            (df['debt_to_equity'] > Config.RISK_THRESHOLDS['debt_to_equity_medium']) & 
            (df['debt_to_equity'] <= Config.RISK_THRESHOLDS['debt_to_equity_high']), 15, 0
        )
    
    # 3. Profitability Risk (0-25 points)
    if 'net_profit_margin' in df.columns:
        risk_points += np.where(df['net_profit_margin'] < Config.RISK_THRESHOLDS['net_margin_negative'], 25, 0)
        risk_points += np.where(
            (df['net_profit_margin'] >= Config.RISK_THRESHOLDS['net_margin_negative']) & 
            (df['net_profit_margin'] < Config.RISK_THRESHOLDS['net_margin_low']), 15, 0
        )
    
    if 'return_on_equity' in df.columns:
        risk_points += np.where(df['return_on_equity'] < Config.RISK_THRESHOLDS['roe_low'], 10, 0)
    
    # 4. Cash Flow Risk (0-25 points)
    if 'free_cash_flow' in df.columns:
        risk_points += np.where(df['free_cash_flow'] < Config.RISK_THRESHOLDS['fcf_negative'], 25, 0)
    
    if 'cash_flow_to_debt' in df.columns:
        risk_points += np.where(df['cash_flow_to_debt'] < Config.RISK_THRESHOLDS['cf_to_debt_low'], 15, 0)
    
    # Normalize to 0-100
    risk_score = risk_points.clip(0, 100)
    
    # Create risk classes
    risk_class = pd.cut(risk_score, 
                        bins=[-1, 30, 60, 100], 
                        labels=[0, 1, 2],  # 0=Low, 1=Medium, 2=High
                        include_lowest=True)
    
    return risk_class, risk_score


def create_altman_z_risk_class(df):
    """Create risk classes based on Altman Z-Score"""
    if 'altman_z_score' not in df.columns:
        return None, None
    
    risk_class = pd.cut(df['altman_z_score'],
                        bins=[-np.inf, 1.81, 2.99, np.inf],
                        labels=[2, 1, 0])  # 2=High risk, 1=Medium, 0=Low
    
    return risk_class, df['altman_z_score']

# ============================================================================
# MODELING FUNCTIONS
# ============================================================================

def train_classification_model(X_train, X_test, y_train, y_test, model_name='RandomForest'):
    """Train classification model for risk prediction"""
    
    print(f"\n{'='*60}")
    print(f"Training Classification Model: {model_name}")
    print(f"{'='*60}")
    
    # Check class distribution
    print(f"Training set class distribution:\n{pd.Series(y_train).value_counts().sort_index()}")
    print(f"\nTest set class distribution:\n{pd.Series(y_test).value_counts().sort_index()}")
    
    # Select model
    if model_name == 'RandomForest':
        model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    elif model_name == 'LogisticRegression':
        model = LogisticRegression(random_state=42, max_iter=1000)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_train = model.predict(X_train)
    
    # Metrics
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred)
    
    print(f"\nTrain Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Feature importance (if available)
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Feature Importances:")
        print(feature_importance.head(10).to_string(index=False))
    
    return model, {
        'model_type': 'classification',
        'model_name': model_name,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'n_classes': len(np.unique(y_train))
    }


def train_regression_model(X_train, X_test, y_train, y_test, model_name='RandomForest'):
    """Train regression model for continuous risk score prediction"""
    
    print(f"\n{'='*60}")
    print(f"Training Regression Model: {model_name}")
    print(f"{'='*60}")
    
    # Select model
    if model_name == 'RandomForest':
        model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    elif model_name == 'GradientBoosting':
        model = GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
    elif model_name == 'LinearRegression':
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_train = model.predict(X_train)
    
    # Metrics
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred)
    
    print(f"\nTrain MAE: {train_mae:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Train R²: {train_r2:.4f}")
    print(f"Test R²: {test_r2:.4f}")
    
    # Feature importance (if available)
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Feature Importances:")
        print(feature_importance.head(10).to_string(index=False))
    
    return model, {
        'model_type': 'regression',
        'model_name': model_name,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_r2': train_r2,
        'test_r2': test_r2
    }


def forecast_arima(series, periods=4):
    """Simple ARIMA forecasting"""
    if not STATSMODELS_AVAILABLE or len(series) < 10:
        return None
    
    try:
        # Remove NaN and infinite values
        series_clean = series.replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(series_clean) < 10:
            return None
        
        # Fit ARIMA
        model = ARIMA(series_clean, order=(1, 1, 1))
        fitted = model.fit()
        
        # Forecast
        forecast = fitted.forecast(steps=periods)
        
        return forecast.values
    except Exception as e:
        print(f"ARIMA forecast failed: {e}")
        return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def discover_ratio_files(ratios_dir: str) -> list[str]:
    files = []
    for root, _, filenames in os.walk(ratios_dir):
        for fn in filenames:
            if fn.endswith('_ratios.csv'):
                files.append(os.path.join(root, fn))
    return sorted(files)

def main():
    print("="*80)
    print("FINANCIAL RISK CLASSIFICATION & FORECASTING")
    print("="*80)
    
    # Discover input files
    ratios_dir = Config.DATA_DIR
    print(f"\nLooking for ratio files under: {ratios_dir}")
    ratio_files = discover_ratio_files(ratios_dir)
    if not ratio_files:
        print("ERROR: No *_ratios.csv files found under Data Files/Financial Ratios.")
        return

    # Prepare output directories
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(Config.PREDICTIONS_DIR, exist_ok=True)

    # Aggregate metrics across tickers
    all_metrics: dict[str, dict] = {}

    for path in ratio_files:
        fname = os.path.basename(path)
        ticker = fname.split('_ratios.csv')[0]
        print("\n" + "-"*80)
        print(f"Processing {ticker} ({fname})")
        print("-"*80)

        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"Failed to read {fname}: {e}")
            continue

        # Parse and sort by date if available
        date_col = None
        for c in ['report_period', 'filing_date', 'Date', 'date']:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors='coerce')
                date_col = c
                break
        if date_col:
            df = df.sort_values(by=date_col).reset_index(drop=True)

        print(f"Loaded {len(df)} rows, {len(df.columns)} columns")

        # Create risk labels
        df['risk_class'], df['risk_score'] = create_comprehensive_risk_score(df)
        if 'altman_z_score' in df.columns:
            df['risk_class_altman'], _ = create_altman_z_risk_class(df)

        # Clean rows with labels
        df_clean = df.dropna(subset=['risk_class', 'risk_score'])
        print(f"Rows after cleaning: {len(df_clean)} | Unique classes: {df_clean['risk_class'].nunique()}")

        # Feature selection
        feature_cols = [
            'current_ratio', 'quick_ratio', 'cash_ratio',
            'debt_to_equity', 'debt_to_assets', 'equity_ratio',
            'net_profit_margin', 'operating_profit_margin', 'gross_profit_margin',
            'return_on_equity', 'return_on_assets',
            'free_cash_flow', 'cash_flow_to_debt', 'operating_cf_to_sales',
            'asset_turnover', 'working_capital_turnover'
        ]
        available_features = [col for col in feature_cols if col in df_clean.columns]
        X = df_clean[available_features].fillna(0).replace([np.inf, -np.inf], 0)
        y_class = df_clean['risk_class']
        y_score = df_clean['risk_score']

        ticker_metrics: dict[str, dict] = {}

        if len(X) < 10:
            print("Not enough samples to train (need at least 10). Skipping.")
        else:
            # Classification (if multiple classes)
            if y_class.nunique() >= 2:
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y_class, test_size=0.2, random_state=42, stratify=y_class
                    )
                    model_rf, metrics_rf = train_classification_model(
                        X_train, X_test, y_train, y_test, 'RandomForest'
                    )
                    ticker_metrics['classification_rf'] = metrics_rf
                    try:
                        model_lr, metrics_lr = train_classification_model(
                            X_train, X_test, y_train, y_test, 'LogisticRegression'
                        )
                        ticker_metrics['classification_lr'] = metrics_lr
                    except Exception as e:
                        print(f"Logistic Regression failed: {e}")
                except ValueError as e:
                    print(f"Classification failed: {e}")
            else:
                print("Classification skipped: single class in labels.")

            # Regression on risk score
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_score, test_size=0.2, random_state=42
            )
            model_rfr, metrics_rfr = train_regression_model(
                X_train, X_test, y_train, y_test, 'RandomForest'
            )
            ticker_metrics['regression_rf'] = metrics_rfr
            model_gbr, metrics_gbr = train_regression_model(
                X_train, X_test, y_train, y_test, 'GradientBoosting'
            )
            ticker_metrics['regression_gb'] = metrics_gbr

            # Forecasts for a few metrics
            forecasts = {}
            for metric in ['risk_score', 'net_profit_margin', 'return_on_equity']:
                if metric in df_clean.columns:
                    series = df_clean[metric]
                    fc = forecast_arima(series, periods=4)
                    if fc is not None:
                        forecasts[metric] = fc.tolist()
            ticker_metrics['forecasts'] = forecasts

        # Save predictions per ticker
        pred_cols = ['report_period', 'risk_score', 'risk_class']
        existing_pred_cols = [c for c in pred_cols if c in df_clean.columns]
        if existing_pred_cols:
            out_pred = os.path.join(Config.PREDICTIONS_DIR, f"{ticker}_predictions.csv")
            df_clean[existing_pred_cols].to_csv(out_pred, index=False)
            print(f"Saved predictions -> {out_pred}")

        # Collect metrics
        all_metrics[ticker] = ticker_metrics

    # Write aggregated metrics JSON
    with open(Config.METRICS_FILE, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to {Config.METRICS_FILE}")
    print("\n" + "="*80)
    print("EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*80)


if __name__ == "__main__":
    main()
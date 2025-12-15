import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
from pathlib import Path
import warnings
import subprocess
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Financial Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CLEAN MINIMALIST CSS
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    .stApp { background: #FAFBFC; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E8EBED;
    }
    
    h1, h2, h3 { color: #1F2937; font-weight: 600; }
    
    .stButton>button {
        background: #3B82F6;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    
    .stButton>button:hover {
        background: #2563EB;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    
    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 600;
        color: #1F2937;
    }
    
    [data-testid="stMetricLabel"] {
        color: #6B7280;
        font-weight: 500;
        font-size: 0.9rem;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-bottom: 2px solid transparent;
        color: #6B7280;
        font-weight: 500;
        padding: 12px 20px;
    }
    
    .stTabs [data-baseweb="tab"]:hover { color: #3B82F6; }
    
    .stTabs [aria-selected="true"] {
        border-bottom: 2px solid #3B82F6;
        color: #3B82F6;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DASHBOARD CLASS
# ============================================================================
class FinancialDashboard:
    def __init__(self):
        self.colors = {
            'primary': '#3B82F6',
            'secondary': '#8B5CF6',
            'success': '#10B981',
            'warning': '#F59E0B',
            'danger': '#EF4444',
            'neutral': '#6B7280',
        }
        
        self.chart_template = {
            'layout': {
                'paper_bgcolor': 'white',
                'plot_bgcolor': 'white',
                'font': {'family': 'Inter', 'color': '#1F2937'},
                'xaxis': {'showgrid': True, 'gridcolor': '#F3F4F6', 'linecolor': '#E5E7EB'},
                'yaxis': {'showgrid': True, 'gridcolor': '#F3F4F6', 'linecolor': '#E5E7EB'},
            }
        }
    
    def calculate_metrics(self, df):
        """Calculate all financial ratios and risk indicators"""
        import numpy as np
        
        # helper for safe division
        def safe_div(a, b, default=0.0):
            return np.where(b != 0, a / b, default)
        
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
        
        # Risk Indicators (original tight thresholds to create more 0/1 variance)
        df['liquidity_risk'] = ((df['current_ratio'] < 1.5) | (df['quick_ratio'] < 1.0)).astype(int)
        df['leverage_risk'] = ((df['debt_to_equity'] > 2.0) | (df['debt_to_assets'] > 0.6)).astype(int)
        df['profitability_risk'] = ((df['net_profit_margin'] < 5) | (df['roe'] < 10)).astype(int)
        df['cash_flow_risk'] = ((df['operating_cash_flow_ratio'] < 0.5) | (df['fcf_margin'] < 5)).astype(int)
        df['bankruptcy_risk'] = (df['z_score'] < 2.6).astype(int)
        
        df['risk_score'] = (df['liquidity_risk'] + df['leverage_risk'] + df['profitability_risk'] + 
                           df['cash_flow_risk'] + df['bankruptcy_risk'])
        df['financial_distress'] = (df['risk_score'] >= 2).astype(int)  # keep original threshold
        
        # Replace any remaining inf / nan with nan for sklearn compatibility
        df = df.replace([np.inf, -np.inf], np.nan)
        return df
    
    def create_cash_flow_waterfall(self, df, company):
        """Create cash flow waterfall chart"""
        latest = df.tail(1)
        
        operating_cf = latest['cash_from_operations'].values[0] / 1e9
        capex = -latest['capital_expenditures'].values[0] / 1e9
        fcf = latest['free_cash_flow'].values[0] / 1e9
        
        fig = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "total"],
            x=["Operating Cash Flow", "Capital Expenditures", "Free Cash Flow"],
            y=[operating_cf, capex, 0],
            text=[f"${operating_cf:.1f}B", f"${capex:.1f}B", f"${fcf:.1f}B"],
            textposition="outside",
            connector={"line": {"color": "#E5E7EB"}},
            increasing={"marker": {"color": self.colors['success']}},
            decreasing={"marker": {"color": self.colors['danger']}},
            totals={"marker": {"color": self.colors['primary']}}
        ))
        
        fig.update_layout(
            title=f'{company} Cash Flow Analysis',
            height=400,
            **self.chart_template['layout']
        )
        
        return fig
    
    def create_correlation_network(self, df):
        """Create correlation heatmap"""
        metrics = ['current_ratio', 'debt_to_equity', 'roe', 'net_profit_margin', 
                  'z_score', 'health_score', 'fcf_margin']
        
        corr_matrix = df[metrics].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=[m.replace('_', ' ').title() for m in metrics],
            y=[m.replace('_', ' ').title() for m in metrics],
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 11},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title='Financial Metrics Correlation Matrix',
            height=500,
            paper_bgcolor='white',
            font={'family': 'Inter'}
        )
        
        return fig
    
    def create_rolling_volatility(self, df, metric, window=4):
        """Create rolling volatility chart"""
        values = df[metric]
        rolling_std = values.rolling(window=window).std()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['report_period'],
            y=rolling_std,
            mode='lines',
            name='Volatility',
            line=dict(color=self.colors['primary'], width=2),
            fill='tozeroy',
            fillcolor=f'rgba(59, 130, 246, 0.2)'
        ))
        
        fig.update_layout(
            title=f'{metric.upper()} Volatility Analysis (Rolling {window}Q)',
            xaxis_title='Period',
            yaxis_title='Standard Deviation',
            height=400,
            **self.chart_template['layout']
        )
        
        return fig
    
    def build_ml_models(self, df):
        """Build machine learning models for distress prediction"""
        feature_cols = [
            'current_ratio', 'quick_ratio', 'debt_to_equity', 'debt_to_assets',
            'gross_profit_margin', 'operating_margin', 'net_profit_margin',
            'roa', 'roe', 'operating_cash_flow_ratio', 'fcf_margin',
            'asset_turnover', 'revenue_growth', 'z_score', 'f_score'
        ]
        cols = feature_cols + ['financial_distress']
        df_sub = df[cols].copy()
        for c in feature_cols:
            df_sub[c] = df_sub[c].replace([np.inf, -np.inf], np.nan)
        df_sub[feature_cols] = df_sub[feature_cols].apply(lambda s: s.fillna(s.median()))
        for c in feature_cols:
            ql = df_sub[c].quantile(0.01)
            qh = df_sub[c].quantile(0.99)
            df_sub[c] = df_sub[c].clip(ql, qh)
        df_clean = df_sub.dropna(subset=['financial_distress'])
        X = df_clean[feature_cols]
        y = df_clean['financial_distress']
        if y.nunique() < 2:
            st.info(f"Training skipped: single class {y.value_counts().to_dict()}")
            return None, None
        if len(X) < 8:
            st.info(f"Training skipped: {len(X)} rows after preprocessing")
            return None, None
        min_class_count = y.value_counts().min()
        stratify_arg = y if min_class_count >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=stratify_arg
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        try:
            from imblearn.over_sampling import RandomOverSampler
            ros = RandomOverSampler(random_state=42)
            X_train_scaled, y_train = ros.fit_resample(X_train_scaled, y_train)
        except Exception:
            pass
        pos = int((y_train == 1).sum())
        neg = int((y_train == 0).sum())
        spw = float(neg) / float(max(pos, 1))
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced_subsample'),
            'XGBoost': XGBClassifier(n_estimators=200, random_state=42, eval_metric='logloss', use_label_encoder=False, scale_pos_weight=spw)
        }
        results = {}
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            results[name] = {
                'model': model,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'accuracy': accuracy_score(y_test, y_pred),
                'auc': roc_auc_score(y_test, y_pred_proba),
                'y_test': y_test,
                'feature_importance': model.feature_importances_ if hasattr(model, 'feature_importances_') else None
            }
        return results, feature_cols
    
    def create_roc_comparison(self, results):
        """Create ROC curve comparison"""
        fig = go.Figure()
        
        colors = [self.colors['primary'], self.colors['success'], self.colors['warning']]
        
        for (name, result), color in zip(results.items(), colors):
            fpr, tpr, _ = roc_curve(result['y_test'], result['probabilities'])
            auc = result['auc']
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                name=f'{name} (AUC={auc:.3f})',
                line=dict(color=color, width=3),
                mode='lines'
            ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            name='Random',
            line=dict(color='#9CA3AF', width=2, dash='dash'),
            mode='lines'
        ))
        
        fig.update_layout(
            title='ROC Curve Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=500,
            **self.chart_template['layout']
        )
        
        return fig
    
    def forecast_arima(self, df, company, metric, periods=4):
        """ARIMA forecasting"""
        ts_data = df.set_index('report_period')[metric].dropna()
        
        if len(ts_data) < 8:
            return None, None, None, {'error': 'Insufficient data'}
        
        try:
            model = ARIMA(ts_data, order=(1, 1, 1))
            fitted = model.fit()
            forecast = fitted.forecast(steps=periods)
            ci_df = fitted.get_forecast(steps=periods).conf_int()

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data.values,
                mode='lines+markers',
                name='Historical',
                line=dict(color=self.colors['primary'], width=2),
                marker=dict(size=6)
            ))

            if isinstance(ts_data.index, pd.DatetimeIndex):
                last = ts_data.index.max()
                forecast_dates = pd.date_range(start=last, periods=periods+1, freq='Q')[1:]
            else:
                start_idx = len(ts_data)
                forecast_dates = pd.RangeIndex(start=start_idx, stop=start_idx + periods)

            fig.add_trace(go.Scatter(
                x=forecast_dates,
                y=forecast,
                mode='lines+markers',
                name='ARIMA Forecast',
                line=dict(color=self.colors['danger'], width=2, dash='dash'),
                marker=dict(size=8)
            ))

            try:
                if ci_df is not None and len(ci_df) >= 1:
                    upper = ci_df.iloc[:, 1].values
                    lower = ci_df.iloc[:, 0].values
                else:
                    resid_std = float(np.std(getattr(fitted, 'resid', np.array([0]))))
                    upper = np.array(forecast) + 1.96 * resid_std
                    lower = np.array(forecast) - 1.96 * resid_std

                upper_list = upper.tolist()
                lower_list = lower.tolist()

                fig.add_trace(go.Scatter(
                    x=list(forecast_dates) + list(forecast_dates)[::-1],
                    y=upper_list + lower_list[::-1],
                    fill='toself',
                    fillcolor='rgba(239, 68, 68, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='95% Confidence',
                    showlegend=True
                ))
            except Exception:
                pass
            
            if metric == 'z_score':
                fig.add_hline(y=2.6, line_dash="dash", line_color=self.colors['warning'],
                             annotation_text="Risk Threshold")
            
            fig.update_layout(
                title=f'{company} {metric.upper()} Forecast (ARIMA)',
                xaxis_title='Period',
                yaxis_title=metric.replace('_', ' ').title(),
                height=500,
                **self.chart_template['layout']
            )
            
            return fig, forecast, forecast_dates, {'AIC': fitted.aic, 'BIC': fitted.bic}
        except Exception as e:
            return None, None, None, {'error': str(e)}
    
    def forecast_sarima(self, df, company, metric, periods=4):
        """SARIMA forecasting with seasonality"""
        ts_data = df.set_index('report_period')[metric].dropna()
        
        if len(ts_data) < 8:
            return None, None, None, {'error': 'Insufficient data'}
        
        try:
            model = SARIMAX(ts_data, order=(1, 1, 1), seasonal_order=(1, 1, 1, 4))
            fitted = model.fit(disp=False)
            forecast = fitted.forecast(steps=periods)
            conf_int = fitted.get_forecast(steps=periods).conf_int()
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data.values,
                mode='lines+markers',
                name='Historical',
                line=dict(color=self.colors['primary'], width=2),
                marker=dict(size=6)
            ))
            
            forecast_dates = pd.date_range(start=ts_data.index[-1], periods=periods+1, freq='Q')[1:]
            
            fig.add_trace(go.Scatter(
                x=forecast_dates,
                y=forecast,
                mode='lines+markers',
                name='SARIMA Forecast',
                line=dict(color=self.colors['success'], width=2, dash='dash'),
                marker=dict(size=8, symbol='diamond')
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast_dates.tolist() + forecast_dates.tolist()[::-1],
                y=conf_int.iloc[:, 1].tolist() + conf_int.iloc[:, 0].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(16, 185, 129, 0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                name='95% Confidence',
                showlegend=True
            ))
            
            if metric == 'z_score':
                fig.add_hline(y=2.6, line_dash="dash", line_color=self.colors['warning'],
                             annotation_text="Risk Threshold")
            
            fig.update_layout(
                title=f'{company} {metric.upper()} Forecast (SARIMA)',
                xaxis_title='Period',
                yaxis_title=metric.replace('_', ' ').title(),
                height=500,
                **self.chart_template['layout']
            )
            
            return fig, forecast, forecast_dates, {'AIC': fitted.aic, 'BIC': fitted.bic}
        except Exception as e:
            return None, None, None, {'error': str(e)}
    
    def forecast_prophet(self, df, company, metric, periods=4):
        """Prophet forecasting"""
        if not PROPHET_AVAILABLE:
            return None, None, None, {'error': 'Prophet not installed'}
        
        prophet_df = pd.DataFrame({
            'ds': df['report_period'],
            'y': df[metric]
        }).dropna()
        
        if len(prophet_df) < 8:
            return None, None, None, {'error': 'Insufficient data'}
        
        try:
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                interval_width=0.95
            )
            
            model.fit(prophet_df)
            future = model.make_future_dataframe(periods=periods, freq='Q')
            forecast = model.predict(future)
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=prophet_df['ds'],
                y=prophet_df['y'],
                mode='lines+markers',
                name='Historical',
                line=dict(color=self.colors['primary'], width=2),
                marker=dict(size=6)
            ))
            
            forecast_only = forecast[len(prophet_df):]
            
            fig.add_trace(go.Scatter(
                x=forecast_only['ds'],
                y=forecast_only['yhat'],
                mode='lines+markers',
                name='Prophet Forecast',
                line=dict(color=self.colors['warning'], width=2, dash='dash'),
                marker=dict(size=8, symbol='star')
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast_only['ds'].tolist() + forecast_only['ds'].tolist()[::-1],
                y=forecast_only['yhat_upper'].tolist() + forecast_only['yhat_lower'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(245, 158, 11, 0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                name='95% Confidence',
                showlegend=True
            ))
            
            if metric == 'z_score':
                fig.add_hline(y=2.6, line_dash="dash", line_color=self.colors['danger'],
                             annotation_text="Risk Threshold")
            
            fig.update_layout(
                title=f'{company} {metric.upper()} Forecast (Prophet)',
                xaxis_title='Period',
                yaxis_title=metric.replace('_', ' ').title(),
                height=500,
                **self.chart_template['layout']
            )
            
            return fig, forecast_only['yhat'].values, forecast_only['ds'].values, {}
        except Exception as e:
            return None, None, None, {'error': str(e)}


# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    st.title("Financial Intelligence Platform")
    st.caption("Advanced Analytics for Financial Risk Assessment and Forecasting")
    
    dashboard = FinancialDashboard()
    
    base_dir = Path(__file__).parent
    known_names = {
        'AMZN': 'Amazon',
        'AAPL': 'Apple',
        'GOOGL': 'Google',
        'MSFT': 'Microsoft',
        'NVDA': 'NVIDIA',
        'TSLA': 'Tesla'
    }
    extracted_dir = base_dir.parent / 'Raw Data' / 'Extractred Data'
    symbols = set()
    for p in extracted_dir.glob('extracted_data_10K_*.csv'):
        symbols.add(p.stem.replace('extracted_data_10K_','').upper())
    for p in extracted_dir.glob('extracted_data_10Q_*.csv'):
        symbols.add(p.stem.replace('extracted_data_10Q_','').upper())
    display_options = [f"{known_names.get(sym, sym)} ({sym})" for sym in sorted(symbols)]
    combined_files = {}
    for p in sorted(base_dir.glob('*_combined_df.csv')):
        sym = p.stem.split('_')[0].upper()
        display = f"{known_names.get(sym, sym)} ({sym})"
        combined_files[display] = p.name
    
    with st.sidebar:
        st.header("Company Selection")
        
        selected_company_name = st.selectbox(
            "Select Company",
            options=display_options
        )
        
        company_file = combined_files.get(selected_company_name)
        company_code = selected_company_name.split('(')[1].strip(')')
        data_choice = st.radio("Data source", ["Combined", "10-K", "10-Q"], horizontal=True)
        
        st.divider()
        st.header("Add Company")
        new_ticker = st.text_input("Enter ticker (e.g., META)")
        if st.button("Add Company") and new_ticker:
            with st.spinner(f"Adding {new_ticker}..."):
                try:
                    root_dir = Path(__file__).resolve().parents[2]
                    proc = subprocess.run(
                        ["python", "extract_company.py", new_ticker.strip().upper()],
                        cwd=root_dir,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if proc.returncode == 0:
                        st.success(f"Added {new_ticker.strip().upper()} successfully")
                    else:
                        st.error(f"Failed to add {new_ticker}: {proc.stderr.splitlines()[-1] if proc.stderr else 'Unknown error'}")
                except Exception as e:
                    st.error(f"Error: {e}")
            st.experimental_rerun()
        
        st.header("Navigation")
        page = st.radio(
            "",
            ["Overview", "Financial Metrics", "Risk Analysis", "ML Models", "Forecasting", "Export"],
            label_visibility="collapsed"
        )
        
        st.divider()
    
    with st.spinner(f'Loading {selected_company_name} data...'):
        try:
            code_lower = company_code.lower()
            if data_choice == "Combined":
                if not company_file:
                    st.info("No combined dataset available for this company. Please select 10-K or 10-Q.")
                    return
                df = pd.read_csv(Path(__file__).parent / company_file)
            elif data_choice == "10-K":
                df = pd.read_csv(Path(__file__).parent.parent / 'Raw Data' / 'Extractred Data' / f'extracted_data_10K_{code_lower}.csv')
            else:
                df = pd.read_csv(Path(__file__).parent.parent / 'Raw Data' / 'Extractred Data' / f'extracted_data_10Q_{code_lower}.csv')
            df['company'] = company_code
            df['filing_date'] = pd.to_datetime(df['filing_date'])
            df['report_period'] = pd.to_datetime(df['report_period'])
            df = dashboard.calculate_metrics(df)
            
            with st.sidebar:
                st.subheader("Dataset Info")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Records", len(df))
                    st.metric("Quarters", df['report_period'].nunique())
                with col2:
                    st.metric("Features", len(df.columns))
                    st.metric("Distress", df['financial_distress'].sum())
                st.caption(f"Source: {data_choice}")
                st.caption(f"Period: {df['report_period'].min().strftime('%Y-%m')} to {df['report_period'].max().strftime('%Y-%m')}")
            
        except FileNotFoundError:
            st.error(f"File not found: {company_file}")
            st.info("Please ensure the data file exists in the correct location.")
            return
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return
    
    st.markdown(f"### Analyzing: **{selected_company_name}**")
    
    # PAGE CONTENT
    if page == "Overview":
        st.header("Executive Overview")
        
        latest = df.iloc[-1]
        previous = df.iloc[-2] if len(df) > 1 else latest
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Health Score", f"{latest['health_score']:.1f}", 
                     delta=f"{latest['health_score'] - previous['health_score']:.1f}")
        with col2:
            st.metric("Z-Score", f"{latest['z_score']:.2f}",
                     delta="Safe" if latest['z_score'] >= 3.0 else "Risk")
        with col3:
            st.metric("ROE", f"{latest['roe']:.1f}%",
                     delta=f"{latest['roe'] - previous['roe']:.1f}%")
        with col4:
            st.metric("Current Ratio", f"{latest['current_ratio']:.2f}",
                     delta=f"{latest['current_ratio'] - previous['current_ratio']:.2f}")
        
        st.divider()
        
        fig = go.Figure()
        
        metrics = ['roe', 'net_profit_margin', 'current_ratio', 'fcf_margin']
        colors_metrics = [dashboard.colors['primary'], dashboard.colors['success'], 
                         dashboard.colors['warning'], dashboard.colors['secondary']]
        
        for metric, color in zip(metrics, colors_metrics):
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df[metric],
                name=metric.replace('_', ' ').title(),
                mode='lines+markers',
                line=dict(color=color, width=2),
                marker=dict(size=6)
            ))
        
        fig.update_layout(
            title='Key Performance Indicators Trend',
            xaxis_title='Period',
            yaxis_title='Value',
            height=400,
            **dashboard.chart_template['layout']
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(dashboard.create_cash_flow_waterfall(df, company_code), use_container_width=True)
        
        with col2:
            risk_cols = ['liquidity_risk', 'leverage_risk', 'profitability_risk',
                        'cash_flow_risk', 'bankruptcy_risk']
            risk_values = [latest[col] * 100 for col in risk_cols]
            risk_labels = [col.replace('_risk', '').title() for col in risk_cols]
            
            fig = go.Figure(go.Bar(
                x=risk_labels,
                y=risk_values,
                marker_color=[dashboard.colors['danger'] if v > 0 else dashboard.colors['success'] for v in risk_values],
                text=[f"{v:.0f}%" for v in risk_values],
                textposition='outside'
            ))
            
            fig.update_layout(
                title='Current Risk Indicators',
                yaxis_title='Risk Level (%)',
                height=400,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['report_period'],
            y=df['health_score'],
            mode='lines+markers',
            name='Health Score',
            line=dict(color=dashboard.colors['primary'], width=3),
            fill='tozeroy',
            fillcolor=f'rgba(59, 130, 246, 0.1)'
        ))
        
        fig.update_layout(
            title='Financial Health Score Evolution',
            xaxis_title='Period',
            yaxis_title='Health Score',
            height=400,
            **dashboard.chart_template['layout']
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Financial Metrics":
        st.header("Financial Metrics Analysis")
        
        tab1, tab2, tab3, tab4 = st.tabs(["Profitability", "Liquidity", "Leverage", "Efficiency"])
        
        with tab1:
            st.subheader("Profitability Analysis")
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['roe'],
                name='ROE',
                mode='lines+markers',
                line=dict(color=dashboard.colors['primary'], width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['roa'],
                name='ROA',
                mode='lines+markers',
                line=dict(color=dashboard.colors['success'], width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['roic'],
                name='ROIC',
                mode='lines+markers',
                line=dict(color=dashboard.colors['warning'], width=2)
            ))
            
            fig.update_layout(
                title='Return Metrics Evolution',
                xaxis_title='Period',
                yaxis_title='Return (%)',
                height=500,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=df['report_period'],
                    y=df['gross_profit_margin'],
                    name='Gross Margin',
                    mode='lines',
                    line=dict(color=dashboard.colors['success'], width=2),
                    fill='tozeroy'
                ))
                
                fig.add_trace(go.Scatter(
                    x=df['report_period'],
                    y=df['operating_margin'],
                    name='Operating Margin',
                    mode='lines',
                    line=dict(color=dashboard.colors['primary'], width=2)
                ))
                
                fig.add_trace(go.Scatter(
                    x=df['report_period'],
                    y=df['net_profit_margin'],
                    name='Net Margin',
                    mode='lines',
                    line=dict(color=dashboard.colors['danger'], width=2)
                ))
                
                fig.update_layout(
                    title='Profit Margins Breakdown',
                    xaxis_title='Period',
                    yaxis_title='Margin (%)',
                    height=400,
                    **dashboard.chart_template['layout']
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.plotly_chart(dashboard.create_rolling_volatility(df, 'roe'), use_container_width=True)
        
        with tab2:
            st.subheader("Liquidity Analysis")
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['current_ratio'],
                name='Current Ratio',
                mode='lines+markers',
                line=dict(color=dashboard.colors['primary'], width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['quick_ratio'],
                name='Quick Ratio',
                mode='lines+markers',
                line=dict(color=dashboard.colors['success'], width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['cash_ratio'],
                name='Cash Ratio',
                mode='lines+markers',
                line=dict(color=dashboard.colors['warning'], width=2)
            ))
            
            fig.add_hline(y=1.5, line_dash="dash", line_color=dashboard.colors['danger'],
                         annotation_text="Minimum Threshold")
            
            fig.update_layout(
                title='Liquidity Ratios Trend',
                xaxis_title='Period',
                yaxis_title='Ratio',
                height=500,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=df['report_period'],
                y=df['working_capital'] / 1e9,
                name='Working Capital',
                marker_color=dashboard.colors['primary']
            ))
            
            fig.update_layout(
                title='Working Capital Evolution',
                xaxis_title='Period',
                yaxis_title='Working Capital ($B)',
                height=400,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("Leverage Analysis")
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['debt_to_equity'],
                name='Debt-to-Equity',
                mode='lines+markers',
                line=dict(color=dashboard.colors['danger'], width=2),
                fill='tozeroy',
                fillcolor=f'rgba(239, 68, 68, 0.1)'
            ))
            
            fig.add_hline(y=2.0, line_dash="dash", line_color=dashboard.colors['warning'],
                         annotation_text="Risk Threshold")
            
            fig.update_layout(
                title='Debt-to-Equity Ratio Evolution',
                xaxis_title='Period',
                yaxis_title='D/E Ratio',
                height=500,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=df['report_period'],
                    y=df['debt_to_assets'] * 100,
                    name='Debt-to-Assets',
                    mode='lines+markers',
                    line=dict(color=dashboard.colors['primary'], width=2)
                ))
                
                fig.update_layout(
                    title='Debt-to-Assets Ratio',
                    xaxis_title='Period',
                    yaxis_title='Ratio (%)',
                    height=400,
                    **dashboard.chart_template['layout']
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=df['report_period'],
                    y=df['interest_coverage'],
                    name='Interest Coverage',
                    mode='lines+markers',
                    line=dict(color=dashboard.colors['success'], width=2)
                ))
                
                fig.update_layout(
                    title='Interest Coverage Ratio',
                    xaxis_title='Period',
                    yaxis_title='Coverage Ratio',
                    height=400,
                    **dashboard.chart_template['layout']
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("Efficiency Metrics")
            
            st.plotly_chart(dashboard.create_correlation_network(df), use_container_width=True)
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df['report_period'],
                y=df['asset_turnover'],
                name='Asset Turnover',
                mode='lines+markers',
                line=dict(color=dashboard.colors['primary'], width=2)
            ))
            
            fig.update_layout(
                title='Asset Turnover Efficiency',
                xaxis_title='Period',
                yaxis_title='Turnover Ratio',
                height=400,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Risk Analysis":
        st.header("Risk Assessment")
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['report_period'],
            y=df['z_score'],
            mode='lines+markers',
            name='Z-Score',
            line=dict(color=dashboard.colors['primary'], width=3),
            marker=dict(size=8)
        ))
        
        fig.add_hrect(y0=0, y1=1.8, fillcolor=dashboard.colors['danger'], opacity=0.1,
                     annotation_text="Distress Zone", annotation_position="top left")
        fig.add_hrect(y0=1.8, y1=2.99, fillcolor=dashboard.colors['warning'], opacity=0.1,
                     annotation_text="Gray Zone", annotation_position="top left")
        fig.add_hrect(y0=3.0, y1=10, fillcolor=dashboard.colors['success'], opacity=0.1,
                     annotation_text="Safe Zone", annotation_position="top left")
        
        fig.update_layout(
            title='Altman Z-Score Evolution',
            xaxis_title='Period',
            yaxis_title='Z-Score',
            height=500,
            **dashboard.chart_template['layout']
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=df['report_period'],
                y=df['risk_score'],
                marker_color=[dashboard.colors['danger'] if score >= 3 else 
                             dashboard.colors['warning'] if score >= 2 else 
                             dashboard.colors['success'] for score in df['risk_score']]
            ))
            
            fig.update_layout(
                title='Risk Score Timeline',
                xaxis_title='Period',
                yaxis_title='Risk Score',
                height=400,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = go.Figure()
            
            fig.add_trace(go.Violin(
                y=df['risk_score'],
                box_visible=True,
                meanline_visible=True,
                fillcolor=dashboard.colors['primary'],
                opacity=0.6,
                line_color=dashboard.colors['primary']
            ))
            
            fig.update_layout(
                title='Risk Score Distribution',
                yaxis_title='Risk Score',
                height=400,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Risk Breakdown")
        
        risk_cols = ['liquidity_risk', 'leverage_risk', 'profitability_risk',
                    'cash_flow_risk', 'bankruptcy_risk']
        
        risk_summary = pd.DataFrame({
            'Risk Type': [col.replace('_', ' ').title().replace(' Risk', '') for col in risk_cols],
            'Frequency (%)': [df[col].mean() * 100 for col in risk_cols],
            'Current Status': ['At Risk' if df[col].iloc[-1] == 1 else 'Clear' for col in risk_cols]
        })
        
        st.dataframe(risk_summary, use_container_width=True, hide_index=True)
    
    elif page == "ML Models":
        st.header("Machine Learning Models")
        
        with st.spinner('Training predictive models...'):
            results, feature_cols = dashboard.build_ml_models(df)
        
        if results is None:
            # message already shown inside build_ml_models
            return
        
        col1, col2, col3 = st.columns(3)
        
        models_list = list(results.keys())
        
        for col, model_name in zip([col1, col2, col3], models_list):
            with col:
                st.metric(model_name, f"{results[model_name]['accuracy']*100:.1f}%", 
                         delta=f"AUC: {results[model_name]['auc']:.3f}")
        
        st.divider()
        
        st.plotly_chart(dashboard.create_roc_comparison(results), use_container_width=True)
        
        st.subheader("Confusion Matrices")
        
        col1, col2, col3 = st.columns(3)
        
        for col, (name, result) in zip([col1, col2, col3], results.items()):
            with col:
                cm = confusion_matrix(result['y_test'], result['predictions'])
                
                fig = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=['No Distress', 'Distress'],
                    y=['No Distress', 'Distress'],
                    colorscale='Blues',
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 14}
                ))
                
                fig.update_layout(
                    title=name,
                    height=300,
                    paper_bgcolor='white',
                    xaxis=dict(title='Predicted'),
                    yaxis=dict(title='Actual')
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Feature Importance Analysis")
        
        rf_importance = results['Random Forest']['feature_importance']
        if rf_importance is not None:
            importance_df = pd.DataFrame({
                'Feature': [f.replace('_', ' ').title() for f in feature_cols],
                'Importance': rf_importance
            }).sort_values('Importance', ascending=True)
            
            fig = go.Figure(go.Bar(
                y=importance_df['Feature'],
                x=importance_df['Importance'],
                orientation='h',
                marker_color=dashboard.colors['primary'],
                text=importance_df['Importance'].round(3),
                textposition='outside'
            ))
            
            fig.update_layout(
                title='Feature Importance (Random Forest)',
                xaxis_title='Importance Score',
                height=600,
                **dashboard.chart_template['layout']
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Forecasting":
        st.header("Time Series Forecasting")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            candidates = [
                'revenues', 'net_income', 'operating_income', 'gross_profit',
                'free_cash_flow', 'total_assets', 'total_equity',
                'debt_to_equity', 'current_ratio', 'net_profit_margin',
                'roe', 'z_score', 'health_score'
            ]
            available_metrics = [m for m in candidates if m in df.columns]
            default_index = 0
            if 'revenues' in available_metrics:
                default_index = available_metrics.index('revenues')
            selected_metric = st.selectbox(
                "Select Metric",
                available_metrics if available_metrics else ['revenues'],
                index=default_index if available_metrics else 0
            )
        
        with col2:
            forecast_periods = st.slider("Forecast Periods (Quarters)", 2, 8, 4)
        
        with col3:
            forecast_model = st.selectbox(
                "Select Model",
                ['ARIMA', 'SARIMA', 'Prophet', 'Compare All']
            )
        
        st.divider()
        
        if st.button("Generate Forecast", type="primary"):
            if forecast_model == 'ARIMA':
                with st.spinner('Running ARIMA forecast...'):
                    fig, forecast, dates, diagnostics = dashboard.forecast_arima(
                        df, company_code, selected_metric, forecast_periods
                    )
                    
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                        col1, col2 = st.columns(2)

                        with col1:
                            st.subheader("Forecast Results")
                            _quarters = pd.Series(pd.to_datetime(dates))
                            _quarter_labels = _quarters.dt.year.astype(str) + '-Q' + _quarters.dt.quarter.astype(str)
                            forecast_df = pd.DataFrame({
                                'Quarter': _quarter_labels.values,
                                'Forecasted Value': forecast.round(3)
                            })
                            st.dataframe(forecast_df, use_container_width=True, hide_index=True)
                        
                        with col2:
                            st.subheader("Model Diagnostics")
                            if 'AIC' in diagnostics:
                                st.metric("AIC", f"{diagnostics['AIC']:.2f}")
                                st.metric("BIC", f"{diagnostics['BIC']:.2f}")
                                st.caption("Lower values indicate better model fit")
                    else:
                        st.error(f"Unable to generate ARIMA forecast: {diagnostics.get('error', 'Unknown error')}")
            
            elif forecast_model == 'SARIMA':
                with st.spinner('Running SARIMA forecast...'):
                    fig, forecast, dates, diagnostics = dashboard.forecast_sarima(
                        df, company_code, selected_metric, forecast_periods
                    )
                    
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                        col1, col2 = st.columns(2)

                        with col1:
                            st.subheader("Forecast Results")
                            _quarters = pd.Series(pd.to_datetime(dates))
                            _quarter_labels = _quarters.dt.year.astype(str) + '-Q' + _quarters.dt.quarter.astype(str)
                            forecast_df = pd.DataFrame({
                                'Quarter': _quarter_labels.values,
                                'Forecasted Value': forecast.round(3)
                            })
                            st.dataframe(forecast_df, use_container_width=True, hide_index=True)
                        
                        with col2:
                            st.subheader("Model Diagnostics")
                            if 'AIC' in diagnostics:
                                st.metric("AIC", f"{diagnostics['AIC']:.2f}")
                                st.metric("BIC", f"{diagnostics['BIC']:.2f}")
                                st.caption("SARIMA captures seasonal patterns")
                    else:
                        st.error(f"Unable to generate SARIMA forecast: {diagnostics.get('error', 'Unknown error')}")
            
            elif forecast_model == 'Prophet':
                with st.spinner('Running Prophet forecast...'):
                    fig, forecast, dates, diagnostics = dashboard.forecast_prophet(
                        df, company_code, selected_metric, forecast_periods
                    )
                    
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.subheader("Forecast Results")
                        _quarters = pd.Series(pd.to_datetime(dates))
                        _quarter_labels = _quarters.dt.year.astype(str) + '-Q' + _quarters.dt.quarter.astype(str)
                        forecast_df = pd.DataFrame({
                            'Quarter': _quarter_labels.values,
                            'Forecasted Value': forecast.round(3)
                        })
                        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
                        
                        st.info("Prophet model incorporates trend changes and seasonality automatically")
                    else:
                        st.error(f"Unable to generate Prophet forecast: {diagnostics.get('error', 'Install Prophet: pip install prophet')}")
            
            else:  # Compare All
                st.subheader("Model Comparison")
                
                results = {}
                
                with st.spinner('Running all models...'):
                    fig1, f1, d1, diag1 = dashboard.forecast_arima(df, company_code, selected_metric, forecast_periods)
                    if fig1:
                        results['ARIMA'] = {'forecast': f1, 'dates': d1, 'diagnostics': diag1}
                    
                    fig2, f2, d2, diag2 = dashboard.forecast_sarima(df, company_code, selected_metric, forecast_periods)
                    if fig2:
                        results['SARIMA'] = {'forecast': f2, 'dates': d2, 'diagnostics': diag2}
                    
                    fig3, f3, d3, diag3 = dashboard.forecast_prophet(df, company_code, selected_metric, forecast_periods)
                    if fig3:
                        results['Prophet'] = {'forecast': f3, 'dates': d3, 'diagnostics': diag3}
                
                if results:
                    fig = go.Figure()
                    
                    ts_data = df.set_index('report_period')[selected_metric].dropna()
                    fig.add_trace(go.Scatter(
                        x=ts_data.index,
                        y=ts_data.values,
                        mode='lines+markers',
                        name='Historical',
                        line=dict(color='#1F2937', width=3),
                        marker=dict(size=8)
                    ))
                    
                    colors = {'ARIMA': dashboard.colors['danger'], 
                             'SARIMA': dashboard.colors['success'], 
                             'Prophet': dashboard.colors['warning']}
                    markers = {'ARIMA': 'square', 'SARIMA': 'diamond', 'Prophet': 'star'}
                    
                    for model_name, data in results.items():
                        fig.add_trace(go.Scatter(
                            x=pd.to_datetime(data['dates']),
                            y=data['forecast'],
                            mode='lines+markers',
                            name=model_name,
                            line=dict(color=colors[model_name], width=2, dash='dash'),
                            marker=dict(size=8, symbol=markers[model_name])
                        ))
                    
                    if selected_metric == 'z_score':
                        fig.add_hline(y=2.6, line_dash="dot", line_color=dashboard.colors['danger'],
                                     annotation_text="Risk Threshold", line_width=2)
                    
                    fig.update_layout(
                        title=f'{company_code} {selected_metric.upper()} - Model Comparison',
                        xaxis_title='Period',
                        yaxis_title=selected_metric.replace('_', ' ').title(),
                        height=600,
                        **dashboard.chart_template['layout']
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.subheader("Forecast Comparison Table")
                    
                    _cmp_quarters = pd.Series(pd.to_datetime(results[list(results.keys())[0]]['dates']))
                    _cmp_labels = _cmp_quarters.dt.year.astype(str) + '-Q' + _cmp_quarters.dt.quarter.astype(str)
                    comparison_data = {'Quarter': _cmp_labels.values}
                    
                    for model_name, data in results.items():
                        comparison_data[model_name] = data['forecast'].round(3)
                    
                    comparison_df = pd.DataFrame(comparison_data)
                    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
                    
                    if len(results) >= 2:
                        st.subheader("Model Diagnostics")
                        diag_data = []
                        for model_name, data in results.items():
                            if 'AIC' in data['diagnostics']:
                                diag_data.append({
                                    'Model': model_name,
                                    'AIC': f"{data['diagnostics']['AIC']:.2f}",
                                    'BIC': f"{data['diagnostics']['BIC']:.2f}"
                                })
                        
                        if diag_data:
                            st.dataframe(pd.DataFrame(diag_data), use_container_width=True, hide_index=True)
                else:
                    st.error("Unable to generate forecasts from any model")
    
    elif page == "Export":
        st.header("Data Export")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Features", len(df.columns))
        with col2:
            st.metric("Total Records", len(df))
        with col3:
            st.metric("Distress Cases", df['financial_distress'].sum())
        with col4:
            st.metric("Distress Rate", f"{df['financial_distress'].mean()*100:.1f}%")
        
        st.divider()
        
        st.subheader("Data Preview")
        
        preview_cols = ['company', 'report_period', 'revenues', 'net_income', 
                       'current_ratio', 'debt_to_equity', 'roe', 'z_score', 
                       'health_score', 'financial_distress']
        
        st.dataframe(df[preview_cols].tail(20), use_container_width=True, hide_index=True)
        
        st.divider()
        
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Complete Dataset (CSV)",
            data=csv,
            file_name=f"{company_code}_financial_risk_dataset.csv",
            mime="text/csv"
        )
        
        st.subheader("Summary Statistics")
        
        numeric_cols = ['current_ratio', 'debt_to_equity', 'roe', 'net_profit_margin',
                       'z_score', 'health_score', 'fcf_margin', 'revenue_growth']
        
        summary = df[numeric_cols].describe().T.round(2)
        st.dataframe(summary, use_container_width=True)
    
    st.divider()
    st.caption("Financial Intelligence Platform | Built with Streamlit & Plotly")


if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# For ML models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score

# For time series
from statsmodels.tsa.arima.model import ARIMA
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Financial Risk Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: #f8f9fa;
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    .big-font {
        font-size: 24px !important;
        font-weight: bold;
    }
    .highlight-green {
        color: #06A77D;
        font-weight: bold;
    }
    .highlight-red {
        color: #C73E1D;
        font-weight: bold;
    }
    .highlight-orange {
        color: #F18F01;
        font-weight: bold;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: white;
        border-radius: 4px;
        padding: 10px 20px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class FinancialRiskDashboard:
    """
    Streamlit-Based Financial Risk Analysis Dashboard
    """
    
    def __init__(self):
        """Initialize dashboard"""
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'success': '#06A77D',
            'warning': '#F18F01',
            'danger': '#C73E1D',
            'apple': '#007AFF',
            'google': '#4285F4',
        }
        
    @st.cache_data
    def load_data(_self, apple_file='appl_combined_df.csv', google_file='googl_combined_df.csv'):
        """Load and combine data
        Resolves file paths robustly and supports multiple naming conventions.
        """
        from pathlib import Path

        base_dir = Path(__file__).resolve().parent
        repo_root = base_dir.parents[2] if len(base_dir.parents) >= 2 else base_dir

        def resolve_candidates(name):
            # Accept ticker and company variants
            names = [name, name.replace('appl', 'aapl'), name.replace('googl', 'google').replace('goog', 'google')]
            candidates = []
            for n in set(names):
                # Ensure suffix
                fname = n if n.endswith('_combined_df.csv') else f"{n}_combined_df.csv"
                candidates += [
                    base_dir / fname,
                    repo_root / 'Data Files' / 'Processed Data' / fname,
                    Path('Data Files/Processed Data') / fname,
                ]
            return [str(p) for p in candidates]

        def read_first_existing(paths, label):
            import os
            for p in paths:
                if os.path.exists(p):
                    return pd.read_csv(p)
            st.error(f"Missing required file for {label}. Tried: {paths}")
            return pd.DataFrame()

        apple_df = read_first_existing(resolve_candidates(apple_file), 'Apple')
        google_df = read_first_existing(resolve_candidates(google_file), 'Google')
        
        apple_df['company'] = 'AAPL'
        google_df['company'] = 'GOOGL'
        
        combined_df = pd.concat([apple_df, google_df], ignore_index=True)
        combined_df['filing_date'] = pd.to_datetime(combined_df['filing_date'])
        combined_df['report_period'] = pd.to_datetime(combined_df['report_period'])
        
        return combined_df
    
    def calculate_metrics(self, df):
        """Calculate all financial ratios"""
        # Liquidity Ratios
        df['current_ratio'] = df['current_assets'] / df['current_liabilities']
        df['quick_ratio'] = df['quick_assets'] / df['current_liabilities']
        df['cash_ratio'] = df['cash_and_cash_equivalents'] / df['current_liabilities']
        df['working_capital'] = df['current_assets'] - df['current_liabilities']
        
        # Leverage Ratios
        df['debt_to_equity'] = df['total_debt'] / df['total_equity']
        df['debt_to_assets'] = df['total_debt'] / df['total_assets']
        df['equity_ratio'] = df['total_equity'] / df['total_assets']
        df['debt_ratio'] = df['total_liabilities'] / df['total_assets']
        
        # Profitability Ratios
        df['gross_profit_margin'] = (df['gross_profit'] / df['revenues']) * 100
        df['operating_margin'] = (df['operating_income'] / df['revenues']) * 100
        df['net_profit_margin'] = (df['net_income'] / df['revenues']) * 100
        df['roa'] = (df['net_income'] / df['total_assets']) * 100
        df['roe'] = (df['net_income'] / df['total_equity']) * 100
        df['roic'] = (df['operating_income'] / (df['total_equity'] + df['total_debt'])) * 100
        
        # Cash Flow Ratios
        df['operating_cash_flow_ratio'] = df['cash_from_operations'] / df['current_liabilities']
        df['cash_flow_margin'] = (df['cash_from_operations'] / df['revenues']) * 100
        df['free_cash_flow'] = df['cash_from_operations'] - df['capital_expenditures']
        df['fcf_margin'] = (df['free_cash_flow'] / df['revenues']) * 100
        df['capex_intensity'] = (df['capital_expenditures'] / df['revenues']) * 100
        
        # Efficiency Ratios
        df['asset_turnover'] = df['revenues'] / df['total_assets']
        df['receivables_turnover'] = df['revenues'] / df['accounts_receivable_net']
        
        # Growth Metrics
        for company in df['company'].unique():
            mask = df['company'] == company
            df.loc[mask, 'revenue_growth'] = df.loc[mask, 'revenues'].pct_change() * 100
            df.loc[mask, 'net_income_growth'] = df.loc[mask, 'net_income'].pct_change() * 100
            df.loc[mask, 'assets_growth'] = df.loc[mask, 'total_assets'].pct_change() * 100
        
        # Risk Scores
        df['retained_earnings'] = df['total_equity'] - df['total_debt']
        df['z_score'] = (
            6.56 * (df['working_capital'] / df['total_assets']) +
            3.26 * (df['retained_earnings'] / df['total_assets']) +
            6.72 * (df['operating_income'] / df['total_assets']) +
            1.05 * (df['total_equity'] / df['total_liabilities'])
        )
        
        # Piotroski F-Score
        df['f_score'] = 0
        df['f_score'] += (df['roa'] > 0).astype(int)
        df['f_score'] += (df['operating_cash_flow_ratio'] > 0).astype(int)
        df['f_score'] += (df['roa'] > df.groupby('company')['roa'].shift(1)).astype(int)
        df['f_score'] += (df['debt_to_assets'] < df.groupby('company')['debt_to_assets'].shift(1)).astype(int)
        df['f_score'] += (df['current_ratio'] > df.groupby('company')['current_ratio'].shift(1)).astype(int)
        df['f_score'] += (df['gross_profit_margin'] > df.groupby('company')['gross_profit_margin'].shift(1)).astype(int)
        
        # Health Score
        df['health_score'] = (
            (df['z_score'].clip(0, 10) / 10 * 30) +
            (df['f_score'] / 6 * 20) +
            (df['current_ratio'].clip(0, 3) / 3 * 15) +
            ((5 - df['debt_to_equity'].clip(0, 5)) / 5 * 15) +
            (df['roe'].clip(0, 50) / 50 * 20)
        )
        
        # Risk Indicators
        df['liquidity_risk'] = ((df['current_ratio'] < 1.5) | (df['quick_ratio'] < 1.0)).astype(int)
        df['leverage_risk'] = ((df['debt_to_equity'] > 2.0) | (df['debt_to_assets'] > 0.6)).astype(int)
        df['profitability_risk'] = ((df['net_profit_margin'] < 5) | (df['roe'] < 10)).astype(int)
        df['cash_flow_risk'] = ((df['operating_cash_flow_ratio'] < 0.5) | (df['fcf_margin'] < 5)).astype(int)
        df['bankruptcy_risk'] = (df['z_score'] < 2.6).astype(int)
        
        df['risk_score'] = (
            df['liquidity_risk'] + df['leverage_risk'] + df['profitability_risk'] + 
            df['cash_flow_risk'] + df['bankruptcy_risk']
        )
        
        df['financial_distress'] = (df['risk_score'] >= 2).astype(int)
        
        df['risk_level'] = pd.cut(df['risk_score'], 
                                  bins=[-1, 1, 2, 3, 10],
                                  labels=['LOW', 'MODERATE', 'HIGH', 'CRITICAL'])
        
        df['investment_rating'] = pd.cut(df['health_score'],
                                        bins=[0, 40, 60, 75, 100],
                                        labels=['SELL', 'HOLD', 'BUY', 'STRONG BUY'])
        
        return df
    
    def create_gauge_chart(self, value, title, min_val=0, max_val=100):
        """Create gauge chart"""
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = value,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': title, 'font': {'size': 20, 'color': 'white'}},
            delta = {'reference': 70},
            gauge = {
                'axis': {'range': [min_val, max_val], 'tickwidth': 1, 'tickcolor': "white"},
                'bar': {'color': "darkblue"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 40], 'color': '#C73E1D'},
                    {'range': [40, 60], 'color': '#F18F01'},
                    {'range': [60, 75], 'color': '#FFD93D'},
                    {'range': [75, 100], 'color': '#06A77D'}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90}}))
        
        fig.update_layout(
            paper_bgcolor = "rgba(0,0,0,0)",
            plot_bgcolor = "rgba(0,0,0,0)",
            font = {'color': "white", 'family': "Arial"},
            height=300
        )
        return fig
    
    def create_risk_radar(self, df):
        """Create risk radar chart"""
        risk_cols = ['liquidity_risk', 'leverage_risk', 'profitability_risk',
                    'cash_flow_risk', 'bankruptcy_risk']
        categories = ['Liquidity', 'Leverage', 'Profitability', 'Cash Flow', 'Bankruptcy']
        
        fig = go.Figure()
        
        for company, color in [('AAPL', self.colors['apple']), ('GOOGL', self.colors['google'])]:
            values = df[df['company']==company][risk_cols].mean() * 100
            values_list = values.tolist()
            values_list.append(values_list[0])  # Close the radar
            
            fig.add_trace(go.Scatterpolar(
                r=values_list,
                theta=categories + [categories[0]],
                fill='toself',
                name=company,
                line=dict(color=color, width=3),
                marker=dict(size=8)
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100]),
                bgcolor="rgba(255,255,255,0.9)"
            ),
            showlegend=True,
            title="Risk Exposure Profile (%)",
            height=400,
            paper_bgcolor="rgba(0,0,0,0)"
        )
        return fig
    
    def create_trend_chart(self, df, metrics, title):
        """Create multi-metric trend chart"""
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        for company, color in [('AAPL', self.colors['apple']), ('GOOGL', self.colors['google'])]:
            company_data = df[df['company']==company].sort_values('report_period')
            
            for i, metric in enumerate(metrics):
                fig.add_trace(
                    go.Scatter(
                        x=company_data['report_period'],
                        y=company_data[metric],
                        name=f"{company} {metric}",
                        line=dict(color=color, width=3, dash='solid' if i==0 else 'dash'),
                        mode='lines+markers'
                    ),
                    secondary_y=(i==1)
                )
        
        fig.update_layout(
            title=title,
            hovermode='x unified',
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.9)"
        )
        return fig
    
    def create_comparison_bars(self, df, metric, title):
        """Create comparison bar chart"""
        latest = df.groupby('company').tail(1)
        
        fig = go.Figure(data=[
            go.Bar(
                x=latest['company'],
                y=latest[metric],
                text=latest[metric].round(2),
                textposition='auto',
                marker=dict(
                    color=[self.colors['apple'], self.colors['google']],
                    line=dict(color='white', width=2)
                )
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="Company",
            yaxis_title=metric.replace('_', ' ').title(),
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.9)"
        )
        return fig
    
    def create_scatter_plot(self, df, x_metric, y_metric, size_metric, title):
        """Create scatter plot"""
        fig = px.scatter(
            df, x=x_metric, y=y_metric, 
            color='company', size=size_metric,
            hover_data=['report_period', 'health_score'],
            color_discrete_map={'AAPL': self.colors['apple'], 'GOOGL': self.colors['google']},
            title=title
        )
        
        fig.update_layout(
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.9)"
        )
        return fig
    
    def export_dataset(self, df):
        """Export dataset to CSV"""
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="financial_risk_dataset.csv">📥 Download Complete Dataset (CSV)</a>'
        return href
    
    def build_ml_models(self, df):
        """Build ML models"""
        # Ensure numeric, finite inputs and sufficient data
        feature_cols = [
            'current_ratio', 'quick_ratio', 'debt_to_equity', 'debt_to_assets',
            'gross_profit_margin', 'operating_margin', 'net_profit_margin',
            'roa', 'roe', 'operating_cash_flow_ratio', 'fcf_margin',
            'asset_turnover', 'revenue_growth', 'z_score', 'f_score'
        ]

        required_cols = feature_cols + ['financial_distress']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"Missing required columns for ML: {missing}")
            return {}, feature_cols

        df_clean = df.copy()
        for c in feature_cols:
            df_clean[c] = pd.to_numeric(df_clean[c], errors='coerce')
        # Replace infinities from divide-by-zero and drop rows with NaNs in features/target
        df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_clean = df_clean.dropna(subset=required_cols)
        # Guard against extreme magnitudes that may break scaling
        # Clip each feature to the 1st–99th percentile (robust against outliers)
        for c in feature_cols:
            if df_clean[c].notna().any():
                q1 = df_clean[c].quantile(0.01)
                q99 = df_clean[c].quantile(0.99)
                if pd.notna(q1) and pd.notna(q99) and q1 < q99:
                    df_clean[c] = df_clean[c].clip(q1, q99)

        if len(df_clean) < 10 or df_clean['financial_distress'].nunique() < 2:
            st.warning("Insufficient clean data or target class variety for modeling. Skipping ML.")
            return {}, feature_cols

        X = df_clean[feature_cols]
        y = df_clean['financial_distress']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=2000),
            'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
            'XGBoost': XGBClassifier(n_estimators=200, random_state=42, eval_metric='logloss')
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
    
    def create_roc_curves(self, results):
        """Create ROC curves for all models"""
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
            line=dict(color='gray', width=2, dash='dash'),
            mode='lines'
        ))
        
        fig.update_layout(
            title="ROC Curves - Model Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=500,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.9)"
        )
        return fig
    
    def time_series_forecast(self, df, company, metric, periods=4):
        """Perform ARIMA forecasting"""
        company_data = df[df['company']==company].sort_values('report_period')
        ts_data = company_data.set_index('report_period')[metric].dropna()
        
        try:
            model = ARIMA(ts_data, order=(1, 1, 1))
            fitted = model.fit()
            forecast = fitted.forecast(steps=periods)
            
            # Create figure
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data.values,
                mode='lines+markers',
                name='Historical',
                line=dict(color=self.colors['primary'], width=3),
                marker=dict(size=8)
            ))
            
            # Forecast
            forecast_dates = pd.date_range(start=ts_data.index[-1], periods=periods+1, freq='Q')[1:]
            fig.add_trace(go.Scatter(
                x=forecast_dates,
                y=forecast,
                mode='lines+markers',
                name='Forecast',
                line=dict(color=self.colors['danger'], width=3, dash='dash'),
                marker=dict(size=10, symbol='square')
            ))
            
            if metric == 'z_score':
                fig.add_hline(y=2.6, line_dash="dot", line_color="orange", 
                             annotation_text="Risk Threshold")
            
            fig.update_layout(
                title=f"{company} - {metric.upper()} Forecast",
                xaxis_title="Date",
                yaxis_title=metric.replace('_', ' ').title(),
                height=400,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.9)"
            )
            
            return fig, forecast, forecast_dates
        except:
            return None, None, None


def main():
    """Main Streamlit App"""
    
    # Header
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 30px;'>
        <h1 style='color: white; margin: 0;'>📊 Financial Risk Intelligence Platform</h1>
        <p style='color: white; font-size: 18px; margin: 10px 0 0 0;'>Advanced ML • Predictive Analytics • Risk Assessment</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize dashboard
    dashboard = FinancialRiskDashboard()
    
    # Load data
    with st.spinner('🔄 Loading financial data...'):
        df = dashboard.load_data()
        df = dashboard.calculate_metrics(df)
    
    # Sidebar
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.radio(
        "Select Page:",
        ["🏠 Executive Summary", "📈 Financial Metrics", "⚠️ Risk Analysis", 
         "🤖 ML Models", "🔮 Forecasting", "📥 Export Data"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Dataset Info")
    st.sidebar.metric("Total Records", len(df))
    st.sidebar.metric("Companies", df['company'].nunique())
    st.sidebar.metric("Date Range", f"{df['report_period'].min().strftime('%Y-%m')} to {df['report_period'].max().strftime('%Y-%m')}")
    
    # Pages
    if page == "🏠 Executive Summary":
        st.header("🏠 Executive Dashboard")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        latest_aapl = df[df['company']=='AAPL'].iloc[-1]
        latest_googl = df[df['company']=='GOOGL'].iloc[-1]
        
        with col1:
            st.metric("AAPL Health Score", f"{latest_aapl['health_score']:.1f}/100",
                     delta=f"{latest_aapl['health_score'] - df[df['company']=='AAPL'].iloc[-2]['health_score']:.1f}")
        with col2:
            st.metric("GOOGL Health Score", f"{latest_googl['health_score']:.1f}/100",
                     delta=f"{latest_googl['health_score'] - df[df['company']=='GOOGL'].iloc[-2]['health_score']:.1f}")
        with col3:
            st.metric("AAPL Z-Score", f"{latest_aapl['z_score']:.2f}",
                     delta="Safe" if latest_aapl['z_score'] >= 3.0 else "Risk")
        with col4:
            st.metric("GOOGL Z-Score", f"{latest_googl['z_score']:.2f}",
                     delta="Safe" if latest_googl['z_score'] >= 3.0 else "Risk")
        
        st.markdown("---")
        
        # Gauges
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(
                dashboard.create_gauge_chart(latest_aapl['health_score'], "AAPL Health Score"),
                use_container_width=True
            )
        
        with col2:
            st.plotly_chart(
                dashboard.create_gauge_chart(latest_googl['health_score'], "GOOGL Health Score"),
                use_container_width=True
            )
        
        # Risk Radar
        st.plotly_chart(dashboard.create_risk_radar(df), use_container_width=True)
        
        # Company Comparison Table
        st.subheader("📊 Latest Quarter Comparison")
        comparison_df = df.groupby('company').tail(1)[[
            'company', 'report_period', 'revenues', 'net_income', 'health_score',
            'z_score', 'roe', 'current_ratio', 'debt_to_equity', 'risk_level'
        ]].copy()
        comparison_df['revenues'] = comparison_df['revenues'] / 1e9
        comparison_df['net_income'] = comparison_df['net_income'] / 1e9
        comparison_df.columns = ['Company', 'Period', 'Revenue ($B)', 'Net Income ($B)', 
                                'Health Score', 'Z-Score', 'ROE (%)', 'Current Ratio', 
                                'D/E Ratio', 'Risk Level']
        st.dataframe(comparison_df.style.format({
            'Revenue ($B)': '{:.2f}',
            'Net Income ($B)': '{:.2f}',
            'Health Score': '{:.1f}',
            'Z-Score': '{:.2f}',
            'ROE (%)': '{:.2f}',
            'Current Ratio': '{:.2f}',
            'D/E Ratio': '{:.2f}'
        }), use_container_width=True)
    
    elif page == "📈 Financial Metrics":
        st.header("📈 Financial Performance Metrics")
        
        tab1, tab2, tab3, tab4 = st.tabs(["💰 Profitability", "💧 Liquidity", "⚖️ Leverage", "📊 Efficiency"])
        
        with tab1:
            st.plotly_chart(
                dashboard.create_trend_chart(df, ['roe', 'net_profit_margin'], 
                                           "Return on Equity & Net Profit Margin Trends"),
                use_container_width=True
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(
                    dashboard.create_comparison_bars(df, 'roe', "Latest ROE Comparison"),
                    use_container_width=True
                )
            with col2:
                st.plotly_chart(
                    dashboard.create_comparison_bars(df, 'net_profit_margin', "Latest Net Margin Comparison"),
                    use_container_width=True
                )
        
        with tab2:
            st.plotly_chart(
                dashboard.create_trend_chart(df, ['current_ratio', 'quick_ratio'], 
                                           "Liquidity Ratios Trends"),
                use_container_width=True
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(
                    dashboard.create_comparison_bars(df, 'current_ratio', "Latest Current Ratio"),
                    use_container_width=True
                )
            with col2:
                st.plotly_chart(
                    dashboard.create_comparison_bars(df, 'cash_ratio', "Latest Cash Ratio"),
                    use_container_width=True
                )
        
        with tab3:
            st.plotly_chart(
                dashboard.create_trend_chart(df, ['debt_to_equity', 'debt_to_assets'], 
                                           "Leverage Ratios Trends"),
                use_container_width=True
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(
                    dashboard.create_comparison_bars(df, 'debt_to_equity', "Latest D/E Ratio"),
                    use_container_width=True
                )
            with col2:
                st.plotly_chart(
                    dashboard.create_comparison_bars(df, 'equity_ratio', "Latest Equity Ratio"),
                    use_container_width=True
                )
        
        with tab4:
            st.plotly_chart(
                dashboard.create_scatter_plot(
                    df, 'roe', 'net_profit_margin', 'revenues',
                    "Profitability Matrix (Bubble = Revenue)"
                ),
                use_container_width=True
            )
    
    elif page == "⚠️ Risk Analysis":
        st.header("⚠️ Comprehensive Risk Analysis")
        
        # Z-Score Evolution
        st.subheader("Altman Z-Score Trajectory")
        fig = go.Figure()
        
        for company, color in [('AAPL', dashboard.colors['apple']), ('GOOGL', dashboard.colors['google'])]:
            company_data = df[df['company']==company].sort_values('report_period')
            fig.add_trace(go.Scatter(
                x=company_data['report_period'],
                y=company_data['z_score'],
                name=company,
                line=dict(color=color, width=3),
                mode='lines+markers'
            ))
        
        fig.add_hrect(y0=0, y1=1.8, fillcolor="red", opacity=0.2, line_width=0, annotation_text="Distress")
        fig.add_hrect(y0=1.8, y1=3.0, fillcolor="orange", opacity=0.2, line_width=0, annotation_text="Gray Zone")
        fig.add_hrect(y0=3.0, y1=10, fillcolor="green", opacity=0.2, line_width=0, annotation_text="Safe")
        
        fig.update_layout(
            title="Altman Z-Score Evolution (Bankruptcy Risk Indicator)",
            xaxis_title="Report Period",
            yaxis_title="Z-Score",
            height=500,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.9)"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk Heatmap
        st.subheader("Risk Exposure Heatmap")
        risk_cols = ['liquidity_risk', 'leverage_risk', 'profitability_risk',
                    'cash_flow_risk', 'bankruptcy_risk']
        risk_summary = df.groupby('company')[risk_cols].mean() * 100
        risk_summary.columns = ['Liquidity', 'Leverage', 'Profitability', 'Cash Flow', 'Bankruptcy']
        
        fig = go.Figure(data=go.Heatmap(
            z=risk_summary.values,
            x=risk_summary.columns,
            y=risk_summary.index,
            colorscale='RdYlGn_r',
            text=risk_summary.values.round(1),
            texttemplate='%{text}%',
            textfont={"size": 14},
            colorbar=dict(title="% at Risk")
        ))
        
        fig.update_layout(
            title="Average Risk Exposure by Category (%)",
            height=400,
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            risk_dist = df.groupby('company')['risk_level'].value_counts(normalize=True).unstack() * 100
            fig = go.Figure()
            for level in ['LOW', 'MODERATE', 'HIGH', 'CRITICAL']:
                if level in risk_dist.columns:
                    fig.add_trace(go.Bar(
                        name=level,
                        x=risk_dist.index,
                        y=risk_dist[level],
                        text=risk_dist[level].round(1),
                        textposition='auto'
                    ))
            
            fig.update_layout(
                title="Risk Level Distribution (%)",
                barmode='stack',
                height=400,
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            distress_rate = df.groupby('company')['financial_distress'].mean() * 100
            fig = go.Figure(data=[
                go.Bar(
                    x=distress_rate.index,
                    y=distress_rate.values,
                    text=distress_rate.values.round(1),
                    textposition='auto',
                    marker=dict(color=['#007AFF', '#4285F4'])
                )
            ])
            
            fig.update_layout(
                title="Financial Distress Rate (%)",
                yaxis_title="% of Periods",
                height=400,
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "🤖 ML Models":
        st.header("🤖 Machine Learning Model Performance")
        
        with st.spinner('🔄 Training models...'):
            results, feature_cols = dashboard.build_ml_models(df)
        
        # Model Comparison
        st.subheader("Model Performance Comparison")
        
        col1, col2, col3 = st.columns(3)
        
        models_list = list(results.keys())
        with col1:
            st.metric("Logistic Regression Accuracy", 
                     f"{results[models_list[0]]['accuracy']*100:.2f}%")
            st.metric("AUC-ROC", f"{results[models_list[0]]['auc']:.3f}")
        
        with col2:
            st.metric("Random Forest Accuracy", 
                     f"{results[models_list[1]]['accuracy']*100:.2f}%")
            st.metric("AUC-ROC", f"{results[models_list[1]]['auc']:.3f}")
        
        with col3:
            st.metric("XGBoost Accuracy", 
                     f"{results[models_list[2]]['accuracy']*100:.2f}%")
            st.metric("AUC-ROC", f"{results[models_list[2]]['auc']:.3f}")
        
        # ROC Curves
        st.plotly_chart(dashboard.create_roc_curves(results), use_container_width=True)
        
        # Confusion Matrices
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
                    textfont={"size": 16}
                ))
                fig.update_layout(
                    title=name,
                    height=300,
                    paper_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Feature Importance
        st.subheader("Feature Importance (Random Forest)")
        
        rf_importance = results['Random Forest']['feature_importance']
        if rf_importance is not None:
            importance_df = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': rf_importance
            }).sort_values('Importance', ascending=True)
            
            fig = go.Figure(go.Bar(
                x=importance_df['Importance'],
                y=importance_df['Feature'],
                orientation='h',
                marker=dict(
                    color=importance_df['Importance'],
                    colorscale='Viridis',
                    showscale=True
                ),
                text=importance_df['Importance'].round(3),
                textposition='outside'
            ))
            
            fig.update_layout(
                title="Feature Importance Ranking",
                xaxis_title="Importance Score",
                height=600,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.9)"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Classification Reports
        st.subheader("Detailed Classification Reports")
        for name, result in results.items():
            with st.expander(f"📋 {name} Classification Report"):
                report = classification_report(
                    result['y_test'], 
                    result['predictions'],
                    target_names=['No Distress', 'Distress'],
                    output_dict=True
                )
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
    
    elif page == "🔮 Forecasting":
        st.header("🔮 Time Series Forecasting")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_company = st.selectbox("Select Company", ['AAPL', 'GOOGL'])
        
        with col2:
            selected_metric = st.selectbox(
                "Select Metric",
                ['z_score', 'health_score', 'roe', 'current_ratio', 'fcf_margin']
            )
        
        forecast_periods = st.slider("Forecast Periods (Quarters)", 2, 8, 4)
        
        if st.button("🚀 Generate Forecast", type="primary"):
            with st.spinner('🔄 Running ARIMA forecast...'):
                fig, forecast, forecast_dates = dashboard.time_series_forecast(
                    df, selected_company, selected_metric, forecast_periods
                )
                
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Forecast Table
                    st.subheader("📊 Forecast Values")
                    forecast_df = pd.DataFrame({
                        'Quarter': forecast_dates.strftime('%Y-Q%q'),
                        'Forecasted Value': forecast.round(2)
                    })
                    st.dataframe(forecast_df, use_container_width=True)
                    
                    # Interpretation
                    st.subheader("🔍 Forecast Interpretation")
                    trend = "increasing" if forecast.iloc[-1] > forecast.iloc[0] else "decreasing"
                    
                    if selected_metric == 'z_score':
                        if forecast.iloc[-1] < 2.6:
                            st.error(f"⚠️ WARNING: Z-Score trending into distress zone ({forecast.iloc[-1]:.2f})")
                        elif forecast.iloc[-1] < 3.0:
                            st.warning(f"⚠️ CAUTION: Z-Score in gray zone ({forecast.iloc[-1]:.2f})")
                        else:
                            st.success(f"✅ SAFE: Z-Score remains healthy ({forecast.iloc[-1]:.2f})")
                    
                    st.info(f"📈 {selected_metric.upper()} is {trend} over the forecast period")
                else:
                    st.error("❌ Unable to generate forecast. Insufficient data or model error.")
        
        # Multiple Metrics Comparison
        st.markdown("---")
        st.subheader("📊 Multi-Metric Forecast Comparison")
        
        if st.button("Generate Multi-Metric Forecast"):
            metrics_to_forecast = ['z_score', 'health_score', 'roe']
            
            fig = make_subplots(
                rows=3, cols=1,
                subplot_titles=[m.upper() for m in metrics_to_forecast],
                vertical_spacing=0.1
            )
            
            for idx, metric in enumerate(metrics_to_forecast, 1):
                for company, color in [('AAPL', dashboard.colors['apple']), 
                                      ('GOOGL', dashboard.colors['google'])]:
                    company_data = df[df['company']==company].sort_values('report_period')
                    ts_data = company_data.set_index('report_period')[metric].dropna()
                    
                    fig.add_trace(
                        go.Scatter(
                            x=ts_data.index,
                            y=ts_data.values,
                            name=f"{company} - {metric}",
                            line=dict(color=color, width=2),
                            showlegend=(idx==1)
                        ),
                        row=idx, col=1
                    )
            
            fig.update_layout(
                height=900,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.9)"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "📥 Export Data":
        st.header("📥 Data Export & Documentation")
        
        st.subheader("📊 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Features", len(df.columns))
        with col2:
            st.metric("Total Records", len(df))
        with col3:
            st.metric("Distress Cases", df['financial_distress'].sum())
        with col4:
            st.metric("Distress Rate", f"{df['financial_distress'].mean()*100:.1f}%")
        
        # Sample Data Preview
        st.subheader("🔍 Data Preview")
        preview_cols = ['company', 'report_period', 'revenues', 'net_income', 
                       'current_ratio', 'debt_to_equity', 'roe', 'z_score', 
                       'health_score', 'risk_level', 'financial_distress']
        st.dataframe(df[preview_cols].tail(10), use_container_width=True)
        
        # Feature Categories
        st.subheader("📋 Feature Categories")
        
        categories = {
            'Raw Financial Data': [
                'revenues', 'gross_profit', 'operating_income', 'net_income',
                'total_assets', 'total_liabilities', 'total_equity', 'total_debt',
                'current_assets', 'current_liabilities', 'cash_and_cash_equivalents',
                'cash_from_operations', 'capital_expenditures'
            ],
            'Liquidity Ratios': [
                'current_ratio', 'quick_ratio', 'cash_ratio', 'working_capital',
                'operating_cash_flow_ratio'
            ],
            'Leverage Ratios': [
                'debt_to_equity', 'debt_to_assets', 'equity_ratio', 'debt_ratio'
            ],
            'Profitability Ratios': [
                'gross_profit_margin', 'operating_margin', 'net_profit_margin',
                'roa', 'roe', 'roic'
            ],
            'Cash Flow Metrics': [
                'cash_flow_margin', 'free_cash_flow', 'fcf_margin', 'capex_intensity'
            ],
            'Efficiency Ratios': [
                'asset_turnover', 'receivables_turnover'
            ],
            'Growth Metrics': [
                'revenue_growth', 'net_income_growth', 'assets_growth'
            ],
            'Risk Scores': [
                'z_score', 'f_score', 'health_score'
            ],
            'Risk Indicators': [
                'liquidity_risk', 'leverage_risk', 'profitability_risk',
                'cash_flow_risk', 'bankruptcy_risk', 'financial_distress',
                'risk_score', 'risk_level', 'investment_rating'
            ]
        }
        
        for category, features in categories.items():
            with st.expander(f"📁 {category} ({len(features)} features)"):
                st.write(", ".join(features))
        
        # Download Button
        st.markdown("---")
        st.subheader("💾 Download Complete Dataset")
        
        st.markdown(dashboard.export_dataset(df), unsafe_allow_html=True)
        
        # Summary Statistics
        st.subheader("📈 Summary Statistics")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:15]  # First 15 numeric columns
        summary_stats = df[numeric_cols].describe().T
        st.dataframe(summary_stats.style.format("{:.2f}"), use_container_width=True)
        
        # Correlation Matrix
        st.subheader("🔗 Correlation Matrix (Key Metrics)")
        
        corr_features = ['current_ratio', 'debt_to_equity', 'roe', 'net_profit_margin',
                        'z_score', 'health_score', 'fcf_margin', 'financial_distress']
        corr_matrix = df[corr_features].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            height=600,
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Data Quality Report
        st.subheader("✅ Data Quality Report")
        
        quality_df = pd.DataFrame({
            'Feature': df.columns,
            'Non-Null Count': df.count(),
            'Null Count': df.isnull().sum(),
            'Null %': (df.isnull().sum() / len(df) * 100).round(2),
            'Unique Values': df.nunique()
        })
        
        st.dataframe(quality_df.head(20), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 20px; color: #666;'>
        <p><strong>Financial Risk Intelligence Platform</strong> | Powered by Machine Learning & Advanced Analytics</p>
        <p>📊 Data Sources: SEC 10-K/10-Q Filings | 🤖 Models: Logistic Regression, Random Forest, XGBoost | 📈 Forecasting: ARIMA</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

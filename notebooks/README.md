# Modeling Workflow Notebooks

Suggested notebook sequence to execute the analytics objective:

1. 01_data_labeling.ipynb
   - Load company CSVs via `models.data`.
   - Create forward-looking distress labels with `models.labels.create_distress_label`.
   - Save labeled datasets for reproducibility.

2. 02_feature_engineering.ipynb
   - Add rolling, YoY, and composite features with `models.features.add_basic_features`.
   - Inspect feature distributions and leakage checks.

3. 03_classification_models.ipynb
   - Train Logistic, Random Forest, and XGBoost using `models.classifiers.train_evaluate_models`.
   - Record metrics (ROC-AUC, PR-AUC, F1) and compare.

4. 04_time_series_forecasts.ipynb
   - Forecast key risk ratios (e.g., interest_coverage, debt_to_equity) using ARIMA, SARIMA, Prophet in `models.timeseries`.
   - Integrate horizon forecasts as features for the classifier (optional).

5. 05_evaluation_reporting.ipynb
   - Summarize results per company, plot PR curves with `models.eval.precision_recall_points`.
   - Build final tables/figures for reporting.
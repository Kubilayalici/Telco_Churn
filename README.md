# Telco customer churn

Of the 1,869 customers who left, 1,655 had a month-to-month contract. How much of that concentration comes from the size of the group, and how much from its churn rate?

| Contract | Customers | Left | Churn rate |
| --- | ---: | ---: | ---: |
| Month-to-month | 3,875 | 1,655 | 42.71% |
| One year | 1,473 | 166 | 11.27% |
| Two year | 1,695 | 48 | 2.83% |
| All | 7,043 | 1,869 | 26.54% |

The monthly group accounts for 55% of customers and 89% of departures. Among monthly customers in their first 12 months, 1,024 of 1,994 left. This group is a useful starting point for an onboarding experiment. The data alone cannot tell us whether switching contracts would prevent churn.

[Explore the data in Turkish](notebook/churn_eda.ipynb) · [View model scores and parameters](reports/metrics.json)

## Predicting churn

The experiment used a stratified 80/20 split with seed 42 and compared two settings per model on the same five folds of the 5,634 training rows. Each fold fits its own imputation, scaling and one-hot encoding. The pipeline excludes customer IDs and the target, counts active services and flags customers with at most 12 months of tenure. All 11 blank total charges occur at zero months of tenure. The numeric imputer fills them with the training median.

| Model | Mean validation ROC AUC |
| --- | ---: |
| Histogram gradient boosting | 0.84792 |
| Random forest | 0.84786 |
| CatBoost | 0.84705 |
| Logistic regression | 0.84646 |
| XGBoost | 0.84143 |

The highest mean score selected histogram gradient boosting with seven leaf nodes per tree. Random forest was effectively tied. The small differences give little reason to expect a consistent advantage on new data.

### Results on 1,409 test customers

At a threshold of 0.50, the model flagged 299 people. Of these, 199 left and 100 stayed. It missed 175 of the 374 departures.

| ROC AUC | Accuracy | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.842 | 80.5% | 66.6% | 53.2% | 0.591 |

![ROC curve and confusion matrix at a threshold of 0.50](reports/evaluation.png)

If missing a departure costs more than an extra call, evaluate lower thresholds on out-of-fold training predictions against the available call budget. The split is random and the dataset is a snapshot. A later cohort would be needed to assess future performance.

### Which inputs matter most?

Shuffling contract type caused the largest drop in test ROC AUC, followed by tenure. The chart shows the ten largest average drops across five shuffles per input. The pipeline recalculates derived features after each shuffle. Correlated inputs can share predictive information.

![Permutation importance by original input](reports/importance.png)

## Run locally

Use Python 3.12 in a virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt pytest
python notebook/model_trainer.py
python -m pytest -q
python -m streamlit run streamlit_app.py
```

The default run compares the three scikit-learn models. To reproduce the five-model report, run these commands before launching the app.

```bash
python -m pip install -r requirements-extra.txt
python notebook/model_trainer.py --extra
```

Each run replaces the metrics and plots in `reports/` and saves the fitted pipeline locally to `artifacts/churn.joblib`. The Turkish Streamlit form uses that same pipeline. Choose a sample profile, edit its services and submit to see a risk score. Scores have not been independently calibrated.

The [source CSV](notebook/data/Telco-Customer-Churn.csv) is included. For the exploratory analysis, open the notebook in Jupyter or run `python notebook/eda.py` for the detailed column summaries and plots.

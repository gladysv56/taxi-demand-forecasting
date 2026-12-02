# Taxi Demand Forecasting (Time Series)

[🇪🇸 Leer en español](README.es.md)

Time series project (TripleTen Data Science bootcamp) for Sweet Lift Taxi: predict the number of taxi orders at airports for the **next hour**, so the company can attract more drivers during peak hours.

## Goal

Build a model whose **RMSE on the test set is ≤ 48**. Data is split chronologically (no shuffling): the last 10% is the test set, the last 10% of the remainder is a validation set, and the rest is training data.

## Approach

1. **Preparation:** loaded the data with the timestamp as index, checked it was sorted, and resampled to one-hour intervals.
2. **Analysis:** seasonal decomposition (trend, seasonality, residuals).
   - Demand grows steadily over the six months analyzed.
   - Clear 24-hour seasonality: peak around midnight, trough around 6 AM, consistent across the week.
   - About 4% of residuals are outliers (more than 50 orders from the mean); they were kept because they are demand peaks the model needs to learn.
3. **Feature engineering:** hour, day, day of week, lags of 1 and 24 hours, and a 3-hour rolling mean (computed with `shift(1)` to avoid leaking the current value).
4. **Modeling:** Linear Regression, Random Forest (grid over `n_estimators` and `max_depth`) and CatBoost (several learning rates). Hyperparameters and the final model are chosen on the **validation set**.
5. **Testing:** each model is refit on training + validation with its best hyperparameters and evaluated **once** on the test set, which was never used for any decision.

## Results

| Model | Validation RMSE | Test RMSE |
|---|---|---|
| Linear Regression | 36.20 | 48.03 |
| Random Forest (`n_estimators=200`, `max_depth=15`) | 35.40 | 49.03 |
| **CatBoost** (`learning_rate=0.03`, 500 iterations, depth 6) | **35.08** | **42.97** |

The final model was chosen on the validation set (CatBoost), then evaluated once on the test set: **RMSE 42.97, below the 48 target**. The other two models did not meet it. Test RMSE is higher than validation RMSE, which is reasonable since the test set is the last period of the series, where demand is higher and more variable.

## Tech stack

Python, pandas, statsmodels, scikit-learn, CatBoost, matplotlib. Jupyter Notebook.

## Repository contents

- `prediccion_demanda_taxis.ipynb`: full analysis and models (written in Spanish).

## Data

`data/taxi.csv` is included: 10-minute order counts (`num_orders`) from March to August 2018, which the notebook resamples to hourly totals. To run it, install the dependencies (`pandas`, `scikit-learn`, `statsmodels`, `catboost`, `matplotlib`) and run the notebook from the repository root.

## Author

Gladys Vanesa M. G. — [LinkedIn](https://www.linkedin.com/in/gladysvanesamg) · [GitHub](https://github.com/gladysv56)

# Freight Rate Prediction

Predicts the posted rate of a freight load.

## Run

1. Put these files in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.\
   `validation.csv` is used only to produce the final predictions.
2. The provided `score.py` is included next to `train_predict.py`.
3. Run with Python 3.12 (Python 3.15 has no pandas 2.x packages):

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_predict.py
```

Outputs are written to `outputs/`:

- `validation_predictions.csv`
- `december_chart_inputs.csv`
- `validation_results.csv` (model comparison)
- `scorer_results/candidate_december.png`

The analysis, charts and model comparison are in `freight_rate_prediction.ipynb`.

## Approach

- **Split:** expanding-window, by time. Train on months 1-4, 1-6 and 1-8; test on the following
  two months. The final model is trained on January-October to predict November-December.
- **Target:** log of rate per mile.
- **Model:** linear regression with a time trend, plus a Random Forest on its residuals.
- **Cleaning:** negative weights made positive and flagged; missing `market_index` filled with
  the same-day median; extreme rates removed from training only.
- **Excluded:** `quote_signal`, because its relationship with the rate changes sign between
  months. City names are not used, since validation has cities absent from training.

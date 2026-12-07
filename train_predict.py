"""Freight rate prediction: validation, final training and prediction files.

Usage:
    python train_predict.py              # compare models, train final, write outputs
    python train_predict.py --skip-eval  # train final and write outputs only

validation.csv is used only to produce the final predictions.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

EQUIPMENT = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
# quote_signal is left out on purpose: its relationship with the rate flips sign by month.
FEATURES = [
    "distance", "log_distance", "equipment_code", "weight_clean", "weight_negative",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index_filled", "dow",
]
OUTLIER_LOG_RESIDUAL = 0.35


def read(name):
    """Read a data file from the data/ folder."""
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Put {name} in {DATA}")
    return pd.read_csv(path)


def make_features(frame):
    x = frame.copy()
    date = pd.to_datetime(x["date"])
    x["log_distance"] = np.log(x["distance"])
    x["equipment_code"] = x["equipment"].map(EQUIPMENT)
    x["weight_negative"] = (x["weight"] < 0).astype(int)
    x["weight_clean"] = x["weight"].abs()  # negative weights treated as sign errors
    x["market_index_filled"] = x["market_index"].fillna(
        x.groupby("date")["market_index"].transform("median")
    )
    x["dow"] = date.dt.dayofweek
    x["month"] = date.dt.month
    x["t"] = (date - pd.Timestamp("2025-01-01")).dt.days / 30.0  # time trend, in months
    return x


def log_rpm(frame):
    """Target: log of rate per mile."""
    return np.log(frame["posted_rate"] / frame["distance"])


def random_forest():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.7,
                                 n_jobs=-1, random_state=42)


def xgboost_model():
    return XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, min_child_weight=40,
                        subsample=0.8, objective="reg:absoluteerror", random_state=42)


def linear_matrix(d, weight_fill, trend):
    cols = [
        d.log_distance, d.distance / 1000, d.equipment_code == 1, d.equipment_code == 2,
        d.weight_clean.fillna(weight_fill) / 1e4, d.market_index_filled,
    ]
    if trend:
        cols.append(d.t)
    return np.column_stack(cols).astype(float)


def fit_linear(train, trend=True):
    """Linear regression, refitted after dropping extreme rates. Returns (model, rows kept, weight fill)."""
    y = log_rpm(train)
    weight_fill = train.weight_clean.median()
    x = linear_matrix(train, weight_fill, trend)
    keep = np.ones(len(train), dtype=bool)
    for _ in range(3):
        linear = LinearRegression().fit(x[keep], y[keep])
        keep = np.abs(y - linear.predict(x)).values < OUTLIER_LOG_RESIDUAL
    return linear, keep, weight_fill


def fit_model(train, trees=random_forest, trend=True):
    """Final model: linear regression (carries the trend) plus a Random Forest on its errors."""
    linear, keep, weight_fill = fit_linear(train, trend)
    forest = None
    if trees is not None:
        residual = log_rpm(train) - linear.predict(linear_matrix(train, weight_fill, trend))
        forest = trees().fit(train.loc[keep, FEATURES], residual[keep])

    def predict(d):
        p = linear.predict(linear_matrix(d, weight_fill, trend))
        if forest is not None:
            p = p + forest.predict(d[FEATURES])
        return np.exp(p) * d["distance"].values

    return predict


def fit_trees_only(train, trees, features):
    _, keep, _ = fit_linear(train)  # same outlier rule for every model
    model = trees().fit(train.loc[keep, features], log_rpm(train)[keep])
    return lambda d: np.exp(model.predict(d[features])) * d["distance"].values


def metrics(actual, predicted):
    error = np.abs(actual - predicted)
    return {
        "bias_pct": np.median((predicted - actual) / actual) * 100,
        "MAE": error.mean(),
        "MedAE": np.median(error),
        "MAPE": (error / actual).mean() * 100,
    }


def evaluate(train):
    """Expanding-window validation: train on earlier months, test on the next two."""
    rows = []
    for end in (4, 6, 8):
        tr = train[train.month <= end]
        te = train[(train.month > end) & (train.month <= end + 2)]
        _, keep, _ = fit_linear(tr)
        clean = tr[keep]
        median_rpm = (clean.posted_rate / clean.distance).groupby(clean.equipment).median()

        predictions = {
            "baseline_rpm": te.equipment.map(median_rpm).values * te.distance.values,
            "linear_no_trend": fit_model(tr, trees=None, trend=False)(te),
            "linear_trend": fit_model(tr, trees=None)(te),
            "random_forest": fit_trees_only(tr, random_forest, FEATURES)(te),
            "random_forest_with_quote_signal": fit_trees_only(tr, random_forest, FEATURES + ["quote_signal"])(te),
            "xgboost": fit_trees_only(tr, xgboost_model, FEATURES)(te),
            "linear_plus_xgboost": fit_model(tr, trees=xgboost_model)(te),
            "linear_plus_random_forest": fit_model(tr)(te),  # final model
        }
        for name, p in predictions.items():
            rows.append({"fold": f"1-{end} -> {end + 1}-{end + 2}", "model": name,
                         **metrics(te.posted_rate.values, p)})
    return pd.DataFrame(rows)


def december_features(raw_train, template):
    """The December file lacks coordinates and market_index; both come from the training data."""
    pickup = raw_train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    delivery = raw_train.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    x = template.drop(columns="predicted_rate").join(pickup, on="pickup").join(delivery, on="delivery")
    # market_index: typical value for each weekday over the last 8 weeks of training.
    date = pd.to_datetime(raw_train["date"])
    recent = raw_train[date > date.max() - pd.Timedelta(days=56)]
    daily = recent.groupby("date")["market_index"].median()
    by_weekday = daily.groupby(pd.to_datetime(daily.index).dayofweek).median()
    x["market_index"] = pd.to_datetime(x["date"]).dt.dayofweek.map(by_weekday)
    x = make_features(x)
    assert not x[FEATURES].isna().any().any(), "missing December features"
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    raw_train = read("train_test.csv")
    train = make_features(raw_train)

    if not args.skip_eval:
        results = evaluate(train)
        results.to_csv(OUT / "validation_results.csv", index=False)
        print(results.round(2).to_string(index=False))
        print(results.groupby("model")[["bias_pct", "MAE", "MedAE", "MAPE"]].mean().round(2).to_string())

    predict = fit_model(train)

    valid = make_features(read("validation.csv"))
    template = read("validation_predictions_template.csv")[["load_id"]]
    rates = pd.Series(np.round(predict(valid), 2), index=valid.load_id)
    predictions_path = OUT / "validation_predictions.csv"
    template.assign(predicted_rate=template.load_id.map(rates)).to_csv(predictions_path, index=False)

    december = read("december_chart_inputs.csv")
    december["predicted_rate"] = np.round(predict(december_features(raw_train, december)), 2)
    december_path = OUT / "december_chart_inputs.csv"
    december.to_csv(december_path, index=False)

    subprocess.run([sys.executable, str(ROOT / "score.py"),
                    "--predictions", str(predictions_path),
                    "--december-predictions", str(december_path)], cwd=OUT, check=True)


if __name__ == "__main__":
    main()

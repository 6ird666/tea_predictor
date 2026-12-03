import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = [
    "tea_type",
    "temp_c",
    "steep_sec",
    "water_ml",
    "leaf_g",
    "infusion_num",
]
TARGET_COLUMNS = ["caffeine_mg", "tannin_mg"]


def print_metrics_table(y_true: pd.DataFrame, y_pred: np.ndarray) -> dict:
    metrics = {}

    print("\n테스트 데이터 성능 지표")
    print("=" * 69)
    print(f"{'Target':<16}{'MAE':>14}{'RMSE':>14}{'R2':>14}")
    print("-" * 69)

    mae_values = []
    rmse_values = []
    r2_values = []

    for index, target in enumerate(TARGET_COLUMNS):
        mae = mean_absolute_error(y_true.iloc[:, index], y_pred[:, index])
        rmse = np.sqrt(mean_squared_error(y_true.iloc[:, index], y_pred[:, index]))
        r2 = r2_score(y_true.iloc[:, index], y_pred[:, index])

        mae_values.append(mae)
        rmse_values.append(rmse)
        r2_values.append(r2)
        metrics[target] = {"MAE": mae, "RMSE": rmse, "R2": r2}

        print(f"{target:<16}{mae:>14.4f}{rmse:>14.4f}{r2:>14.4f}")

    mean_mae = float(np.mean(mae_values))
    mean_rmse = float(np.mean(rmse_values))
    mean_r2 = float(np.mean(r2_values))

    print("-" * 69)
    print(f"{'평균':<16}{mean_mae:>14.4f}{mean_rmse:>14.4f}{mean_r2:>14.4f}")
    print("=" * 69)

    return metrics


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "tea_caffeine_tannin_train.csv"
    model_path = base_dir / "tea_predictor_model.pkl"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = pd.read_csv(data_path)

    missing_features = [column for column in FEATURE_COLUMNS if column not in data.columns]
    missing_targets = [column for column in TARGET_COLUMNS if column not in data.columns]
    if missing_features or missing_targets:
        raise ValueError(
            f"Missing columns: {missing_features + missing_targets}. "
            f"Required features={FEATURE_COLUMNS}, targets={TARGET_COLUMNS}"
        )

    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMNS].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["tea_type"],
            ),
            (
                "numerical",
                "passthrough",
                [
                    "temp_c",
                    "steep_sec",
                    "water_ml",
                    "leaf_g",
                    "infusion_num",
                ],
            ),
        ]
    )

    model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print_metrics_table(y_test, y_pred)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    estimators = pipeline.named_steps["model"].estimators_

    print("\n타깃별 피처 중요도 상위 5개")
    print("=" * 69)
    for target, estimator in zip(TARGET_COLUMNS, estimators):
        importance = pd.Series(
            estimator.feature_importances_,
            index=feature_names,
        ).sort_values(ascending=False)

        print(f"\n[{target}]")
        for rank, (feature_name, score) in enumerate(importance.head(5).items(), start=1):
            print(f"  {rank}. {feature_name:<38} {score:.4f}")

    joblib.dump(pipeline, model_path)
    model_size_bytes = model_path.stat().st_size

    print("\n모델 저장 완료")
    print("=" * 69)
    print(f"경로: {model_path}")
    print(f"파일 크기: {model_size_bytes:,} bytes ({model_size_bytes / 1024:.2f} KB)")


if __name__ == "__main__":
    main()


import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# НАСТРОЙКИ
# ============================================================

FEATURES = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250", "line_2110",
    "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350",
    "line_2410", "line_1210"
]

TARGET = "revenue_target"

DATA_DIR = "data/splits"
ADD_DEL_DIR = "models/add_del"
OUTPUT_DIR = "models/comparison"

# Параметры Ridge
RIDGE_ALPHA = 0.1

# Параметры Elastic Net
# Используем ранее исследованную комбинацию.
ELASTIC_ALPHA = 0.001
ELASTIC_L1_RATIO = 0.9
ELASTIC_MAX_ITER = 20000

RANDOM_STATE = 42


# ============================================================
# ПРЕОБРАЗОВАНИЯ
# ============================================================

def signed_log(x):
    """
    sign(x) * log(1 + abs(x))
    """
    x = np.asarray(x, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sign(x) * np.log1p(np.abs(x))

    result[~np.isfinite(result)] = np.nan

    return result


def signed_log_inverse(x):
    """
    Обратное преобразование signed_log.
    """
    x = np.asarray(x, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sign(x) * np.expm1(np.abs(x))

    return result


# ============================================================
# СОЗДАНИЕ PIPELINE
# ============================================================

def create_pipeline(estimator):

    return Pipeline([
        (
            "signed_log",
            FunctionTransformer(
                signed_log,
                validate=False
            )
        ),
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            RobustScaler()
        ),
        (
            "model",
            estimator
        )
    ])


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mask = (
        np.isfinite(y_true) &
        np.isfinite(y_pred)
    )

    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {
            "count": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan
        }

    return {
        "count": len(y_true),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred)
    }


def print_metrics(name, metrics):

    print("\n" + name)
    print("-" * 60)

    print(f"Наблюдений: {metrics['count']:,}")
    print(f"MAE:  {metrics['MAE']:,.4f}")
    print(f"RMSE: {metrics['RMSE']:,.4f}")
    print(f"R2:   {metrics['R2']:.6f}")


# ============================================================
# ОБУЧЕНИЕ И ПРОГНОЗ
# ============================================================

def train_and_predict(
    name,
    estimator,
    X_train,
    y_train_transformed,
    X_test,
    target_min,
    target_max
):

    print(f"\nОбучение: {name}")

    pipeline = create_pipeline(estimator)

    pipeline.fit(
        X_train,
        y_train_transformed
    )

    predictions_transformed = pipeline.predict(
        X_test
    )

    # Единое ограничение прогнозов для всех обученных моделей.
    predictions_clipped = np.clip(
        predictions_transformed,
        target_min,
        target_max
    )

    clipped_count = int(
        np.sum(
            (predictions_transformed < target_min) |
            (predictions_transformed > target_max)
        )
    )

    predictions = signed_log_inverse(
        predictions_clipped
    )

    print(f"Прогнозов за пределами диапазона: {clipped_count}")

    return pipeline, predictions, clipped_count


# ============================================================
# ГРУППИРОВКА ОРГАНИЗАЦИЙ
# ============================================================

def create_revenue_groups(previous_revenue, quantiles):

    q25, q50, q75, q90 = quantiles

    groups = np.full(
        len(previous_revenue),
        "Не определено",
        dtype=object
    )

    groups[previous_revenue <= 0] = "Нулевая/отрицательная"

    groups[
        (previous_revenue > 0) &
        (previous_revenue <= q25)
    ] = "Малые"

    groups[
        (previous_revenue > q25) &
        (previous_revenue <= q50)
    ] = "Ниже среднего"

    groups[
        (previous_revenue > q50) &
        (previous_revenue <= q75)
    ] = "Выше среднего"

    groups[
        (previous_revenue > q75) &
        (previous_revenue <= q90)
    ] = "Крупные"

    groups[
        previous_revenue > q90
    ] = "Крупнейшие"

    return groups


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("СРАВНЕНИЕ МОДЕЛЕЙ ПРОГНОЗИРОВАНИЯ ВЫРУЧКИ")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. ЗАГРУЗКА ДАННЫХ
    # --------------------------------------------------------

    print("\nЗагрузка данных...")

    train = pd.read_parquet(
        os.path.join(DATA_DIR, "train.parquet")
    )

    validation = pd.read_parquet(
        os.path.join(DATA_DIR, "validation.parquet")
    )

    test = pd.read_parquet(
        os.path.join(DATA_DIR, "test.parquet")
    )

    print(f"Train:      {train.shape}")
    print(f"Validation: {validation.shape}")
    print(f"Test:       {test.shape}")

    required_columns = FEATURES + [TARGET]

    for name, df in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:

        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name}: отсутствуют столбцы {missing}"
            )

    # --------------------------------------------------------
    # 2. ОБЪЕДИНЕНИЕ TRAIN + VALIDATION
    # --------------------------------------------------------

    print("\nОбъединение Train и Validation...")

    train_full = pd.concat(
        [train, validation],
        ignore_index=True
    )

    X_train = train_full[FEATURES]
    y_train = train_full[TARGET].to_numpy(
        dtype=np.float64
    )

    X_test = test[FEATURES]

    y_test = test[TARGET].to_numpy(
        dtype=np.float64
    )

    previous_revenue_train = train_full[
        "line_2110"
    ].to_numpy(dtype=np.float64)

    previous_revenue_test = test[
        "line_2110"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(y_train).all():
        raise ValueError("В обучающих данных есть некорректный target.")

    if not np.isfinite(y_test).all():
        raise ValueError("В тестовых данных есть некорректный target.")

    # --------------------------------------------------------
    # 3. TARGET TRANSFORM
    # --------------------------------------------------------

    print("\nПреобразование целевой переменной...")

    y_train_transformed = signed_log(y_train)

    target_min = np.min(y_train_transformed)
    target_max = np.max(y_train_transformed)

    print(f"Target min: {target_min:.6f}")
    print(f"Target max: {target_max:.6f}")

    # --------------------------------------------------------
    # 4. ADD-DEL FEATURES
    # --------------------------------------------------------

    selected_path = os.path.join(
        ADD_DEL_DIR,
        "selected_features.csv"
    )

    if not os.path.exists(selected_path):
        raise FileNotFoundError(
            "Не найден models/add_del/selected_features.csv"
        )

    selected_df = pd.read_csv(selected_path)

    selected_features = selected_df[
        "feature"
    ].tolist()

    if not selected_features:
        raise ValueError(
            "Файл selected_features.csv пуст."
        )

    invalid_features = [
        feature for feature in selected_features
        if feature not in FEATURES
    ]

    if invalid_features:
        raise ValueError(
            f"Неизвестные признаки Add-Del: {invalid_features}"
        )

    print("\nПризнаки Add-Del:")

    for feature in selected_features:
        print(f"  - {feature}")

    # --------------------------------------------------------
    # 5. ОБУЧЕНИЕ ELASTIC NET
    # --------------------------------------------------------

    elastic_model, elastic_predictions, elastic_clipped = (
        train_and_predict(
            name="Elastic Net",
            estimator=ElasticNet(
                alpha=ELASTIC_ALPHA,
                l1_ratio=ELASTIC_L1_RATIO,
                max_iter=ELASTIC_MAX_ITER,
                random_state=RANDOM_STATE
            ),
            X_train=X_train,
            y_train_transformed=y_train_transformed,
            X_test=X_test,
            target_min=target_min,
            target_max=target_max
        )
    )

    # --------------------------------------------------------
    # 6. ОБУЧЕНИЕ RIDGE НА ВСЕХ ПРИЗНАКАХ
    # --------------------------------------------------------

    ridge_model, ridge_predictions, ridge_clipped = (
        train_and_predict(
            name="Ridge: все признаки",
            estimator=Ridge(
                alpha=RIDGE_ALPHA
            ),
            X_train=X_train,
            y_train_transformed=y_train_transformed,
            X_test=X_test,
            target_min=target_min,
            target_max=target_max
        )
    )

    # --------------------------------------------------------
    # 7. ОБУЧЕНИЕ RIDGE + ADD-DEL
    # --------------------------------------------------------

    add_del_model, add_del_predictions, add_del_clipped = (
        train_and_predict(
            name="Ridge + Add-Del",
            estimator=Ridge(
                alpha=RIDGE_ALPHA
            ),
            X_train=X_train[selected_features],
            y_train_transformed=y_train_transformed,
            X_test=X_test[selected_features],
            target_min=target_min,
            target_max=target_max
        )
    )

    # --------------------------------------------------------
    # 8. BASELINES
    # --------------------------------------------------------

    median_value = np.median(y_train)

    median_predictions = np.full(
        len(y_test),
        median_value
    )

    previous_year_predictions = previous_revenue_test.copy()

    # --------------------------------------------------------
    # 9. ОБЩАЯ ТЕСТОВАЯ ВЫБОРКА
    # --------------------------------------------------------

    predictions_dict = {
        "Elastic Net": elastic_predictions,
        "Ridge: all features": ridge_predictions,
        "Ridge + Add-Del": add_del_predictions,
        "Median baseline": median_predictions,
        "Previous year revenue": previous_year_predictions
    }

    common_mask = (
        np.isfinite(y_test) &
        np.isfinite(previous_revenue_test)
    )

    for predictions in predictions_dict.values():
        common_mask &= np.isfinite(predictions)

    y_common = y_test[common_mask]

    print("\n" + "=" * 70)
    print("ОБЩАЯ ТЕСТОВАЯ ВЫБОРКА")
    print("=" * 70)

    print(
        f"\nКоличество наблюдений: {len(y_common):,}"
    )

    # --------------------------------------------------------
    # 10. ОБЩИЕ МЕТРИКИ
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ МОДЕЛЕЙ")
    print("=" * 70)

    results = []

    for name, predictions in predictions_dict.items():

        metrics = calculate_metrics(
            y_common,
            predictions[common_mask]
        )

        print_metrics(name, metrics)

        results.append({
            "model": name,
            **metrics
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "MAE",
        ascending=True
    )

    print("\n" + "=" * 70)
    print("ИТОГОВАЯ ТАБЛИЦА")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 11. СРАВНЕНИЕ ПО ГРУППАМ ОРГАНИЗАЦИЙ
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("КАЧЕСТВО ПО ГРУППАМ ОРГАНИЗАЦИЙ")
    print("=" * 70)

    positive_train_revenue = previous_revenue_train[
        np.isfinite(previous_revenue_train) &
        (previous_revenue_train > 0)
    ]

    if len(positive_train_revenue) == 0:
        raise ValueError(
            "Нет положительных значений line_2110 в Train."
        )

    quantiles = np.quantile(
        positive_train_revenue,
        [0.25, 0.50, 0.75, 0.90]
    )

    print("\nГраницы групп по выручке 2024 года:")

    print(f"Q25: {quantiles[0]:,.2f}")
    print(f"Q50: {quantiles[1]:,.2f}")
    print(f"Q75: {quantiles[2]:,.2f}")
    print(f"Q90: {quantiles[3]:,.2f}")

    groups = create_revenue_groups(
        previous_revenue_test[common_mask],
        quantiles
    )

    group_results = []

    group_order = [
        "Нулевая/отрицательная",
        "Малые",
        "Ниже среднего",
        "Выше среднего",
        "Крупные",
        "Крупнейшие"
    ]

    for group_name in group_order:

        group_mask = groups == group_name

        if group_mask.sum() == 0:
            continue

        y_group = y_common[group_mask]

        for model_name, predictions in predictions_dict.items():

            pred_group = predictions[common_mask][group_mask]

            metrics = calculate_metrics(
                y_group,
                pred_group
            )

            group_results.append({
                "group": group_name,
                "model": model_name,
                **metrics
            })

    group_df = pd.DataFrame(group_results)

    for group_name in group_order:

        group_part = group_df[
            group_df["group"] == group_name
        ]

        if group_part.empty:
            continue

        print("\n" + "-" * 70)
        print(group_name.upper())
        print("-" * 70)

        print(
            group_part[
                ["model", "count", "MAE", "RMSE", "R2"]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # 12. СОХРАНЕНИЕ ПРЕДСКАЗАНИЙ
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
        "y_true": y_common,
        "previous_year_revenue": previous_revenue_test[common_mask],
        "group": groups,
        "Elastic Net": elastic_predictions[common_mask],
        "Ridge_all": ridge_predictions[common_mask],
        "Ridge_Add_Del": add_del_predictions[common_mask],
        "Median": median_predictions[common_mask],
        "Previous_year_baseline": previous_year_predictions[common_mask]
    })

    prediction_df.to_parquet(
        os.path.join(
            OUTPUT_DIR,
            "test_predictions.parquet"
        ),
        index=False
    )

    # --------------------------------------------------------
    # 13. СОХРАНЕНИЕ ТАБЛИЦ
    # --------------------------------------------------------

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "model_metrics.csv"
        ),
        index=False
    )

    group_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "group_metrics.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # 14. СОХРАНЕНИЕ МОДЕЛЕЙ
    # --------------------------------------------------------

    models = {
        "elastic_net": elastic_model,
        "ridge_all": ridge_model,
        "ridge_add_del": add_del_model
    }

    joblib.dump(
        {
            "models": models,
            "features": FEATURES,
            "add_del_features": selected_features,
            "target_transform": "signed_log",
            "feature_transform": "signed_log",
            "target_min": float(target_min),
            "target_max": float(target_max),
            "clip_predictions": True,
            "elastic_alpha": ELASTIC_ALPHA,
            "elastic_l1_ratio": ELASTIC_L1_RATIO,
            "ridge_alpha": RIDGE_ALPHA
        },
        os.path.join(
            OUTPUT_DIR,
            "comparison_models.joblib"
        )
    )

    # --------------------------------------------------------
    # 15. СОХРАНЕНИЕ КОНФИГУРАЦИИ
    # --------------------------------------------------------

    config = {
        "train_size": len(train),
        "validation_size": len(validation),
        "train_validation_size": len(train_full),
        "test_size": len(test),
        "common_test_size": len(y_common),
        "features_count": len(FEATURES),
        "add_del_features": selected_features,
        "ridge_alpha": RIDGE_ALPHA,
        "elastic_alpha": ELASTIC_ALPHA,
        "elastic_l1_ratio": ELASTIC_L1_RATIO,
        "target_transform": "signed_log",
        "feature_transform": "signed_log",
        "prediction_clipping": True,
        "target_transformed_min": float(target_min),
        "target_transformed_max": float(target_max),
        "clipped_predictions": {
            "elastic_net": elastic_clipped,
            "ridge_all": ridge_clipped,
            "ridge_add_del": add_del_clipped
        }
    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "comparison_config.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=4
        )

    # --------------------------------------------------------
    # 16. ЛУЧШАЯ МОДЕЛЬ
    # --------------------------------------------------------

    best_model = results_df.iloc[0]

    print("\n" + "=" * 70)
    print("ЛУЧШАЯ МОДЕЛЬ ПО MAE")
    print("=" * 70)

    print(f"\nМодель: {best_model['model']}")
    print(f"MAE: {best_model['MAE']:,.4f}")
    print(f"RMSE: {best_model['RMSE']:,.4f}")
    print(f"R2: {best_model['R2']:.6f}")

    print("\nРезультаты сохранены в:", OUTPUT_DIR)

    print("\nФайлы:")
    print("- model_metrics.csv")
    print("- group_metrics.csv")
    print("- test_predictions.parquet")
    print("- comparison_models.joblib")
    print("- comparison_config.json")

    print("\nСРАВНЕНИЕ ЗАВЕРШЕНО")


if __name__ == "__main__":
    main()

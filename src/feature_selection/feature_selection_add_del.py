
import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
MODEL_DIR = "models/add_del"

RIDGE_ALPHA = 0.1
MIN_IMPROVEMENT = 0.0001
MAX_ITERATIONS = 30


# ============================================================
# ПРЕОБРАЗОВАНИЯ
# ============================================================

def signed_log(x):
    """
    Signed log:
    sign(x) * log(1 + abs(x))

    Сохраняет знак отрицательных финансовых показателей.
    """
    x = np.asarray(x, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sign(x) * np.log1p(np.abs(x))

    result[~np.isfinite(result)] = np.nan

    return result


def signed_log_inverse(x):
    """
    Обратное преобразование signed log.
    """
    x = np.asarray(x, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sign(x) * np.expm1(np.abs(x))

    return result


def make_model():
    """
    Единый pipeline для Add-Del и финальной модели.

    Важно: преобразование признаков выполняется
    до заполнения пропусков и масштабирования.
    """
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
            "ridge",
            Ridge(alpha=RIDGE_ALPHA)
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
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }


def print_metrics(name, metrics):
    print(f"\n{name}")
    print("-" * 55)
    print(f"Количество наблюдений: {metrics['count']:,}")
    print(f"MAE:  {metrics['MAE']:,.6f}")
    print(f"RMSE: {metrics['RMSE']:,.6f}")
    print(f"R2:   {metrics['R2']:.6f}")


# ============================================================
# ОЦЕНКА НАБОРА ПРИЗНАКОВ
# ============================================================

def evaluate_features(
    selected_features,
    X_train,
    X_val,
    y_train_transformed,
    y_val_transformed
):
    """
    Обучает Ridge на выбранных признаках
    и возвращает MAE на Validation.

    Признаки уже прошли signed_log,
    imputation и scaling.
    """

    if len(selected_features) == 0:
        prediction = np.full(
            len(y_val_transformed),
            np.mean(y_train_transformed)
        )

        return mean_absolute_error(
            y_val_transformed,
            prediction
        )

    train_indices = [
        FEATURES.index(feature)
        for feature in selected_features
    ]

    X_train_selected = X_train[:, train_indices]
    X_val_selected = X_val[:, train_indices]

    model = Ridge(alpha=RIDGE_ALPHA)

    model.fit(
        X_train_selected,
        y_train_transformed
    )

    predictions = model.predict(X_val_selected)

    return mean_absolute_error(
        y_val_transformed,
        predictions
    )


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 65)
    print("ADD-DEL: ПОШАГОВЫЙ ОТБОР ПРИЗНАКОВ")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. ЗАГРУЗКА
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
            column for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name}: отсутствуют столбцы {missing}"
            )

    # --------------------------------------------------------
    # 2. ПОДГОТОВКА ДАННЫХ
    # --------------------------------------------------------

    print("\nПодготовка признаков...")

    X_train_raw = train[FEATURES].to_numpy(
        dtype=np.float64
    )

    X_val_raw = validation[FEATURES].to_numpy(
        dtype=np.float64
    )

    X_test_raw = test[FEATURES].to_numpy(
        dtype=np.float64
    )

    y_train = train[TARGET].to_numpy(
        dtype=np.float64
    )

    y_val = validation[TARGET].to_numpy(
        dtype=np.float64
    )

    y_test = test[TARGET].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(y_train).all():
        raise ValueError("В Train обнаружены некорректные target")

    if not np.isfinite(y_val).all():
        raise ValueError("В Validation обнаружены некорректные target")

    if not np.isfinite(y_test).all():
        raise ValueError("В Test обнаружены некорректные target")

    # --------------------------------------------------------
    # 3. SIGNED LOG ДЛЯ X
    # --------------------------------------------------------

    print("Преобразование признаков signed_log...")

    X_train_log = signed_log(X_train_raw)
    X_val_log = signed_log(X_val_raw)

    # --------------------------------------------------------
    # 4. IMPUTER И SCALER
    # --------------------------------------------------------

    print("Заполнение пропусков...")
    
    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(
        X_train_log
    )

    X_val_imputed = imputer.transform(
        X_val_log
    )

    print("Масштабирование признаков...")

    scaler = RobustScaler()

    X_train = scaler.fit_transform(
        X_train_imputed
    )

    X_val = scaler.transform(
        X_val_imputed
    )

    # --------------------------------------------------------
    # 5. ПРЕОБРАЗОВАНИЕ TARGET
    # --------------------------------------------------------

    y_train_transformed = signed_log(y_train)
    y_val_transformed = signed_log(y_val)

    print("\nПреобразование завершено.")

    # --------------------------------------------------------
    # 6. ADD-DEL
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("НАЧАЛО АЛГОРИТМА ADD-DEL")
    print("=" * 65)

    selected_features = []
    history = []

    current_mae = evaluate_features(
        selected_features,
        X_train,
        X_val,
        y_train_transformed,
        y_val_transformed
    )

    print(
        f"\nНачальный MAE (без признаков): "
        f"{current_mae:.6f}"
    )

    all_features = FEATURES.copy()

    # --------------------------------------------------------
    # ПЕРВАЯ ИТЕРАЦИЯ: ВЫБОР ЛУЧШЕГО ОДИНОЧНОГО ПРИЗНАКА
    # --------------------------------------------------------

    print("\n[ADD] Проверка одиночных признаков...")

    single_feature_results = []

    for feature in all_features:

        mae = evaluate_features(
            [feature],
            X_train,
            X_val,
            y_train_transformed,
            y_val_transformed
        )

        single_feature_results.append(
            (feature, mae)
        )

        print(f"  {feature}: MAE = {mae:.6f}")

    single_feature_results.sort(
        key=lambda item: item[1]
    )

    best_feature, best_mae = single_feature_results[0]

    selected_features.append(best_feature)
    current_mae = best_mae

    history.append({
        "iteration": 1,
        "action": "ADD_FIRST",
        "feature": best_feature,
        "feature_count": 1,
        "validation_mae": current_mae
    })

    print(f"\nПервый выбранный признак: {best_feature}")
    print(f"MAE: {current_mae:.6f}")

    # --------------------------------------------------------
    # ОСНОВНОЙ ADD-DEL
    # --------------------------------------------------------

    for iteration in range(2, MAX_ITERATIONS + 1):

        print("\n" + "-" * 65)
        print(f"ИТЕРАЦИЯ {iteration}")
        print("-" * 65)

        improved = False

        # ====================================================
        # ADD
        # ====================================================

        print("\n[ADD] Проверка признаков...")

        best_add_feature = None
        best_add_mae = current_mae

        remaining_features = [
            f for f in all_features
            if f not in selected_features
        ]

        for feature in remaining_features:

            candidate_features = (
                selected_features + [feature]
            )

            mae = evaluate_features(
                candidate_features,
                X_train,
                X_val,
                y_train_transformed,
                y_val_transformed
            )

            print(f"  {feature}: MAE = {mae:.6f}")

            if mae < best_add_mae:
                best_add_mae = mae
                best_add_feature = feature

        if (
            best_add_feature is not None
            and current_mae - best_add_mae >= MIN_IMPROVEMENT
        ):

            selected_features.append(best_add_feature)
            current_mae = best_add_mae
            improved = True

            history.append({
                "iteration": iteration,
                "action": "ADD",
                "feature": best_add_feature,
                "feature_count": len(selected_features),
                "validation_mae": current_mae
            })

            print(
                f"\n[ADD] Добавлен признак: "
                f"{best_add_feature}"
            )

            print(f"MAE: {current_mae:.6f}")

        else:
            print("\nДобавление признаков не улучшает качество.")

        # ====================================================
        # DEL
        # ====================================================

        print("\n[DEL] Проверка удаления признаков...")

        best_del_feature = None
        best_del_mae = current_mae

        if len(selected_features) > 1:

            for feature in selected_features:

                candidate_features = [
                    f for f in selected_features
                    if f != feature
                ]

                mae = evaluate_features(
                    candidate_features,
                    X_train,
                    X_val,
                    y_train_transformed,
                    y_val_transformed
                )

                print(
                    f"  Удаление {feature}: MAE = {mae:.6f}"
                )

                if mae < best_del_mae:
                    best_del_mae = mae
                    best_del_feature = feature

        if (
            best_del_feature is not None
            and current_mae - best_del_mae >= MIN_IMPROVEMENT
        ):

            selected_features.remove(best_del_feature)
            current_mae = best_del_mae
            improved = True

            history.append({
                "iteration": iteration,
                "action": "DEL",
                "feature": best_del_feature,
                "feature_count": len(selected_features),
                "validation_mae": current_mae
            })

            print(
                f"\n[DEL] Удалён признак: "
                f"{best_del_feature}"
            )

            print(f"MAE: {current_mae:.6f}")

        # ====================================================
        # СОСТОЯНИЕ
        # ====================================================

        print("\nТекущий набор признаков:")

        for feature in selected_features:
            print(f"  - {feature}")

        print(f"Количество: {len(selected_features)}")
        print(f"MAE: {current_mae:.6f}")

        if not improved:
            print("\nАлгоритм не нашёл улучшений. Остановка.")
            break

    # --------------------------------------------------------
    # 7. РЕЗУЛЬТАТЫ ОТБОРА
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("РЕЗУЛЬТАТЫ ADD-DEL")
    print("=" * 65)

    print("\nВыбранные признаки:")

    for feature in selected_features:
        print(f"  - {feature}")

    print(f"\nКоличество: {len(selected_features)} из {len(FEATURES)}")
    print(f"Validation MAE: {current_mae:.6f}")

    if current_mae >= evaluate_features(
        [],
        X_train,
        X_val,
        y_train_transformed,
        y_val_transformed
    ):
        print(
            "\nВНИМАНИЕ: выбранная модель не улучшила "
            "начальный baseline в преобразованном пространстве."
        )

    # --------------------------------------------------------
    # 8. ФИНАЛЬНОЕ ОБУЧЕНИЕ
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ФИНАЛЬНОЕ ОБУЧЕНИЕ")
    print("=" * 65)

    X_train_full = pd.concat(
        [
            train[FEATURES],
            validation[FEATURES]
        ],
        ignore_index=True
    )

    y_train_full = np.concatenate(
        [y_train, y_val]
    )

    X_train_full_selected = X_train_full[
        selected_features
    ]

    y_train_full_transformed = signed_log(
        y_train_full
    )

    final_model = make_model()

    final_model.fit(
        X_train_full_selected,
        y_train_full_transformed
    )

    # --------------------------------------------------------
    # 9. ПРОГНОЗ TEST
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ОЦЕНКА НА TEST")
    print("=" * 65)

    X_test_selected = test[
        selected_features
    ]

    predictions_transformed = final_model.predict(
        X_test_selected
    )

    # Диапазон целевой переменной на Train + Validation.
    target_min = np.min(y_train_full_transformed)
    target_max = np.max(y_train_full_transformed)

    print("\nДиапазон прогнозов до ограничения:")
    print(f"Минимум: {np.min(predictions_transformed):.6f}")
    print(f"Максимум: {np.max(predictions_transformed):.6f}")

    print("\nДопустимый диапазон:")
    print(f"Минимум: {target_min:.6f}")
    print(f"Максимум: {target_max:.6f}")

    clipped_count = np.sum(
        (predictions_transformed < target_min) |
        (predictions_transformed > target_max)
    )

    print(f"Прогнозов за пределами диапазона: {clipped_count}")

    # Ограничиваем экстремальные прогнозы.
    predictions_transformed_clipped = np.clip(
        predictions_transformed,
        target_min,
        target_max
    )

    predictions = signed_log_inverse(
        predictions_transformed_clipped
    )

    # --------------------------------------------------------
    # 10. МЕТРИКИ МОДЕЛИ
    # --------------------------------------------------------

    model_metrics_all = calculate_metrics(
        y_test,
        predictions
    )

    print_metrics(
        "ADD-DEL: ВСЯ ТЕСТОВАЯ ВЫБОРКА",
        model_metrics_all
    )

    transformed_test_metrics = calculate_metrics(
        signed_log(y_test),
        predictions_transformed_clipped
    )

    print(
        "\nMAE в преобразованном пространстве: "
        f"{transformed_test_metrics['MAE']:.6f}"
    )

    # --------------------------------------------------------
    # 11. BASELINE: МЕДИАНА
    # --------------------------------------------------------

    median_prediction = np.full(
        len(y_test),
        np.median(y_train_full)
    )

    # --------------------------------------------------------
    # 12. BASELINE: ВЫРУЧКА ПРЕДЫДУЩЕГО ГОДА
    # --------------------------------------------------------

    previous_year_revenue = test[
        "line_2110"
    ].to_numpy(dtype=np.float64)

    # Сравнение моделей на одинаковых строках:
    # целевая переменная и выручка предыдущего года известны.

    common_mask = (
        np.isfinite(y_test) &
        np.isfinite(previous_year_revenue) &
        np.isfinite(predictions)
    )

    y_test_common = y_test[common_mask]

    model_common = predictions[common_mask]

    median_common = median_prediction[common_mask]

    previous_common = previous_year_revenue[common_mask]

    print("\n" + "=" * 65)
    print("СРАВНЕНИЕ НА ОДИНАКОВОЙ ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 65)

    print(
        f"\nКоличество общих наблюдений: "
        f"{len(y_test_common):,}"
    )

    add_del_common_metrics = calculate_metrics(
        y_test_common,
        model_common
    )

    median_common_metrics = calculate_metrics(
        y_test_common,
        median_common
    )

    previous_year_metrics = calculate_metrics(
        y_test_common,
        previous_common
    )

    print_metrics(
        "ADD-DEL",
        add_del_common_metrics
    )

    print_metrics(
        "BASELINE: МЕДИАНА",
        median_common_metrics
    )

    print_metrics(
        "BASELINE: ВЫРУЧКА ПРЕДЫДУЩЕГО ГОДА",
        previous_year_metrics
    )

    # --------------------------------------------------------
    # 13. КОЭФФИЦИЕНТЫ
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("КОЭФФИЦИЕНТЫ МОДЕЛИ")
    print("=" * 65)

    coefficients = final_model.named_steps[
        "ridge"
    ].coef_

    coefficient_df = pd.DataFrame({
        "feature": selected_features,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients)
    })

    coefficient_df = coefficient_df.sort_values(
        "abs_coefficient",
        ascending=False
    )

    print(
        coefficient_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 14. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
    # --------------------------------------------------------

    print("\nСохранение результатов...")

    joblib.dump(
        {
            "model": final_model,
            "selected_features": selected_features,
            "target_transform": "signed_log",
            "feature_transform": "signed_log",
            "ridge_alpha": RIDGE_ALPHA,
            "clip_predictions": True,
            "target_transformed_min": target_min,
            "target_transformed_max": target_max
        },
        os.path.join(
            MODEL_DIR,
            "add_del_model.joblib"
        )
    )

    pd.DataFrame({
        "feature": selected_features
    }).to_csv(
        os.path.join(
            MODEL_DIR,
            "selected_features.csv"
        ),
        index=False
    )

    pd.DataFrame(history).to_csv(
        os.path.join(
            MODEL_DIR,
            "add_del_history.csv"
        ),
        index=False
    )

    coefficient_df.to_csv(
        os.path.join(
            MODEL_DIR,
            "feature_coefficients.csv"
        ),
        index=False
    )

    metrics_df = pd.DataFrame([
        {
            "model": "Add-Del",
            **add_del_common_metrics
        },
        {
            "model": "Median baseline",
            **median_common_metrics
        },
        {
            "model": "Previous year revenue",
            **previous_year_metrics
        },
        {
            "model": "Add-Del (full test)",
            **model_metrics_all
        }
    ])

    metrics_df.to_csv(
        os.path.join(
            MODEL_DIR,
            "test_metrics.csv"
        ),
        index=False
    )

    # Отдельно сохраняем параметры преобразования.
    with open(
        os.path.join(
            MODEL_DIR,
            "model_config.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "selected_features": selected_features,
                "ridge_alpha": RIDGE_ALPHA,
                "feature_transform": "signed_log",
                "target_transform": "signed_log",
                "clip_predictions": True,
                "target_transformed_min": float(target_min),
                "target_transformed_max": float(target_max),
                "min_improvement": MIN_IMPROVEMENT
            },
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 65)
    print("ADD-DEL ЗАВЕРШЁН")
    print("=" * 65)

    print(f"\nВыбрано признаков: {len(selected_features)} / {len(FEATURES)}")

    print(f"\nФайлы сохранены в: {MODEL_DIR}")

    print("- add_del_model.joblib")
    print("- selected_features.csv")
    print("- add_del_history.csv")
    print("- feature_coefficients.csv")
    print("- test_metrics.csv")
    print("- model_config.json")


if __name__ == "__main__":
    main()

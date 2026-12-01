
import polars as pl
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from itertools import product

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

DATA_DIR = Path("data/splits")
OUTPUT_DIR = Path("models/elastic_net")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250", "line_2110",
    "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350",
    "line_2410", "line_1210"
]

TARGET = "revenue_target"

# ==========================================
# 2. ПРЕОБРАЗОВАНИЯ
# ==========================================

def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def inverse_signed_log(x):
    return np.sign(x) * np.expm1(np.abs(x))


# ==========================================
# 3. МЕТРИКИ
# ==========================================

def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }


# ==========================================
# 4. ЗАГРУЗКА ДАННЫХ
# ==========================================

print("Загрузка выборок...")

train = pl.read_parquet(DATA_DIR / "train.parquet")
val = pl.read_parquet(DATA_DIR / "validation.parquet")
test = pl.read_parquet(DATA_DIR / "test.parquet")

X_train = train.select(FEATURES).to_numpy()
y_train = train[TARGET].to_numpy()

X_val = val.select(FEATURES).to_numpy()
y_val = val[TARGET].to_numpy()

X_test = test.select(FEATURES).to_numpy()
y_test = test[TARGET].to_numpy()

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# ==========================================
# 5. ПРЕОБРАЗОВАНИЕ ПРИЗНАКОВ И TARGET
# ==========================================

print("\nПреобразование признаков...")

X_train = signed_log(X_train)
X_val = signed_log(X_val)
X_test = signed_log(X_test)

y_train_transformed = signed_log(y_train)
y_val_transformed = signed_log(y_val)

# ==========================================
# 6. ПОДБОР ГИПЕРПАРАМЕТРОВ
# ==========================================

alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
l1_ratios = [0.1, 0.5, 0.9]

results = []
best_mae = float("inf")
best_params = None

print("\n=== ПОДБОР ELASTIC NET ===")

combinations = list(product(alphas, l1_ratios))

for index, (alpha, l1_ratio) in enumerate(combinations, start=1):

    print(
        f"\nМодель {index}/{len(combinations)}: "
        f"alpha={alpha}, l1_ratio={l1_ratio}"
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("model", ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=10000,
            tol=0.0001
        ))
    ])

    pipeline.fit(X_train, y_train_transformed)

    val_pred_transformed = pipeline.predict(X_val)

    # Отбор параметров по MAE в преобразованном пространстве
    transformed_mae = mean_absolute_error(
        y_val_transformed,
        val_pred_transformed
    )

    val_pred = inverse_signed_log(val_pred_transformed)

    if not np.isfinite(val_pred).all():
        print("Некорректные прогнозы. Пропускаем.")
        continue

    original_metrics = calculate_metrics(y_val, val_pred)

    result = {
        "alpha": alpha,
        "l1_ratio": l1_ratio,
        "transformed_MAE": transformed_mae,
        **original_metrics
    }

    results.append(result)

    print(f"MAE (transformed): {transformed_mae:.6f}")
    print(f"MAE (original): {original_metrics['MAE']:.2f}")
    print(f"RMSE (original): {original_metrics['RMSE']:.2f}")
    print(f"R2 (original): {original_metrics['R2']:.6f}")

    if transformed_mae < best_mae:
        best_mae = transformed_mae
        best_params = {
            "alpha": alpha,
            "l1_ratio": l1_ratio
        }

if best_params is None:
    raise RuntimeError("Не удалось обучить ни одной модели.")

# ==========================================
# 7. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ПОДБОРА
# ==========================================

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("transformed_MAE")

results_df.to_csv(
    OUTPUT_DIR / "validation_results.csv",
    index=False
)

print("\n=== РЕЗУЛЬТАТЫ ПОДБОРА ===")
print(results_df.to_string(index=False))

print("\nЛучшие параметры:")
print(best_params)

# ==========================================
# 8. ФИНАЛЬНОЕ ОБУЧЕНИЕ
# ==========================================

print("\n=== ФИНАЛЬНОЕ ОБУЧЕНИЕ ===")

X_train_full = np.vstack([X_train, X_val])
y_train_full = np.concatenate([y_train, y_val])

y_train_full_transformed = signed_log(y_train_full)

final_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
    ("model", ElasticNet(
        alpha=best_params["alpha"],
        l1_ratio=best_params["l1_ratio"],
        max_iter=10000,
        tol=0.0001
    ))
])

final_pipeline.fit(
    X_train_full,
    y_train_full_transformed
)

# ==========================================
# 9. ОЦЕНКА НА TEST
# ==========================================

print("\n=== ОЦЕНКА НА TEST ===")

test_pred_transformed = final_pipeline.predict(X_test)

print(
    "Диапазон прогнозов до обратного преобразования:",
    test_pred_transformed.min(),
    test_pred_transformed.max()
)

# Ограничиваем прогнозы диапазоном target обучающей выборки.
# Это предотвращает экстремальную экстраполяцию.
target_min = y_train_full_transformed.min()
target_max = y_train_full_transformed.max()

test_pred_clipped = np.clip(
    test_pred_transformed,
    target_min,
    target_max
)

clipped_count = np.sum(
    test_pred_transformed != test_pred_clipped
)

print(f"Прогнозов ограничено: {clipped_count}")

test_pred = inverse_signed_log(test_pred_clipped)

test_metrics = calculate_metrics(y_test, test_pred)

print("\nМетрики на исходной шкале:")

for name, value in test_metrics.items():
    print(f"{name}: {value:.6f}")

# Дополнительная метрика в преобразованном пространстве
print(
    "\nMAE в преобразованном пространстве:",
    mean_absolute_error(
        signed_log(y_test),
        test_pred_clipped
    )
)

# ==========================================
# 10. БАЗОВАЯ МОДЕЛЬ ДЛЯ СРАВНЕНИЯ
# ==========================================

baseline_pred = np.full(
    len(y_test),
    np.median(y_train_full)
)

baseline_metrics = calculate_metrics(
    y_test,
    baseline_pred
)

print("\n=== BASELINE: ПРОГНОЗ МЕДИАНОЙ TRAIN ===")

for name, value in baseline_metrics.items():
    print(f"{name}: {value:.6f}")

# ==========================================
# 11. КОЭФФИЦИЕНТЫ
# ==========================================

model = final_pipeline.named_steps["model"]

coefficients = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": model.coef_
})

coefficients["abs_coefficient"] = (
    coefficients["coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "abs_coefficient",
    ascending=False
)

print("\n=== КОЭФФИЦИЕНТЫ ===")
print(coefficients.to_string(index=False))

print(
    "\nКоличество ненулевых коэффициентов:",
    np.count_nonzero(model.coef_)
)

coefficients.to_csv(
    OUTPUT_DIR / "feature_coefficients.csv",
    index=False
)

# ==========================================
# 12. СОХРАНЕНИЕ
# ==========================================

joblib.dump(
    final_pipeline,
    OUTPUT_DIR / "elastic_net_model.joblib"
)

pd.DataFrame([{
    **best_params,
    **test_metrics,
    "baseline_MAE": baseline_metrics["MAE"],
    "baseline_RMSE": baseline_metrics["RMSE"],
    "baseline_R2": baseline_metrics["R2"],
    "clipped_predictions": int(clipped_count)
}]).to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)

print("\n=== ELASTIC NET ЗАВЕРШЁН ===")

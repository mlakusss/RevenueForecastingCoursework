
import os
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd

from collections import Counter
from gplearn.genetic import SymbolicRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. НАСТРОЙКИ
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAIN_PATH = os.path.join(BASE_DIR, "data", "splits", "train.parquet")
VAL_PATH = os.path.join(BASE_DIR, "data", "splits", "validation.parquet")
TEST_PATH = os.path.join(BASE_DIR, "data", "splits", "test.parquet")

OUTPUT_DIR = os.path.join(BASE_DIR, "models", "gp_stability")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Повторные запуски с разными случайными состояниями
RANDOM_STATES = [42, 123, 2024, 7, 100]

# Фиксированный размер обучающей выборки
TRAIN_SAMPLE_SIZE = 50_000

# 15 признаков, без line_2110
FEATURES = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250",
    "line_2200", "line_1500", "line_1520",
    "line_2120", "line_2350",
    "line_2410", "line_1210"
]

BASELINE_FEATURE = "line_2110"
TARGET = "revenue_target"

# ============================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def inverse_signed_log(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -30, 30)
    return np.sign(x) * np.expm1(np.abs(x))


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }


def load_data(path, name):
    print(f"\nЗагрузка {name}...")

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    required = FEATURES + [TARGET, BASELINE_FEATURE]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    print(f"Размер: {df.shape}")
    return df


# ============================================================
# 3. ЗАГРУЗКА ДАННЫХ
# ============================================================

print("=" * 70)
print("ПРОВЕРКА УСТОЙЧИВОСТИ GENETIC PROGRAMMING")
print("=" * 70)

print(f"\nКоличество признаков: {len(FEATURES)}")
print(f"Исключённый признак: {BASELINE_FEATURE}")
print(f"Количество запусков: {len(RANDOM_STATES)}")
print(f"Случайные состояния: {RANDOM_STATES}")

train_df = load_data(TRAIN_PATH, "TRAIN")
val_df = load_data(VAL_PATH, "VALIDATION")
test_df = load_data(TEST_PATH, "TEST")

# ============================================================
# 4. ПОДГОТОВКА ДАННЫХ
# ============================================================

X_train_raw = train_df[FEATURES].replace(
    [np.inf, -np.inf], np.nan
).astype(np.float64)

X_val_raw = val_df[FEATURES].replace(
    [np.inf, -np.inf], np.nan
).astype(np.float64)

X_test_raw = test_df[FEATURES].replace(
    [np.inf, -np.inf], np.nan
).astype(np.float64)

y_train_raw = pd.to_numeric(
    train_df[TARGET], errors="coerce"
).to_numpy(dtype=np.float64)

y_val_raw = pd.to_numeric(
    val_df[TARGET], errors="coerce"
).to_numpy(dtype=np.float64)

y_test_raw = pd.to_numeric(
    test_df[TARGET], errors="coerce"
).to_numpy(dtype=np.float64)

train_mask = np.isfinite(y_train_raw)
val_mask = np.isfinite(y_val_raw)
test_mask = np.isfinite(y_test_raw)

X_train_raw = X_train_raw.loc[train_mask].reset_index(drop=True)
X_val_raw = X_val_raw.loc[val_mask].reset_index(drop=True)
X_test_raw = X_test_raw.loc[test_mask].reset_index(drop=True)

y_train_raw = y_train_raw[train_mask]
y_val_raw = y_val_raw[val_mask]
y_test_raw = y_test_raw[test_mask]

baseline_test = pd.to_numeric(
    test_df.loc[test_mask, BASELINE_FEATURE],
    errors="coerce"
).to_numpy(dtype=np.float64)

print("\nРазмеры выборок:")
print(f"Train:      {len(y_train_raw):,}")
print(f"Validation: {len(y_val_raw):,}")
print(f"Test:       {len(y_test_raw):,}")

# ============================================================
# 5. ИМПУТАЦИЯ И ПРЕОБРАЗОВАНИЕ
# ============================================================

print("\nПодготовка признаков...")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train_raw)
X_val = imputer.transform(X_val_raw)
X_test = imputer.transform(X_test_raw)

X_train = signed_log(X_train)
X_val = signed_log(X_val)
X_test = signed_log(X_test)

y_train = signed_log(y_train_raw)
y_val_transformed = signed_log(y_val_raw)

# ============================================================
# 6. ФИКСИРОВАННАЯ ОБУЧАЮЩАЯ ВЫБОРКА
# ============================================================

print("\nФормирование фиксированной выборки...")

# Одна и та же выборка используется во всех пяти запусках.
rng = np.random.default_rng(42)

sample_size = min(TRAIN_SAMPLE_SIZE, len(y_train))

sample_indices = rng.choice(
    len(y_train),
    size=sample_size,
    replace=False
)

X_gp = X_train[sample_indices]
y_gp = y_train[sample_indices]

print(f"Размер выборки: {len(y_gp):,}")
print(f"Количество признаков: {X_gp.shape[1]}")

# ============================================================
# 7. ПОВТОРНЫЕ ЗАПУСКИ GP
# ============================================================

results = []
models = {}

for run_number, random_state in enumerate(RANDOM_STATES, start=1):

    print("\n" + "=" * 70)
    print(f"ЗАПУСК {run_number}/{len(RANDOM_STATES)}")
    print(f"RANDOM_STATE = {random_state}")
    print("=" * 70)

    gp = SymbolicRegressor(
        population_size=1000,
        generations=15,
        tournament_size=20,

        stopping_criteria=0.01,

        const_range=(-1.0, 1.0),

        init_depth=(2, 6),
        init_method="half and half",

        function_set=[
            "add",
            "sub",
            "mul",
            "div",
            "sqrt",
            "log",
            "abs",
            "neg",
            "max",
            "min"
        ],

        metric="mean absolute error",
        parsimony_coefficient=0.001,

        p_crossover=0.70,
        p_subtree_mutation=0.10,
        p_hoist_mutation=0.05,
        p_point_mutation=0.10,

        max_samples=0.8,

        feature_names=FEATURES,

        warm_start=False,
        low_memory=True,

        n_jobs=-1,
        verbose=0,

        random_state=random_state
    )

    start_time = time.time()

    gp.fit(X_gp, y_gp)

    elapsed = time.time() - start_time

    # Найденная формула
    formula = str(gp._program)

    # Прогноз на validation
    val_pred_transformed = gp.predict(X_val)

    val_pred_transformed = np.clip(
        val_pred_transformed,
        np.min(y_train),
        np.max(y_train)
    )

    val_predictions = inverse_signed_log(
        val_pred_transformed
    )

    val_predictions = np.nan_to_num(
        val_predictions,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    metrics = calculate_metrics(
        y_val_raw,
        val_predictions
    )

    result = {
        "random_state": random_state,
        "formula": formula,
        "formula_length": int(gp._program.length_),
        "formula_depth": int(gp._program.depth_),
        "fitness": float(gp._program.fitness_),
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "training_time_seconds": elapsed
    }

    results.append(result)
    models[random_state] = gp

    print("\nНайденная формула:")
    print(formula)

    print("\nМетрики VALIDATION:")
    print(f"MAE:  {metrics['MAE']:,.4f}")
    print(f"RMSE: {metrics['RMSE']:,.4f}")
    print(f"R2:   {metrics['R2']:.6f}")

    print(f"\nДлина формулы: {gp._program.length_}")
    print(f"Глубина формулы: {gp._program.depth_}")
    print(f"Время обучения: {elapsed:.2f} сек.")

    # Промежуточное сохранение после каждого запуска
    pd.DataFrame(results).to_csv(
        os.path.join(OUTPUT_DIR, "stability_results.csv"),
        index=False,
        encoding="utf-8-sig"
    )

# ============================================================
# 8. СРАВНЕНИЕ ПОВТОРНЫХ ЗАПУСКОВ
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n" + "=" * 70)
print("СРАВНЕНИЕ ВСЕХ ЗАПУСКОВ НА VALIDATION")
print("=" * 70)

print(
    results_df[
        [
            "random_state",
            "MAE",
            "RMSE",
            "R2",
            "formula_length",
            "formula_depth",
            "training_time_seconds"
        ]
    ].to_string(index=False)
)

# ============================================================
# 9. АНАЛИЗ ПОВТОРЯЕМОСТИ ФОРМУЛ
# ============================================================

print("\n" + "=" * 70)
print("АНАЛИЗ ПОВТОРЯЕМОСТИ ФОРМУЛ")
print("=" * 70)

formula_counts = Counter(
    result["formula"] for result in results
)

for formula, count in formula_counts.most_common():
    print(f"\nПовторений: {count}/{len(results)}")
    print(formula)

best_result = results_df.iloc[0]
best_seed = int(best_result["random_state"])
best_model = models[best_seed]

print("\n" + "=" * 70)
print("ЛУЧШИЙ ЗАПУСК ПО VALIDATION MAE")
print("=" * 70)

print(f"Random state: {best_seed}")
print(f"Формула: {best_result['formula']}")
print(f"Validation MAE: {best_result['MAE']:,.4f}")

# ============================================================
# 10. ФИНАЛЬНАЯ ОЦЕНКА НА TEST
# ============================================================

# Тест используется только после выбора модели по validation.
print("\n" + "=" * 70)
print("ФИНАЛЬНАЯ ОЦЕНКА НА TEST")
print("=" * 70)

test_pred_transformed = best_model.predict(X_test)

test_pred_transformed = np.clip(
    test_pred_transformed,
    np.min(y_train),
    np.max(y_train)
)

test_predictions = inverse_signed_log(
    test_pred_transformed
)

test_predictions = np.nan_to_num(
    test_predictions,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

common_mask = (
    np.isfinite(y_test_raw)
    & np.isfinite(baseline_test)
)

y_test_common = y_test_raw[common_mask]
gp_pred_common = test_predictions[common_mask]
baseline_common = baseline_test[common_mask]

gp_metrics = calculate_metrics(
    y_test_common,
    gp_pred_common
)

baseline_metrics = calculate_metrics(
    y_test_common,
    baseline_common
)

comparison = pd.DataFrame([
    {
        "Model": "GP without line_2110",
        **gp_metrics
    },
    {
        "Model": "Previous year revenue",
        **baseline_metrics
    }
])

print("\nСРАВНЕНИЕ:")
print(comparison.to_string(index=False))

# ============================================================
# 11. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================

print("\nСохранение результатов...")

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "stability_results.csv"),
    index=False,
    encoding="utf-8-sig"
)

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "test_comparison.csv"),
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame({
    "y_true": y_test_common,
    "gp_prediction": gp_pred_common,
    "previous_year_revenue": baseline_common
}).to_parquet(
    os.path.join(OUTPUT_DIR, "test_predictions.parquet"),
    index=False
)

with open(
    os.path.join(OUTPUT_DIR, "all_formulas.txt"),
    "w",
    encoding="utf-8"
) as f:

    for result in results:
        f.write(
            f"RANDOM_STATE: {result['random_state']}\n"
        )
        f.write(f"FORMULA: {result['formula']}\n")
        f.write(f"MAE: {result['MAE']}\n")
        f.write(f"RMSE: {result['RMSE']}\n")
        f.write(f"R2: {result['R2']}\n")
        f.write("-" * 60 + "\n")

joblib.dump(
    {
        "model": best_model,
        "imputer": imputer,
        "features": FEATURES,
        "target": TARGET,
        "excluded_feature": BASELINE_FEATURE,
        "random_state": best_seed,
        "transformation": "signed_log"
    },
    os.path.join(OUTPUT_DIR, "best_gp_model.joblib")
)

summary = {
    "algorithm": "Genetic Programming",
    "library": "gplearn",
    "number_of_runs": len(RANDOM_STATES),
    "random_states": RANDOM_STATES,
    "training_sample_size": sample_size,
    "features": FEATURES,
    "excluded_feature": BASELINE_FEATURE,
    "best_random_state": best_seed,
    "best_formula": str(best_result["formula"]),
    "formula_frequency": {
        formula: count
        for formula, count in formula_counts.items()
    },
    "validation_mae_mean": float(results_df["MAE"].mean()),
    "validation_mae_std": float(results_df["MAE"].std()),
    "validation_rmse_mean": float(results_df["RMSE"].mean()),
    "validation_r2_mean": float(results_df["R2"].mean()),
    "best_test_metrics": gp_metrics,
    "baseline_test_metrics": baseline_metrics
}

with open(
    os.path.join(OUTPUT_DIR, "stability_summary.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, ensure_ascii=False, indent=4)

print("\n" + "=" * 70)
print("ПРОВЕРКА УСТОЙЧИВОСТИ ЗАВЕРШЕНА")
print("=" * 70)

print(f"\nЛучший random_state: {best_seed}")
print(f"Лучшая формула: {best_result['formula']}")

print(
    f"Средний Validation MAE: "
    f"{results_df['MAE'].mean():,.4f}"
)

print(
    f"Стандартное отклонение MAE: "
    f"{results_df['MAE'].std():,.4f}"
)

print(f"\nРезультаты сохранены в: {OUTPUT_DIR}")

print("\nСозданные файлы:")
print("- stability_results.csv")
print("- test_comparison.csv")
print("- test_predictions.parquet")
print("- all_formulas.txt")
print("- best_gp_model.joblib")
print("- stability_summary.json")


import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from gplearn.genetic import SymbolicRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ============================================================
# НАСТРОЙКИ
# ============================================================

RANDOM_STATE = 42
TRAIN_SAMPLE_SIZE = 50_000

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAIN_PATH = os.path.join(BASE_DIR, "data", "splits", "train.parquet")
VAL_PATH = os.path.join(BASE_DIR, "data", "splits", "validation.parquet")
TEST_PATH = os.path.join(BASE_DIR, "data", "splits", "test.parquet")

OUTPUT_DIR = os.path.join(
    BASE_DIR, "models", "gp_without_line2110"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 16 признаков. line_2110 намеренно исключён.
FEATURES = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250",
    "line_2200", "line_1500", "line_1520",
    "line_2120", "line_2350",
    "line_2410", "line_1210"
]

# Сохраняем предыдущую выручку отдельно:
# она нужна только для сравнения с baseline.
BASELINE_FEATURE = "line_2110"

TARGET = "revenue_target"

# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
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
    print(f"\nЗагрузка {name}: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")

    df = pd.read_parquet(path)

    required = FEATURES + [TARGET, BASELINE_FEATURE]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    print(f"Размер: {df.shape}")
    return df


def prepare_features(df):
    X = df[FEATURES].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.astype(np.float64)


def prepare_target(df):
    return pd.to_numeric(
        df[TARGET], errors="coerce"
    ).to_numpy(dtype=np.float64)


# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================

print("=" * 65)
print("GP: СИМВОЛЬНАЯ РЕГРЕССИЯ БЕЗ line_2110")
print("=" * 65)

print("\nИспользуемые признаки:")
for feature in FEATURES:
    print("-", feature)

print(f"\nКоличество признаков: {len(FEATURES)}")
print(f"Исключённый признак: {BASELINE_FEATURE}")

train_df = load_data(TRAIN_PATH, "TRAIN")
val_df = load_data(VAL_PATH, "VALIDATION")
test_df = load_data(TEST_PATH, "TEST")

X_train_raw = prepare_features(train_df)
X_val_raw = prepare_features(val_df)
X_test_raw = prepare_features(test_df)

y_train_raw = prepare_target(train_df)
y_val_raw = prepare_target(val_df)
y_test_raw = prepare_target(test_df)

# ============================================================
# ОЧИСТКА ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
# ============================================================

train_mask = np.isfinite(y_train_raw)
val_mask = np.isfinite(y_val_raw)
test_mask = np.isfinite(y_test_raw)

X_train_raw = X_train_raw.loc[train_mask].reset_index(drop=True)
y_train_raw = y_train_raw[train_mask]

X_val_raw = X_val_raw.loc[val_mask].reset_index(drop=True)
y_val_raw = y_val_raw[val_mask]

X_test_raw = X_test_raw.loc[test_mask].reset_index(drop=True)
y_test_raw = y_test_raw[test_mask]

# Сохраняем line_2110 для baseline.
baseline_test = pd.to_numeric(
    test_df.loc[test_mask, BASELINE_FEATURE],
    errors="coerce"
).to_numpy(dtype=np.float64)

print("\nРазмеры после очистки:")
print(f"Train:      {len(y_train_raw):,}")
print(f"Validation: {len(y_val_raw):,}")
print(f"Test:       {len(y_test_raw):,}")

# ============================================================
# ИМПУТАЦИЯ И ПРЕОБРАЗОВАНИЕ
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
y_val = signed_log(y_val_raw)

# ============================================================
# ФОРМИРОВАНИЕ ОБУЧАЮЩЕЙ ВЫБОРКИ
# ============================================================

print("\nФормирование обучающей выборки GP...")

rng = np.random.default_rng(RANDOM_STATE)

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
# НАСТРОЙКА GENETIC PROGRAMMING
# ============================================================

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
    verbose=1,

    random_state=RANDOM_STATE
)

# ============================================================
# ОБУЧЕНИЕ
# ============================================================

print("\n" + "=" * 65)
print("ОБУЧЕНИЕ GENETIC PROGRAMMING")
print("=" * 65)

gp.fit(X_gp, y_gp)

print("\nОбучение завершено!")

# ============================================================
# ЛУЧШАЯ ФОРМУЛА
# ============================================================

best_program = str(gp._program)

print("\n" + "=" * 65)
print("ЛУЧШАЯ НАЙДЕННАЯ ФОРМУЛА")
print("=" * 65)

print(best_program)

print("\nДлина формулы:", gp._program.length_)
print("Глубина формулы:", gp._program.depth_)

# ============================================================
# ПРОГНОЗИРОВАНИЕ
# ============================================================

print("\nВычисление прогнозов...")

val_pred_transformed = gp.predict(X_val)
test_pred_transformed = gp.predict(X_test)

# Ограничение преобразованного прогноза
y_min = np.min(y_train)
y_max = np.max(y_train)

val_pred_transformed = np.clip(
    val_pred_transformed, y_min, y_max
)

test_pred_transformed = np.clip(
    test_pred_transformed, y_min, y_max
)

val_predictions = inverse_signed_log(val_pred_transformed)
test_predictions = inverse_signed_log(test_pred_transformed)

val_predictions = np.nan_to_num(
    val_predictions, nan=0.0, posinf=0.0, neginf=0.0
)

test_predictions = np.nan_to_num(
    test_predictions, nan=0.0, posinf=0.0, neginf=0.0
)

# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("РЕЗУЛЬТАТЫ НА VALIDATION")
print("=" * 65)

val_metrics = calculate_metrics(
    y_val_raw, val_predictions
)

for metric, value in val_metrics.items():
    print(f"{metric}: {value:,.6f}")

# ============================================================
# TEST И СРАВНЕНИЕ
# ============================================================

print("\n" + "=" * 65)
print("РЕЗУЛЬТАТЫ НА TEST")
print("=" * 65)

# Общая выборка: конечная целевая переменная
# и конечная выручка прошлого года.
common_mask = (
    np.isfinite(y_test_raw)
    & np.isfinite(baseline_test)
)

y_test_common = y_test_raw[common_mask]
gp_pred_common = test_predictions[common_mask]
previous_revenue = baseline_test[common_mask]

gp_metrics = calculate_metrics(
    y_test_common, gp_pred_common
)

baseline_metrics = calculate_metrics(
    y_test_common, previous_revenue
)

median_prediction = np.full(
    len(y_test_common),
    np.median(y_train_raw)
)

median_metrics = calculate_metrics(
    y_test_common, median_prediction
)

comparison = pd.DataFrame([
    {"Model": "GP without line_2110", **gp_metrics},
    {"Model": "Previous year revenue", **baseline_metrics},
    {"Model": "Median baseline", **median_metrics}
])

comparison = comparison.sort_values("MAE")

print("\nСРАВНЕНИЕ МОДЕЛЕЙ:")
print(comparison.to_string(index=False))

# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================

print("\nСохранение результатов...")

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "gp_comparison.csv"),
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame({
    "y_true": y_test_common,
    "gp_prediction": gp_pred_common,
    "previous_year_revenue": previous_revenue
}).to_parquet(
    os.path.join(OUTPUT_DIR, "gp_predictions.parquet"),
    index=False
)

with open(
    os.path.join(OUTPUT_DIR, "best_formula.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(best_program)

joblib.dump(
    {
        "model": gp,
        "imputer": imputer,
        "features": FEATURES,
        "target": TARGET,
        "transformation": "signed_log",
        "random_state": RANDOM_STATE
    },
    os.path.join(OUTPUT_DIR, "gp_model.joblib")
)

config = {
    "algorithm": "Genetic Programming",
    "library": "gplearn",
    "population_size": 1000,
    "generations": 15,
    "training_sample_size": sample_size,
    "features": FEATURES,
    "excluded_feature": BASELINE_FEATURE,
    "target": TARGET,
    "formula": best_program,
    "formula_length": int(gp._program.length_),
    "formula_depth": int(gp._program.depth_),
    "validation_metrics": val_metrics,
    "test_metrics": gp_metrics,
    "baseline_metrics": baseline_metrics
}

with open(
    os.path.join(OUTPUT_DIR, "gp_config.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, ensure_ascii=False, indent=4)

print("\n" + "=" * 65)
print("GP БЕЗ line_2110 УСПЕШНО ЗАВЕРШЁН")
print("=" * 65)

print(f"Результаты сохранены: {OUTPUT_DIR}")

print("\nСозданные файлы:")
print("- gp_model.joblib")
print("- gp_comparison.csv")
print("- gp_predictions.parquet")
print("- best_formula.txt")
print("- gp_config.json")

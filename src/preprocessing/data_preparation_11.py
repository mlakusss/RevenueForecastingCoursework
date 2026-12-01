
import polars as pl
import numpy as np
from pathlib import Path

# Настройки
DATA_PATH = "data/processed/prepared_dataset.parquet"
OUTPUT_DIR = Path("data/splits")
RANDOM_STATE = 42

FEATURES = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250", "line_2110",
    "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350",
    "line_2410", "line_1210"
]

TARGET = "revenue_target"

# 1. Загрузка и проверка
print("Загрузка датасета...")
df = pl.read_parquet(DATA_PATH)

print(f"Исходный размер: {df.shape}")
print("Столбцы:", df.columns)

required = ["inn"] + FEATURES + [TARGET]
missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(f"Отсутствуют столбцы: {missing_columns}")

# filed не используем: после фильтрации он константный
df = df.select(required)

# 2. Проверка целевой переменной
print("\n=== ПРОВЕРКА TARGET ===")

invalid_target = df.filter(
    pl.col(TARGET).is_null() |
    ~pl.col(TARGET).is_finite()
).height

print(f"Некорректных значений target: {invalid_target}")

if invalid_target > 0:
    df = df.filter(
        pl.col(TARGET).is_not_null() &
        pl.col(TARGET).is_finite()
    )

# 3. Обработка бесконечностей в признаках
# Пропуски пока не заполняем — это будет делаться
# отдельно на обучающей выборке, чтобы избежать утечки данных.
for col in FEATURES:
    df = df.with_columns(
        pl.when(pl.col(col).is_finite())
        .then(pl.col(col))
        .otherwise(None)
        .alias(col)
    )

print(f"\nРазмер после проверки: {df.shape}")

# 4. Случайное разделение 70 / 15 / 15
print("\n=== РАЗДЕЛЕНИЕ ВЫБОРКИ ===")

n = df.height
rng = np.random.default_rng(RANDOM_STATE)
indices = rng.permutation(n)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

split_labels = np.empty(n, dtype="U5")
split_labels[indices[:train_end]] = "train"
split_labels[indices[train_end:val_end]] = "val"
split_labels[indices[val_end:]] = "test"

df = df.with_columns(
    pl.Series("_split", split_labels)
)

train = df.filter(pl.col("_split") == "train").drop("_split")
val = df.filter(pl.col("_split") == "val").drop("_split")
test = df.filter(pl.col("_split") == "test").drop("_split")

print(f"Train: {train.shape}")
print(f"Validation: {val.shape}")
print(f"Test: {test.shape}")

# 5. Сравнение распределения целевой переменной
print("\n=== РАСПРЕДЕЛЕНИЕ TARGET ПО ВЫБОРКАМ ===")

for name, part in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    stats = part.select([
        pl.col(TARGET).mean().alias("Mean"),
        pl.col(TARGET).median().alias("Median"),
        pl.col(TARGET).quantile(0.95).alias("Q95"),
        pl.col(TARGET).quantile(0.99).alias("Q99"),
        pl.col(TARGET).min().alias("Min"),
        pl.col(TARGET).max().alias("Max"),
    ])

    print(f"\n{name}:")
    print(stats)

# 6. Количество пропусков в признаках
print("\n=== ПРОПУСКИ В ПРИЗНАКАХ ===")

missing_stats = pl.DataFrame({
    "feature": FEATURES,
    "missing_count": [
        train[col].null_count() for col in FEATURES
    ],
    "missing_percent": [
        train[col].null_count() / train.height * 100
        for col in FEATURES
    ]
})

print(missing_stats)
missing_stats.write_csv("split_missing_values.csv")

# 7. Сохранение
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train.write_parquet(OUTPUT_DIR / "train.parquet")
val.write_parquet(OUTPUT_DIR / "validation.parquet")
test.write_parquet(OUTPUT_DIR / "test.parquet")

print("\n=== СОХРАНЕНИЕ ЗАВЕРШЕНО ===")
print(f"Файлы находятся в: {OUTPUT_DIR}")
print("- train.parquet")
print("- validation.parquet")
print("- test.parquet")
print("- split_missing_values.csv")

print("\nПодготовка данных завершена!")

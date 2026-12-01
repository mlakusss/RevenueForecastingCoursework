
import polars as pl

PATH_2024 = "hf://datasets/irlspbru/RFSD/RFSD/year=2024/*.parquet"
PATH_2025 = "hf://datasets/irlspbru/RFSD/RFSD/year=2025/*.parquet"

# Загружаем только необходимые поля
df24 = pl.read_parquet(PATH_2024)
df25 = pl.read_parquet(PATH_2025)

# Находим общие финансовые показатели
financial_cols = [
    c for c in df24.columns
    if c.startswith("line_") and c in df25.columns
]

# Формируем выборку компаний за 2024 год
features = df24.filter(
    pl.col("inn").is_not_null() &
    (pl.col("filed") == 1)
).select(["inn"] + financial_cols)

# Формируем целевые значения за 2025 год
targets = df25.filter(
    pl.col("inn").is_not_null() &
    (pl.col("filed") == 1) &
    pl.col("line_2110").is_not_null()
).select(
    "inn",
    pl.col("line_2110").alias("revenue_target")
)

# Объединяем по ИНН
dataset = features.join(
    targets,
    on="inn",
    how="inner"
)

print("Размер объединённой выборки:", dataset.shape)

# Анализируем заполненность признаков
total = dataset.height

stats = dataset.select([
    pl.col(c).count().alias(c)
    for c in financial_cols
]).transpose(
    include_header=True,
    header_name="Показатель",
    column_names=["Заполнено"]
)

stats = stats.with_columns(
    (pl.col("Заполнено") / total * 100)
    .round(2)
    .alias("Заполненность_%")
)

stats = stats.sort(
    "Заполненность_%",
    descending=True
)

print("\n=== ЗАПОЛНЕННОСТЬ ПРИЗНАКОВ В СОПОСТАВЛЕННОЙ ВЫБОРКЕ ===")
print(stats)

# Отдельно анализируем целевую переменную
print("\n=== ЦЕЛЕВАЯ ПЕРЕМЕННАЯ: ВЫРУЧКА ЗА 2025 ГОД ===")

print(
    dataset.select([
        pl.col("revenue_target").count().alias("Заполнено"),
        pl.col("revenue_target").null_count().alias("Пропусков"),
        pl.col("revenue_target").min().alias("Минимум"),
        pl.col("revenue_target").median().alias("Медиана"),
        pl.col("revenue_target").max().alias("Максимум")
    ])
)

stats.write_csv("financial_features_matched.csv")
print("\nРезультат сохранён в financial_features_matched.csv")


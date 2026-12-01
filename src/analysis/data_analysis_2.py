
import polars as pl

PATH = "hf://datasets/irlspbru/RFSD/RFSD/year=2025/*.parquet"

print("Загрузка данных...")
df = pl.read_parquet(PATH)

# 1. Анализ выручки в зависимости от filed
print("\n=== ВЫРУЧКА В ЗАВИСИМОСТИ ОТ FILED ===")

filed_analysis = (
    df.group_by("filed")
    .agg([
        pl.len().alias("Всего записей"),
        pl.col("line_2110").count().alias("Выручка заполнена"),
        pl.col("line_2110").is_null().sum().alias("Выручка пропущена"),
        (pl.col("line_2110") == 0).sum().alias("Нулевая выручка"),
        (pl.col("line_2110") < 0).sum().alias("Отрицательная выручка"),
        pl.col("line_2110").median().alias("Медиана выручки")
    ])
    .sort("filed")
)

print(filed_analysis)

# 2. Распределение целевой переменной
print("\n=== РАСПРЕДЕЛЕНИЕ ВЫРУЧКИ ===")

revenue_analysis = df.select([
    pl.len().alias("Всего записей"),
    pl.col("line_2110").is_null().sum().alias("Пропуски"),
    (pl.col("line_2110") == 0).sum().alias("Нули"),
    (pl.col("line_2110") < 0).sum().alias("Отрицательные значения"),
    (pl.col("line_2110") > 0).sum().alias("Положительные значения"),
    pl.col("line_2110").quantile(0.90).alias("90-й процентиль"),
    pl.col("line_2110").quantile(0.95).alias("95-й процентиль"),
    pl.col("line_2110").quantile(0.99).alias("99-й процентиль"),
    pl.col("line_2110").quantile(0.999).alias("99.9-й процентиль")
])

print(revenue_analysis)

# 3. Проверка выбросов
print("\n=== АНАЛИЗ ПРИЗНАКА OUTLIER ===")

outlier_analysis = (
    df.group_by("outlier")
    .agg([
        pl.len().alias("Количество"),
        pl.col("line_2110").count().alias("Заполненная выручка"),
        pl.col("line_2110").median().alias("Медиана выручки"),
        pl.col("line_2110").mean().alias("Средняя выручка"),
        pl.col("line_2110").max().alias("Максимальная выручка")
    ])
    .sort("outlier")
)

print(outlier_analysis)

# 4. Проверка пропущенных ИНН
print("\n=== ПРОВЕРКА ИНН ===")

print("Пропущенные ИНН:", df["inn"].null_count())
print("Уникальные ИНН:", df["inn"].n_unique())

print("\nАнализ завершён.")

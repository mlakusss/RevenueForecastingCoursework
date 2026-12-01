
import polars as pl

PATH = "hf://datasets/irlspbru/RFSD/RFSD/year=2025/*.parquet"

print("Загрузка данных...")
df = pl.read_parquet(PATH)

# Полезные столбцы для исследования
columns = [
    "inn",
    "line_2110",
    "filed",
    "financial",
    "simplified",
    "okved",
    "okved_section",
    "age",
    "region",
    "outlier"
]

# 1. Отрицательная выручка
print("\n=== ОТРИЦАТЕЛЬНАЯ ВЫРУЧКА ===")

negative = (
    df.filter(pl.col("line_2110") < 0)
    .select(columns)
    .sort("line_2110")
)

print("Количество:", negative.height)
print(negative)

# 2. Записи с outlier = 1
print("\n=== ВСЕ ВЫБРОСЫ ===")

outliers = (
    df.filter(pl.col("outlier") == 1)
    .select(columns)
    .sort("line_2110", descending=True)
)

print("Количество:", outliers.height)
print(outliers)

# 3. Проверка нулевой выручки
print("\n=== НУЛЕВАЯ ВЫРУЧКА ===")

zero_revenue = (
    df.filter(pl.col("line_2110") == 0)
    .group_by("filed")
    .agg([
        pl.len().alias("Количество"),
        pl.col("inn").null_count().alias("Пропущенные ИНН")
    ])
    .sort("filed")
)

print(zero_revenue)

# 4. Проверка пропущенного ИНН
print("\n=== ЗАПИСЬ БЕЗ ИНН ===")

print(
    df.filter(pl.col("inn").is_null())
    .select(columns)
)

# 5. Количество компаний по отраслям
print("\n=== КРУПНЕЙШИЕ ОТРАСЛИ ПО КОЛИЧЕСТВУ ЗАПИСЕЙ ===")

print(
    df.group_by("okved_section")
    .len()
    .sort("len", descending=True)
    .head(20)
)

print("\nАнализ завершён.")

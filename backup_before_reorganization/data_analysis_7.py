
import polars as pl
from itertools import combinations

PATH_2024 = r"data/rfsd/RFSD/year=2024/*.parquet"
PATH_2025 = r"data/rfsd/RFSD/year=2025/*.parquet"

# 17 предварительно отобранных признаков
features_list = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250", "line_2110",
    "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350",
    "line_2410", "line_1210"
]

print("Загрузка данных за 2024 год...")

features = (
    pl.scan_parquet(PATH_2024)
    .select(["inn", "filed"] + features_list)
    .filter(
        pl.col("inn").is_not_null() &
        (pl.col("filed") == 1)
    )
    .collect()
)

print("Загрузка целевой переменной за 2025 год...")

targets = (
    pl.scan_parquet(PATH_2025)
    .select(["inn", "filed", "line_2110"])
    .filter(
        pl.col("inn").is_not_null() &
        (pl.col("filed") == 1) &
        pl.col("line_2110").is_not_null()
    )
    .select(
        "inn",
        pl.col("line_2110").alias("revenue_target")
    )
    .collect()
)

# Объединение
dataset = features.join(targets, on="inn", how="inner")

print("\nРазмер выборки:", dataset.shape)

# 1. Анализ нулевых, отрицательных и положительных значений

print("\n=== АНАЛИЗ ЗНАЧЕНИЙ ===")

columns_to_check = features_list + ["revenue_target"]

value_stats = []

for col in columns_to_check:
    result = dataset.select([
        pl.col(col).count().alias("Заполнено"),
        (pl.col(col) == 0).sum().alias("Нулевые"),
        (pl.col(col) < 0).sum().alias("Отрицательные"),
        (pl.col(col) > 0).sum().alias("Положительные")
    ])

    value_stats.append({
        "Показатель": col,
        **result.row(0, named=True)
    })

value_stats = pl.DataFrame(value_stats)
print(value_stats)

value_stats.write_csv("feature_values_analysis.csv")

# 2. Проверка корреляций между признаками

print("\n=== КОРРЕЛЯЦИОННЫЙ АНАЛИЗ ===")

correlations = []

for col1, col2 in combinations(features_list, 2):

    pair = dataset.select([col1, col2]).drop_nulls()

    if pair.height < 2:
        continue

    corr = pair.select(
        pl.corr(col1, col2)
    ).item()

    if corr is not None:
        correlations.append({
            "Показатель_1": col1,
            "Показатель_2": col2,
            "Корреляция": round(corr, 4),
            "Количество_наблюдений": pair.height
        })

corr_df = pl.DataFrame(correlations).sort(
    "Корреляция",
    descending=True
)

print("\n=== СИЛЬНЫЕ ПОЛОЖИТЕЛЬНЫЕ КОРРЕЛЯЦИИ ===")
print(
    corr_df.filter(
        pl.col("Корреляция") >= 0.90
    )
)

print("\n=== СИЛЬНЫЕ ОТРИЦАТЕЛЬНЫЕ КОРРЕЛЯЦИИ ===")
print(
    corr_df.filter(
        pl.col("Корреляция") <= -0.90
    )
)

corr_df.write_csv("feature_correlations.csv")

# 3. Проверка равенства активов и пассивов

print("\n=== ПРОВЕРКА LINE_1600 И LINE_1700 ===")

print(
    dataset.select([
        (pl.col("line_1600") == pl.col("line_1700"))
        .sum()
        .alias("Совпадающие значения"),

        (pl.col("line_1600") != pl.col("line_1700"))
        .sum()
        .alias("Различающиеся значения")
    ])
)

print("\nАнализ завершён.")
print("Созданы файлы:")
print("feature_values_analysis.csv")
print("feature_correlations.csv")

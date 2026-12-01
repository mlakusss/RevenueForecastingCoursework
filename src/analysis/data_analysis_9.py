
import polars as pl

DATA_PATH = "data/processed/prepared_dataset.parquet"

features_list = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250", "line_2110",
    "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350",
    "line_2410", "line_1210"
]

print("Загрузка подготовленного датасета...")
df = pl.read_parquet(DATA_PATH)

print("Размер:", df.shape)

# 1. Подробное исследование целевой переменной

print("\n=== 1. РАСПРЕДЕЛЕНИЕ ВЫРУЧКИ ===")

target = df["revenue_target"]

target_distribution = pl.DataFrame({
    "Категория": ["Отрицательная", "Нулевая", "Положительная"],
    "Количество": [
        (target < 0).sum(),
        (target == 0).sum(),
        (target > 0).sum()
    ]
}).with_columns(
    (pl.col("Количество") / df.height * 100)
    .round(3)
    .alias("Доля_%")
)

print(target_distribution)
target_distribution.write_csv("target_distribution.csv")

# Полная статистика без сокращения вывода
stats = df.select([
    pl.col("revenue_target").mean().alias("Среднее"),
    pl.col("revenue_target").median().alias("Медиана"),
    pl.col("revenue_target").std().alias("Стандартное_отклонение"),
    pl.col("revenue_target").min().alias("Минимум"),
    pl.col("revenue_target").max().alias("Максимум"),
    pl.col("revenue_target").skew().alias("Асимметрия"),

    pl.col("revenue_target").quantile(0.01).alias("Q01"),
    pl.col("revenue_target").quantile(0.05).alias("Q05"),
    pl.col("revenue_target").quantile(0.10).alias("Q10"),
    pl.col("revenue_target").quantile(0.25).alias("Q25"),
    pl.col("revenue_target").quantile(0.50).alias("Q50"),
    pl.col("revenue_target").quantile(0.75).alias("Q75"),
    pl.col("revenue_target").quantile(0.90).alias("Q90"),
    pl.col("revenue_target").quantile(0.95).alias("Q95"),
    pl.col("revenue_target").quantile(0.99).alias("Q99"),
    pl.col("revenue_target").quantile(0.999).alias("Q999")
])

print(stats)
stats.write_csv("target_distribution_stats.csv")

for name, value in stats.row(0, named=True).items():
    print(f"{name}: {value}")

stats.write_csv("target_distribution_stats.csv")

# 2. Анализ нулевых и отрицательных значений признаков

print("\n=== 2. АНАЛИЗ ПРИЗНАКОВ ===")

feature_stats = []

for col in features_list:
    feature_stats.append({
        "Признак": col,
        "Пропуски": df[col].null_count(),
        "Нулевые": (df[col] == 0).sum(),
        "Отрицательные": (df[col] < 0).sum(),
        "Положительные": (df[col] > 0).sum()
    })

feature_stats = pl.DataFrame(feature_stats)

print(feature_stats)
feature_stats.write_csv("feature_detailed_stats.csv")

# 3. Сравнение корреляций Пирсона и Спирмена

print("\n=== 3. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ ===")

correlations = []

for col in features_list:

    pair = df.select([
        col,
        "revenue_target"
    ]).drop_nulls()

    if pair.height < 2:
        continue

    result = pair.select([
        pl.corr(
            col,
            "revenue_target",
            method="pearson"
        ).alias("Pearson"),

        pl.corr(
            col,
            "revenue_target",
            method="spearman"
        ).alias("Spearman")
    ])

    correlations.append({
        "Признак": col,
        "Pearson": result["Pearson"].item(),
        "Spearman": result["Spearman"].item(),
        "Наблюдений": pair.height
    })

corr_df = (
    pl.DataFrame(correlations)
    .with_columns(
        pl.col("Pearson").round(5),
        pl.col("Spearman").round(5)
    )
    .sort(
        pl.col("Pearson").abs(),
        descending=True
    )
)

print(corr_df)
corr_df.write_csv("pearson_spearman_comparison.csv")

# 4. Проверка равенства активов и пассивов

print("\n=== 4. LINE_1600 И LINE_1700 ===")

balance = df.select([
    (pl.col("line_1600") == pl.col("line_1700"))
    .sum().alias("Совпадений"),

    (pl.col("line_1600") != pl.col("line_1700"))
    .sum().alias("Различий"),

    (pl.col("line_1600") - pl.col("line_1700"))
    .abs().max().alias("Максимальное_отклонение"),

    (pl.col("line_1600") - pl.col("line_1700"))
    .abs().median().alias("Медианное_отклонение")
])

print(balance)
balance.write_csv("balance_comparison.csv")

print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
print("Созданы файлы:")
print("- target_distribution.csv")
print("- target_distribution_stats.csv")
print("- feature_detailed_stats.csv")
print("- pearson_spearman_comparison.csv")
print("- balance_comparison.csv")

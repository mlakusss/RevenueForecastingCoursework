
import polars as pl

PATH = "data/processed/prepared_dataset.parquet"

print("Загрузка датасета...")
df = pl.read_parquet(PATH)

print(f"Размер датасета: {df.shape}")

target = "revenue_target"

# 1. Квантили целевой переменной
print("\n=== 1. КВАНТИЛИ ВЫРУЧКИ ===")

quantiles = df.select([
    pl.col(target).quantile(0.50).alias("Q50"),
    pl.col(target).quantile(0.75).alias("Q75"),
    pl.col(target).quantile(0.90).alias("Q90"),
    pl.col(target).quantile(0.95).alias("Q95"),
    pl.col(target).quantile(0.99).alias("Q99"),
    pl.col(target).quantile(0.995).alias("Q995"),
    pl.col(target).quantile(0.999).alias("Q999"),
])

print(quantiles)

# 2. Границы выбросов по правилу IQR
print("\n=== 2. АНАЛИЗ ВЫБРОСОВ IQR ===")

q1 = df[target].quantile(0.25)
q3 = df[target].quantile(0.75)

iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

print(f"Q1: {q1}")
print(f"Q3: {q3}")
print(f"IQR: {iqr}")
print(f"Нижняя граница: {lower_bound}")
print(f"Верхняя граница: {upper_bound}")

outliers = df.filter(
    (pl.col(target) < lower_bound) |
    (pl.col(target) > upper_bound)
)

print(f"\nКоличество выбросов: {outliers.height}")
print(f"Доля выбросов: {outliers.height / df.height * 100:.3f}%")

# 3. Отдельно исследуем отрицательные значения
print("\n=== 3. ОТРИЦАТЕЛЬНАЯ ВЫРУЧКА ===")

negative = df.filter(pl.col(target) < 0)

print(f"Количество: {negative.height}")

if negative.height > 0:
    print(
        negative.select([
            pl.col(target).min().alias("Минимум"),
            pl.col(target).max().alias("Максимум"),
            pl.col(target).mean().alias("Среднее"),
        ])
    )

# 4. Двадцать организаций с наибольшей выручкой
print("\n=== 4. ТОП-20 ПО ВЫРУЧКЕ ===")

columns = [
    "inn",
    "revenue_target",
    "line_2110",
    "line_1600",
    "line_1700",
    "line_1500",
]

top = df.sort(target, descending=True).select(columns).head(20)

print(top)
top.write_csv("top_20_revenue.csv")

# 5. Организации с отрицательной выручкой
print("\n=== 5. ОРГАНИЗАЦИИ С ОТРИЦАТЕЛЬНОЙ ВЫРУЧКОЙ ===")

if negative.height > 0:
    negative.select(columns).write_csv("negative_revenue.csv")
    print("Данные сохранены в negative_revenue.csv")

# 6. Сохранение организаций, попавших в границы IQR
print("\n=== 6. СОХРАНЕНИЕ ВЫБРОСОВ ===")

outliers.sort(target, descending=True).head(100).select(columns).write_csv(
    "top_100_outliers.csv"
)

print("Сохранены:")
print("- top_20_revenue.csv")
print("- negative_revenue.csv")
print("- top_100_outliers.csv")

print("\nАНАЛИЗ ЗАВЕРШЁН")

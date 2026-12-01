
import polars as pl

PATH_2024 = r"data/rfsd/RFSD/year=2024/*.parquet"
PATH_2025 = r"data/rfsd/RFSD/year=2025/*.parquet"

features_list = [
    "line_1600", "line_1700", "line_1200",
    "line_2500", "line_2400", "line_2300",
    "line_1300", "line_1250", "line_2110",
    "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350",
    "line_2410", "line_1210"
]

print("Загрузка данных...")

# 1. Загружаем признаки за 2024 год
features = (
    pl.scan_parquet(PATH_2024)
    .select(["inn", "filed"] + features_list)
    .filter(
        pl.col("inn").is_not_null() &
        (pl.col("filed") == 1)
    )
    .collect()
)

# 2. Загружаем целевую переменную за 2025 год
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

print("\n=== 1. ПРОВЕРКА УНИКАЛЬНОСТИ ИНН ===")

# Проверяем повторения в 2024 году
features_keys = (
    features.group_by("inn")
    .agg(
        pl.len().alias("Количество_записей"),
        *[
            pl.col(c).drop_nulls().n_unique().alias(c + "_unique")
            for c in features_list
        ]
    )
)

features_duplicates = features_keys.filter(
    pl.col("Количество_записей") > 1
)

conflicting_features = features_duplicates.filter(
    pl.any_horizontal([
        pl.col(c + "_unique") > 1
        for c in features_list
    ])
)

# Проверяем повторения в 2025 году
targets_keys = (
    targets.group_by("inn")
    .agg(
        pl.len().alias("Количество_записей"),
        pl.col("revenue_target").n_unique().alias("Уникальных_значений")
    )
)

targets_duplicates = targets_keys.filter(
    pl.col("Количество_записей") > 1
)

conflicting_targets = targets_duplicates.filter(
    pl.col("Уникальных_значений") > 1
)

print("2024 год:")
print("Всего строк:", features.height)
print("Уникальных ИНН:", features["inn"].n_unique())
print("Повторяющихся ИНН:", features_duplicates.height)
print("ИНН с разными финансовыми показателями:",
      conflicting_features.height)

print("\n2025 год:")
print("Всего строк:", targets.height)
print("Уникальных ИНН:", targets["inn"].n_unique())
print("Повторяющихся ИНН:", targets_duplicates.height)
print("ИНН с разными значениями выручки:",
      conflicting_targets.height)

features_duplicates.write_csv("duplicates_2024.csv")
targets_duplicates.write_csv("duplicates_2025.csv")

# Не допускаем некорректного объединения
if features_duplicates.height > 0 or targets_duplicates.height > 0:
    print("\nОБНАРУЖЕНЫ ПОВТОРЯЮЩИЕСЯ ИНН!")
    print("Объединение пока не выполняется.")
    print("Необходимо изучить дубликаты.")
    raise SystemExit

print("\nПроверка пройдена. Объединяем данные...")

# 3. Объединение
dataset = features.join(
    targets,
    on="inn",
    how="inner",
    validate="1:1"
)

print("Размер итоговой выборки:", dataset.shape)

dataset.write_parquet("data/processed/prepared_dataset.parquet")

# 4. Анализ целевой переменной
print("\n=== 2. АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ ===")

target_stats = dataset.select([
    pl.col("revenue_target").count().alias("Количество"),
    pl.col("revenue_target").mean().alias("Среднее"),
    pl.col("revenue_target").median().alias("Медиана"),
    pl.col("revenue_target").std().alias("Стандартное_отклонение"),
    pl.col("revenue_target").min().alias("Минимум"),
    pl.col("revenue_target").max().alias("Максимум"),
    pl.col("revenue_target").skew().alias("Асимметрия"),
    (pl.col("revenue_target") == 0).sum().alias("Нулевые"),
    (pl.col("revenue_target") < 0).sum().alias("Отрицательные"),
    (pl.col("revenue_target") > 0).sum().alias("Положительные"),
    pl.col("revenue_target").quantile(0.01).alias("Q01"),
    pl.col("revenue_target").quantile(0.05).alias("Q05"),
    pl.col("revenue_target").quantile(0.25).alias("Q25"),
    pl.col("revenue_target").quantile(0.50).alias("Q50"),
    pl.col("revenue_target").quantile(0.75).alias("Q75"),
    pl.col("revenue_target").quantile(0.95).alias("Q95"),
    pl.col("revenue_target").quantile(0.99).alias("Q99")
])

print(target_stats)

target_stats.write_csv("target_analysis.csv")

# 5. Пропущенные значения
print("\n=== 3. АНАЛИЗ ПРОПУСКОВ ===")

columns = features_list + ["revenue_target"]

missing_stats = pl.DataFrame({
    "Показатель": columns,
    "Пропуски": [
        dataset[c].null_count()
        for c in columns
    ],
    "Доля_пропусков_%": [
        round(dataset[c].null_count() / dataset.height * 100, 2)
        for c in columns
    ]
})

print(missing_stats)

missing_stats.write_csv("missing_values.csv")

# 6. Корреляция признаков с будущей выручкой
print("\n=== 4. КОРРЕЛЯЦИЯ С ЦЕЛЕВОЙ ПЕРЕМЕННОЙ ===")

correlations = []

for col in features_list:

    pair = dataset.select([
        col,
        "revenue_target"
    ]).drop_nulls()

    if pair.height < 2:
        continue

    corr = pair.select(
        pl.corr(col, "revenue_target")
    ).item()

    if corr is not None:
        correlations.append({
            "Признак": col,
            "Корреляция": round(corr, 5),
            "Наблюдений": pair.height
        })

corr_target = pl.DataFrame(correlations)

corr_target = (
    corr_target
    .with_columns(
        pl.col("Корреляция").abs().alias("Абсолютная_корреляция")
    )
    .sort("Абсолютная_корреляция", descending=True)
)

print(corr_target)

corr_target.write_csv("target_correlations.csv")

print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
print("Созданы файлы:")
print("- data/processed/prepared_dataset.parquet")
print("- duplicates_2024.csv")
print("- duplicates_2025.csv")
print("- target_analysis.csv")
print("- missing_values.csv")
print("- target_correlations.csv")

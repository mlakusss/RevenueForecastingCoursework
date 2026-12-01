
import polars as pl

BASE_PATH = "hf://datasets/irlspbru/RFSD/RFSD/year={year}/*.parquet"

def load_year(year):
    print(f"\nЗагрузка данных за {year} год...")

    path = BASE_PATH.format(year=year)

    # Сначала получаем структуру без загрузки всех данных
    lazy_df = pl.scan_parquet(path)
    schema = lazy_df.collect_schema()
    columns = schema.names()

    print(f"Количество столбцов: {len(columns)}")

    required = [
        "inn",
        "filed",
        "line_2110",
        "outlier",
        "okved_section",
        "age"
    ]

    missing_columns = [
        col for col in required if col not in columns
    ]

    if missing_columns:
        raise ValueError(
            f"В {year} году отсутствуют столбцы: {missing_columns}"
        )

    # Загружаем только необходимые поля
    df = (
        lazy_df
        .select(required)
        .collect()
        .with_columns(pl.lit(year).alias("year"))
    )

    print(f"Загружено записей: {df.height:,}")

    return df, set(columns)


# 1. Загружаем два соседних года
df_2024, columns_2024 = load_year(2024)
df_2025, columns_2025 = load_year(2025)


# 2. Сравниваем структуру
print("\n=== СРАВНЕНИЕ СТРУКТУРЫ ===")

print("Столбцов только в 2024:", sorted(columns_2024 - columns_2025))
print("Столбцов только в 2025:", sorted(columns_2025 - columns_2024))


# 3. Проверяем качество идентификаторов
print("\n=== ПРОВЕРКА ИНН ===")

for year, df in [(2024, df_2024), (2025, df_2025)]:
    print(f"\nГод: {year}")
    print("Всего записей:", df.height)
    print("Пропущенных ИНН:", df["inn"].null_count())
    print("Уникальных ИНН:", df["inn"].n_unique())
    print("Дубликатов ИНН:", df["inn"].is_duplicated().sum())


# 4. Подготавливаем исходные записи
# Для предыдущего года нужны компании с поданной отчетностью
features = (
    df_2024
    .filter(
        (pl.col("inn").is_not_null()) &
        (pl.col("filed") == 1)
    )
    .select([
        "inn",
        pl.col("line_2110").alias("revenue_previous"),
        pl.col("outlier").alias("outlier_previous"),
        pl.col("okved_section"),
        pl.col("age").alias("age_previous")
    ])
)

# Для целевого года нужна известная выручка
targets = (
    df_2025
    .filter(
        (pl.col("inn").is_not_null()) &
        (pl.col("filed") == 1) &
        (pl.col("line_2110").is_not_null())
    )
    .select([
        "inn",
        pl.col("line_2110").alias("revenue_target"),
        pl.col("outlier").alias("outlier_target")
    ])
)


# 5. Сопоставляем компании
print("\n=== СОПОСТАВЛЕНИЕ 2024 → 2025 ===")

pairs = features.join(
    targets,
    on="inn",
    how="inner"
)

print("Компаний с отчетностью в 2024:", features.height)
print("Компаний с известной выручкой в 2025:", targets.height)
print("Сформировано пар:", pairs.height)

print(
    "Доля сопоставленных компаний от целевых записей:",
    round(pairs.height / targets.height * 100, 2),
    "%"
)

# 6. Проверяем качество предыдущей выручки
print("\n=== КАЧЕСТВО ПРЕДЫДУЩЕЙ ВЫРУЧКИ ===")

print(
    pairs.select([
        pl.len().alias("Всего пар"),
        pl.col("revenue_previous").null_count().alias(
            "Пропуски предыдущей выручки"
        ),
        (pl.col("revenue_previous") == 0).sum().alias(
            "Нулевая предыдущая выручка"
        ),
        (pl.col("revenue_previous") < 0).sum().alias(
            "Отрицательная предыдущая выручка"
        ),
        (pl.col("revenue_previous") > 0).sum().alias(
            "Положительная предыдущая выручка"
        ),
        pl.col("revenue_target").min().alias(
            "Минимальная целевая выручка"
        ),
        pl.col("revenue_target").median().alias(
            "Медианная целевая выручка"
        ),
        pl.col("revenue_target").max().alias(
            "Максимальная целевая выручка"
        )
    ])
)

print("\n=== ПРИМЕР СФОРМИРОВАННЫХ ПАР ===")
print(pairs.head(10))

print("\nПроверка завершена.")

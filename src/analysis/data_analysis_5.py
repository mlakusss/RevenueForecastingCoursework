
import polars as pl

BASE_PATH = "hf://datasets/irlspbru/RFSD/RFSD/year={year}/*.parquet"

# Загружаем только названия столбцов
def get_schema(year):
    return pl.scan_parquet(
        BASE_PATH.format(year=year)
    ).collect_schema()


schema_2024 = get_schema(2024)
schema_2025 = get_schema(2025)

financial_columns = sorted([
    col for col in schema_2024.names()
    if col.startswith("line_")
    and col in schema_2025.names()
])

print("Количество общих финансовых показателей:",
      len(financial_columns))

# Загружаем финансовые показатели за два года
def load_financial(year):
    print(f"\nЗагрузка {year} года...")

    return (
        pl.scan_parquet(BASE_PATH.format(year=year))
        .select(financial_columns)
        .collect()
    )


df_2024 = load_financial(2024)
df_2025 = load_financial(2025)


# Считаем заполненность каждого финансового показателя
def analyze(df, year):
    return df.select([
        pl.col(col).is_not_null().sum().alias(col)
        for col in financial_columns
    ]).transpose(
        include_header=True,
        header_name="Показатель",
        column_names=[f"Заполнено_{year}"]
    )


stats_2024 = analyze(df_2024, 2024)
stats_2025 = analyze(df_2025, 2025)

result = stats_2024.join(
    stats_2025,
    on="Показатель"
)

result = result.with_columns([
    (
        pl.col(f"Заполнено_{year}") /
        (df_2024.height if year == 2024 else df_2025.height)
        * 100
    ).round(2).alias(f"Заполненность_{year}_%")
    for year in [2024, 2025]
])

result = result.sort(
    "Заполненность_2024_%",
    descending=True
)

print("\n=== ЗАПОЛНЕННОСТЬ ФИНАНСОВЫХ ПОКАЗАТЕЛЕЙ ===")
print(result)

print("\n=== ПОКАЗАТЕЛИ С НИЗКОЙ ЗАПОЛНЕННОСТЬЮ ===")

print(
    result.filter(
        (pl.col("Заполненность_2024_%") < 10) |
        (pl.col("Заполненность_2025_%") < 10)
    )
)

# Сохраняем результаты анализа
result.write_csv("financial_columns_analysis.csv")

print("\nРезультат сохранён в financial_columns_analysis.csv")


import polars as pl

PATH = "hf://datasets/irlspbru/RFSD/RFSD/year=2025/*.parquet"

print("Загрузка данных...")
df = pl.read_parquet(PATH)

financial_columns = [
    col for col in df.columns
    if col.startswith("line_")
]

print("\n=== ОБЩАЯ ИНФОРМАЦИЯ ===")
print("Размер:", df.shape)
print("Уникальных компаний:", df["inn"].n_unique())
print("Дубликатов строк:", df.is_duplicated().sum())

print("\n=== ПРОПУСКИ ===")
missing = df.select([
    pl.col(col).null_count().alias(col)
    for col in df.columns
])

print(
    missing.transpose(
        include_header=True,
        header_name="column",
        column_names=["missing"]
    ).filter(pl.col("missing") > 0)
)

print("\n=== КАЧЕСТВО ДАННЫХ ===")
for col in ["filed", "imputed", "outlier"]:
    if col in df.columns:
        print(f"\n{col}:")
        print(df.group_by(col).len().sort(col))

print("\n=== АНАЛИЗ ВЫРУЧКИ ===")
print(
    df.select([
        pl.col("line_2110").count().alias("Количество значений"),
        pl.col("line_2110").null_count().alias("Пропуски"),
        pl.col("line_2110").min().alias("Минимум"),
        pl.col("line_2110").max().alias("Максимум"),
        pl.col("line_2110").mean().alias("Среднее"),
        pl.col("line_2110").median().alias("Медиана"),
        pl.col("line_2110").quantile(0.25).alias("25%"),
        pl.col("line_2110").quantile(0.75).alias("75%")
    ])
)

print("\n=== НУЛЕВЫЕ ФИНАНСОВЫЕ ПОКАЗАТЕЛИ ===")
print(
    df.select([
        (pl.col(col) == 0).sum().alias(col)
        for col in financial_columns
    ]).transpose(
        include_header=True,
        header_name="column",
        column_names=["zero_count"]
    ).sort("zero_count", descending=True)
)

print("\nАнализ завершён.")

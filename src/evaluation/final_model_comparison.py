
from pathlib import Path
import json

import pandas as pd


# ============================================================
# НАСТРОЙКИ
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "models" / "final_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 216007


# ============================================================
# 1. ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ
# ============================================================

# Все значения получены на одной и той же тестовой выборке.
# Это позволяет корректно сравнивать качество моделей.

models = [
    {
        "model": "Previous year revenue",
        "method": "Baseline",
        "features": "line_2110",
        "mae": 74136.932933,
        "rmse": 1794025.9547,
        "r2": 0.793416,
        "comment": "Выручка 2024 года используется как прогноз на 2025 год"
    },
    {
        "model": "Genetic Programming (with line_2110)",
        "method": "Genetic Programming",
        "features": "line_2110",
        "mae": 74136.932933,
        "rmse": 1794025.9547,
        "r2": 0.793416,
        "comment": "GP выбрал тривиальную формулу line_2110"
    },
    {
        "model": "Genetic Programming (without line_2110)",
        "method": "Genetic Programming",
        "features": "15 financial features",
        "mae": 88570.636116,
        "rmse": 1818451.0,
        "r2": 0.787752,
        "comment": "Лучшая модель по validation MAE, random_state=2024"
    },
    {
        "model": "Elastic Net",
        "method": "Linear regression",
        "features": "All features",
        "mae": 96480.540140,
        "rmse": 2337370.4517,
        "r2": 0.649333,
        "comment": "Регуляризованная линейная модель"
    },
    {
        "model": "Ridge",
        "method": "Linear regression",
        "features": "All features",
        "mae": 97003.625754,
        "rmse": 2348446.0,
        "r2": 0.646002,
        "comment": "Ridge-регрессия со всеми признаками"
    },
    {
        "model": "Ridge + Add-Del",
        "method": "Feature selection + Ridge",
        "features": "4 selected features",
        "mae": 139828.805515,
        "rmse": 2968345.4604,
        "r2": 0.434453,
        "comment": "Ridge после пошагового отбора признаков"
    },
    {
        "model": "Median baseline",
        "method": "Baseline",
        "features": "None",
        "mae": 206890.208503,
        "rmse": 3952079.9055,
        "r2": -0.002515,
        "comment": "Прогноз медианой целевой переменной"
    }
]

df = pd.DataFrame(models)

# Рейтинг по MAE: чем меньше, тем лучше.
df = df.sort_values("mae").reset_index(drop=True)
df.insert(0, "rank", range(1, len(df) + 1))

df["mae"] = df["mae"].round(3)
df["rmse"] = df["rmse"].round(3)
df["r2"] = df["r2"].round(6)

df.to_csv(
    OUTPUT_DIR / "final_model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 2. УСТОЙЧИВОСТЬ GENETIC PROGRAMMING
# ============================================================

gp_stability = [
    {
        "random_state": 42,
        "formula": "max(line_2400, max(line_2400, neg(line_2120)))",
        "validation_mae": 100718.6669,
        "validation_rmse": 3011745.4441,
        "validation_r2": 0.703232,
        "length": 6,
        "depth": 3,
        "time_seconds": 18.01
    },
    {
        "random_state": 123,
        "formula": "max(abs(line_2120), line_2400)",
        "validation_mae": 100718.6669,
        "validation_rmse": 3011745.4441,
        "validation_r2": 0.703232,
        "length": 4,
        "depth": 2,
        "time_seconds": 15.70
    },
    {
        "random_state": 2024,
        "formula": "max(sqrt(mul(line_2200, line_2300)), abs(line_2120))",
        "validation_mae": 97742.8534,
        "validation_rmse": 2973326.0732,
        "validation_r2": 0.710755,
        "length": 7,
        "depth": 3,
        "time_seconds": 17.97
    },
    {
        "random_state": 7,
        "formula": "max(div(line_2120, -0.994), abs(line_2400))",
        "validation_mae": 98106.7435,
        "validation_rmse": 2926867.9803,
        "validation_r2": 0.719723,
        "length": 6,
        "depth": 2,
        "time_seconds": 16.77
    },
    {
        "random_state": 100,
        "formula": "max(abs(neg(line_2120)), line_2500)",
        "validation_mae": 100761.9720,
        "validation_rmse": 3011791.1464,
        "validation_r2": 0.703223,
        "length": 5,
        "depth": 3,
        "time_seconds": 15.92
    }
]

gp_df = pd.DataFrame(gp_stability)

gp_df = gp_df.sort_values(
    "validation_mae"
).reset_index(drop=True)

gp_df.to_csv(
    OUTPUT_DIR / "gp_stability_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 3. СТАТИСТИКА УСТОЙЧИВОСТИ GP
# ============================================================

mae_mean = gp_df["validation_mae"].mean()
mae_std = gp_df["validation_mae"].std(ddof=0)
mae_cv = mae_std / mae_mean * 100

best_gp = gp_df.iloc[0]

stability_summary = {
    "number_of_runs": len(gp_df),
    "random_states": gp_df["random_state"].tolist(),
    "validation_mae_mean": float(mae_mean),
    "validation_mae_std": float(mae_std),
    "validation_mae_cv_percent": float(mae_cv),
    "best_random_state": int(best_gp["random_state"]),
    "best_validation_mae": float(best_gp["validation_mae"]),
    "best_formula": best_gp["formula"]
}


# ============================================================
# 4. СРАВНЕНИЕ С ЛУЧШИМ BASELINE
# ============================================================

baseline_mae = 74136.932933
gp_mae = 88570.636116

mae_difference = gp_mae - baseline_mae
mae_difference_percent = mae_difference / baseline_mae * 100

comparison_summary = {
    "test_sample_size": TEST_SIZE,
    "best_model_by_mae": str(df.iloc[0]["model"]),
    "best_model_mae": float(df.iloc[0]["mae"]),
    "best_model_rmse": float(df.iloc[0]["rmse"]),
    "best_model_r2": float(df.iloc[0]["r2"]),
    "gp_without_line_2110_mae": gp_mae,
    "previous_year_baseline_mae": baseline_mae,
    "gp_mae_difference": mae_difference,
    "gp_mae_difference_percent": mae_difference_percent,
    "gp_stability": stability_summary
}

with open(
    OUTPUT_DIR / "final_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        comparison_summary,
        file,
        ensure_ascii=False,
        indent=4
    )


# ============================================================
# 5. ФОРМИРОВАНИЕ MARKDOWN-ОТЧЁТА
# ============================================================

def make_markdown_table(dataframe):
    columns = list(dataframe.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"
    ]

    for _, row in dataframe.iterrows():
        values = [
            str(value).replace("|", "\\|")
            for value in row.tolist()
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


report = f"""
# Итоговое сравнение моделей прогнозирования выручки

## 1. Общая информация

- Задача: регрессия.
- Целевая переменная: выручка организации за 2025 год (`line_2110`).
- Признаки: финансовые показатели за 2024 год.
- Размер общей тестовой выборки: {TEST_SIZE:,}.
- Основная метрика ранжирования: MAE.

## 2. Сравнение моделей

{make_markdown_table(df)}

## 3. Устойчивость Genetic Programming

Проведено {len(gp_df)} запусков генетического программирования
с различными значениями random_state.

{make_markdown_table(gp_df)}

### Статистика устойчивости

- Средний Validation MAE: {mae_mean:,.3f}
- Стандартное отклонение MAE: {mae_std:,.3f}
- Коэффициент вариации: {mae_cv:.2f}%
- Лучший random_state: {int(best_gp["random_state"])}
- Лучший Validation MAE: {best_gp["validation_mae"]:,.3f}

## 4. Сравнение GP с baseline

Лучшая модель GP без признака `line_2110` была выбрана
по результатам валидационной выборки.

На тестовой выборке:

- GP MAE: {gp_mae:,.3f}
- Baseline MAE: {baseline_mae:,.3f}
- Разница MAE: {mae_difference:,.3f}
- GP хуже baseline по MAE на {mae_difference_percent:.2f}%.

## 5. Выводы

1. Наилучший результат среди рассмотренных моделей показал
   baseline, использующий выручку предыдущего года.

2. Genetic Programming с признаком `line_2110` выбрал
   формулу, эквивалентную самому baseline.

3. После исключения `line_2110` генетическое программирование
   сформировало нетривиальные математические выражения,
   использующие другие финансовые показатели.

4. GP без `line_2110` показал более высокое качество,
   чем Elastic Net, Ridge и Ridge с Add-Del,
   однако не превзошёл baseline.

5. Разброс Validation MAE между пятью запусками GP
   относительно невелик. Коэффициент вариации составляет
   {mae_cv:.2f}%.

6. Результаты показывают, что финансовая информация
   предыдущего года обладает высокой прогностической
   ценностью для оценки выручки следующего года.

## 6. Методологические замечания

- Все модели в основной таблице сравниваются на общей
  тестовой подвыборке из {TEST_SIZE:,} наблюдений.
- Пять запусков GP сравниваются отдельно по валидационной
  выборке. Их результаты не смешиваются с тестовыми метриками.
- Выбор лучшего запуска GP выполнен по Validation MAE.
  Тестовая выборка использована для итоговой оценки.
- Baseline с выручкой предыдущего года является сильным
  ориентиром, поэтому его превосходство над обучаемыми
  моделями является важным результатом исследования.
"""

with open(
    OUTPUT_DIR / "final_report.md",
    "w",
    encoding="utf-8"
) as file:
    file.write(report.strip())


# ============================================================
# 6. ВЫВОД РЕЗУЛЬТАТОВ
# ============================================================

print("=" * 90)
print("ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 90)

print(f"\nРазмер общей тестовой выборки: {TEST_SIZE:,}")

print("\nРЕЙТИНГ МОДЕЛЕЙ (по MAE):\n")

print(
    df[
        ["rank", "model", "mae", "rmse", "r2"]
    ].to_string(index=False)
)

print("\n" + "=" * 90)
print("УСТОЙЧИВОСТЬ GENETIC PROGRAMMING")
print("=" * 90)

print(gp_df[
    [
        "random_state",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
        "length",
        "depth"
    ]
].to_string(index=False))

print("\nСредний Validation MAE:", round(mae_mean, 3))
print("Стандартное отклонение:", round(mae_std, 3))
print("Коэффициент вариации:", round(mae_cv, 2), "%")

print("\n" + "=" * 90)
print("СРАВНЕНИЕ GP И BASELINE")
print("=" * 90)

print(f"GP MAE:       {gp_mae:,.3f}")
print(f"Baseline MAE: {baseline_mae:,.3f}")
print(
    f"GP хуже baseline на {mae_difference_percent:.2f}% по MAE"
)

print("\n" + "=" * 90)
print("ФАЙЛЫ СОХРАНЕНЫ")
print("=" * 90)

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nГотово!")

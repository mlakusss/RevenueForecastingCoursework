from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_DIR = PROJECT_DIR / "data" / "splits"
MODEL_DIR = APP_DIR / "saved_models"
RESULTS_DIR = APP_DIR / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "revenue_target"
BASELINE_FEATURE = "line_2110"

FEATURES = [
    "line_1600", "line_1700", "line_1200", "line_2500",
    "line_2400", "line_2300", "line_1300", "line_1250",
    "line_2110", "line_2200", "line_1500", "line_1520",
    "line_1230", "line_2120", "line_2350", "line_2410",
    "line_1210",
]

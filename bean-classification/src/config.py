from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Dry_Bean.csv"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
MODEL_DIR = ROOT / "results" / "models"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET = "Class"
KEY_FEATURES = ["Area", "MajorAxisLength", "Eccentricity", "ShapeFactor1"]

LR, KNN, RF = "Логистическая регрессия", "KNN", "Random Forest"

GRIDS = {
    LR: {"clf__C": [0.01, 0.1, 1, 10, 100]},
    KNN: {"clf__n_neighbors": list(range(1, 31)), "clf__weights": ["uniform", "distance"]},
    RF: {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 10, 20]},
}

for d in (FIG_DIR, TAB_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

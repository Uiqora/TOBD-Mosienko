import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CV_FOLDS, GRIDS, KNN, LR, RF, SEED


def get_cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def build_models() -> dict:
    return {
        LR: Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        KNN: Pipeline([("scaler", StandardScaler()),
                       ("clf", KNeighborsClassifier())]),
        RF: Pipeline([("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
    }


def fit_baseline(models: dict, X, y) -> dict:
    return {n: m.fit(X, y) for n, m in models.items()}


def tune(models: dict, X, y):
    best, searches = {}, {}
    for name, m in models.items():
        gs = GridSearchCV(m, GRIDS[name], cv=get_cv(), scoring="f1_macro", n_jobs=-1)
        t = time.time()
        gs.fit(X, y)
        print(f"[tune] {name}: {gs.best_params_}  CV F1-macro={gs.best_score_:.4f}  ({time.time()-t:.0f} c)")
        best[name], searches[name] = gs.best_estimator_, gs
    return best, searches

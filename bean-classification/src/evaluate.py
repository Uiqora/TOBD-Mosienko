import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_validate

from .models import get_cv


def metrics_row(model, X, y) -> dict:
    p, pr = model.predict(X), model.predict_proba(X)
    return {
        "Accuracy": accuracy_score(y, p),
        "Precision (macro)": precision_score(y, p, average="macro"),
        "Recall (macro)": recall_score(y, p, average="macro"),
        "F1 (macro)": f1_score(y, p, average="macro"),
        "F1 (weighted)": f1_score(y, p, average="weighted"),
        "ROC-AUC (OvR)": roc_auc_score(y, pr, multi_class="ovr", average="macro"),
        "Log-loss": log_loss(y, pr, labels=np.arange(pr.shape[1])),
    }


def metrics_table(models: dict, X, y) -> pd.DataFrame:
    return pd.DataFrame({n: metrics_row(m, X, y) for n, m in models.items()}).T.rename_axis("Модель")


def per_class_table(models: dict, X, y, classes) -> pd.DataFrame:
    rows = []
    for n, m in models.items():
        rep = classification_report(y, m.predict(X), target_names=classes, output_dict=True, zero_division=0)
        for c in classes:
            rows.append({"Модель": n, "Сорт": c, "Precision": rep[c]["precision"],
                         "Recall": rep[c]["recall"], "F1": rep[c]["f1-score"], "Support": int(rep[c]["support"])})
    return pd.DataFrame(rows)


def confusion_mats(models: dict, X, y) -> dict:
    return {n: confusion_matrix(y, m.predict(X)) for n, m in models.items()}


def top_confusions(cms: dict, classes, k=5) -> pd.DataFrame:
    rows = []
    for n, cm in cms.items():
        off = cm.copy().astype(float)
        np.fill_diagonal(off, 0)
        for idx in np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:k]:
            i, j = idx
            rows.append({"Модель": n, "Истинный сорт": classes[i], "Предсказан как": classes[j],
                         "Число ошибок": int(off[i, j]),
                         "Доля от класса, %": 100 * off[i, j] / cm[i].sum()})
    return pd.DataFrame(rows)


def cv_stability(models: dict, X, y) -> pd.DataFrame:
    rows = []
    for n, m in models.items():
        r = cross_validate(m, X, y, cv=get_cv(), scoring=["f1_macro", "accuracy"], n_jobs=-1)
        for f in range(len(r["test_f1_macro"])):
            rows.append({"Модель": n, "Фолд": f + 1, "F1 (macro)": r["test_f1_macro"][f],
                         "Accuracy": r["test_accuracy"][f]})
    return pd.DataFrame(rows)


def mcnemar_pairwise(models: dict, X, y, pairs, alpha=0.05) -> pd.DataFrame:
    """Попарный тест Макнемара (точный биномиальный при b+c<25, иначе χ² с поправкой Йейтса)."""
    from itertools import combinations
    from scipy.stats import binomtest, chi2
    ok = {n: (m.predict(X) == np.asarray(y)) for n, m in models.items()}
    rows = []
    for a, b_ in pairs:
        b = int((ok[a] & ~ok[b_]).sum())   # верно только a
        c = int((~ok[a] & ok[b_]).sum())   # верно только b_
        n = b + c
        if n == 0:
            stat, p, kind = 0.0, 1.0, "n/a"
        elif n < 25:
            stat, p, kind = float(min(b, c)), binomtest(min(b, c), n, 0.5).pvalue, "exact"
        else:
            stat = (abs(b - c) - 1) ** 2 / n
            p, kind = float(chi2.sf(stat, 1)), "chi2"
        rows.append({"Пара": f"{a} vs {b_}", "Только первая верна (b)": b, "Только вторая верна (c)": c,
                     "Вариант теста": kind, "Статистика": stat, "p-value": p,
                     "Вывод (α=0.05)": "различия значимы" if p < alpha else "различия не значимы"})
    return pd.DataFrame(rows)

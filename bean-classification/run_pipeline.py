import argparse

import joblib
import pandas as pd

from src import visualizer as viz
from src.config import KNN, LR, MODEL_DIR, RF
from src.data_loader import load_raw, remove_duplicates, split_data
from src.eda import run_eda
from src.evaluate import (confusion_mats, cv_stability, mcnemar_pairwise, metrics_table, per_class_table, top_confusions)
from src.models import build_models, fit_baseline, tune

pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format)


def main(stage: str):
    raw = load_raw()
    df, n_dup = remove_duplicates(raw)
    run_eda(raw, df, n_dup)
    if stage == "eda":
        return

    X_tr, X_te, y_tr, y_te, le = split_data(df)
    classes = list(le.classes_)
    print(f"[split] train={len(X_tr)}, test={len(X_te)}")
    viz.save_table(pd.DataFrame({"train": pd.Series(le.inverse_transform(y_tr)).value_counts(),
                                 "test": pd.Series(le.inverse_transform(y_te)).value_counts()}).rename_axis("Сорт"),
                   "t_split_counts")

    base = fit_baseline(build_models(), X_tr, y_tr)
    t_base = metrics_table(base, X_te, y_te)
    viz.save_table(t_base, "t2_baseline_test")
    print("\n[Табл. 2] Baseline, тест:\n", t_base)

    best, searches = tune(build_models(), X_tr, y_tr)
    t_params = pd.DataFrame([{"Модель": n, "Лучшие параметры": str({k.split('__')[1]: v for k, v in s.best_params_.items()}),
                              "F1 (macro), CV": s.best_score_} for n, s in searches.items()])
    viz.save_table(t_params, "t3_best_params", index=False)
    print("\n[Табл. 3] Гиперпараметры:\n", t_params.to_string(index=False))
    viz.plot_knn_k(searches[KNN])

    t_best = metrics_table(best, X_te, y_te)
    viz.save_table(t_best, "t4_tuned_test")
    print("\n[Табл. 4] Подобранные модели, тест:\n", t_best)
    viz.plot_f1_bars(t_best)

    cms = confusion_mats(best, X_te, y_te)
    viz.plot_confusions(cms, classes, True)
    viz.plot_confusions(cms, classes, False)
    t_cls = per_class_table(best, X_te, y_te, classes)
    viz.save_table(t_cls, "t5_per_class", index=False)
    t_conf = top_confusions(cms, classes)
    viz.save_table(t_conf, "t5b_top_confusions", index=False)
    print("\n[Табл. 5] Качество по сортам:\n", t_cls.to_string(index=False))
    print("\n[Табл. 5б] Наиболее частые ошибки:\n", t_conf.to_string(index=False))

    t_mc = mcnemar_pairwise(best, X_te, y_te, [(LR, RF), (LR, KNN), (RF, KNN)])
    viz.save_table(t_mc, "t7_mcnemar_test", index=False)
    print("\n[Табл. 7] Тест Макнемара (тест, парные предсказания):\n", t_mc.to_string(index=False))

    cv_df = cv_stability(best, X_tr, y_tr)
    viz.save_table(cv_df, "t6_cv_folds", index=False)
    t_cv = cv_df.groupby("Модель")[["F1 (macro)", "Accuracy"]].agg(["mean", "std"])
    t_cv.columns = [f"{a}, {b}" for a, b in t_cv.columns]
    t6 = t_cv.join(t_best[["ROC-AUC (OvR)", "Log-loss"]])
    viz.save_table(t6, "t6_stability_summary")
    print("\n[Табл. 6] Устойчивость (CV на train) + AUC/Log-loss (test):\n", t6)
    viz.plot_cv_box(cv_df)
    viz.plot_roc(best, X_te, y_te, classes)

    feats = list(X_tr.columns)
    viz.plot_rf_importance(best[RF].named_steps["clf"].feature_importances_, feats)
    viz.plot_lr_coefs(best[LR].named_steps["clf"].coef_, classes, feats)
    imp = pd.Series(best[RF].named_steps["clf"].feature_importances_, index=feats).sort_values(ascending=False)
    viz.save_table(imp.rename("Важность").rename_axis("Признак").to_frame(), "t6b_rf_importance")
    print("\n[RF] топ-5 признаков:\n", imp.head(5).to_string())

    joblib.dump({"models": best, "classes": classes}, MODEL_DIR / "best_models.joblib")
    print("\n[done] результаты: results/figures, results/tables")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, d):
        for s in self.streams:
            s.write(d)

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == "__main__":
    import sys
    from src.config import ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["eda", "all"], default="all")
    args = ap.parse_args()
    log_path = ROOT / "results" / "run_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        orig = sys.stdout
        sys.stdout = _Tee(orig, log)
        try:
            main(args.stage)
        finally:
            sys.stdout = orig

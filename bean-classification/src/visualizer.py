import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize

from .config import FIG_DIR, TAB_DIR

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save_fig(name):
    plt.savefig(FIG_DIR / f"{name}.png")
    plt.close()


def save_table(df, name, index=True):
    df.to_csv(TAB_DIR / f"{name}.csv", index=index, encoding="utf-8-sig", float_format="%.4f")


def plot_scheme():
    steps = ["Dry_Bean.csv\n13 611 строк", "Удаление\nдубликатов", "Стратифицированное\nразбиение 80/20",
             "Pipeline:\nмасштабирование\n(LR, KNN) + модель", "GridSearchCV\nCV=5, F1-macro", "Оценка на\nтесте",
             "Анализ ошибок,\nустойчивость,\nинтерпретация"]
    fig, ax = plt.subplots(figsize=(15, 2.6))
    ax.set_xlim(0, len(steps) * 2.1); ax.set_ylim(0, 2); ax.axis("off")
    for i, s in enumerate(steps):
        x = i * 2.1 + 0.05
        ax.add_patch(FancyBboxPatch((x, 0.3), 1.8, 1.4, boxstyle="round,pad=0.03", fc="#e8eef7", ec="#34495e"))
        ax.text(x + 0.9, 1.0, s, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.1, 1.0), xytext=(x + 1.85, 1.0), arrowprops=dict(arrowstyle="->", color="#34495e"))
    save_fig("fig_scheme")


def plot_class_dist(df, target):
    vc = df[target].value_counts()
    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(x=vc.index, y=vc.values, color="#4c78a8")
    for i, v in enumerate(vc.values):
        ax.text(i, v + 30, str(v), ha="center", fontsize=9)
    plt.xlabel("Сорт"); plt.ylabel("Число зёрен")
    save_fig("fig_class_distribution")


def plot_boxplots_all(df, features):
    fig, axes = plt.subplots(4, 4, figsize=(14, 10))
    for ax, f in zip(axes.ravel(), features):
        sns.boxplot(y=df[f], ax=ax, color="#9ecae1", fliersize=2)
        ax.set_ylabel(""); ax.set_title(f, fontsize=10)
    plt.tight_layout()
    save_fig("fig_boxplots_all")


def plot_features_by_class(df, features, target):
    order = df[target].value_counts().index
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, f in zip(axes.ravel(), features):
        sns.boxplot(data=df, x=target, y=f, order=order, ax=ax, fliersize=2, hue=target, legend=False, palette="tab10")
        ax.set_xlabel(""); ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    save_fig("fig_features_by_class")


def plot_corr(corr):
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, annot=True, fmt=".1f", annot_kws={"size": 7}, square=True)
    save_fig("fig_corr_heatmap")


def plot_pca(Z, y_labels, var_ratio):
    plt.figure(figsize=(8.5, 6.5))
    sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=y_labels, s=9, alpha=0.6, palette="tab10", linewidth=0)
    plt.xlabel(f"PC1 ({var_ratio[0]:.1%} дисперсии)"); plt.ylabel(f"PC2 ({var_ratio[1]:.1%} дисперсии)")
    plt.legend(title="Сорт", markerscale=2)
    save_fig("fig_pca_2d")


def plot_knn_k(searches_knn):
    r = pd.DataFrame(searches_knn.cv_results_)
    r["k"] = r["param_clf__n_neighbors"].astype(int)
    plt.figure(figsize=(8, 4.5))
    for w, g in r.groupby("param_clf__weights"):
        g = g.sort_values("k")
        plt.plot(g["k"], g["mean_test_score"], marker="o", ms=3, label=f"weights={w}")
    plt.xlabel("Число соседей k"); plt.ylabel("F1 (macro), CV"); plt.legend()
    save_fig("fig_knn_k")


def plot_f1_bars(table):
    cols = ["Accuracy", "F1 (macro)", "F1 (weighted)"]
    d = table[cols].reset_index().melt(id_vars="Модель", var_name="Метрика", value_name="Значение")
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=d, x="Модель", y="Значение", hue="Метрика")
    lo = d["Значение"].min()
    ax.set_ylim(max(0, lo - 0.03), min(1, d["Значение"].max() + 0.01))
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.xlabel("")
    save_fig("fig_f1_comparison")


def plot_confusions(cms, classes, normalized):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, (n, cm) in zip(axes, cms.items()):
        m = cm / cm.sum(axis=1, keepdims=True) if normalized else cm
        sns.heatmap(m, annot=True, fmt=".2f" if normalized else "d", cmap="Blues", cbar=False,
                    xticklabels=classes, yticklabels=classes, ax=ax, annot_kws={"size": 8})
        ax.set_title(n); ax.set_xlabel("Предсказанный сорт"); ax.set_ylabel("Истинный сорт")
    plt.tight_layout()
    save_fig("fig_confusion_normalized" if normalized else "fig_confusion_counts")


def plot_roc(models, X, y, classes):
    yb = label_binarize(y, classes=np.arange(len(classes)))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    for ax, (n, m) in zip(axes, models.items()):
        pr = m.predict_proba(X)
        for i, c in enumerate(classes):
            fpr, tpr, _ = roc_curve(yb[:, i], pr[:, i])
            ax.plot(fpr, tpr, label=c, lw=1.4)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(n); ax.set_xlabel("FPR"); ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("TPR")
    save_fig("fig_roc_ovr")


def plot_cv_box(cv_df):
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=cv_df, x="Модель", y="F1 (macro)", hue="Модель", legend=False, palette="Set2")
    sns.stripplot(data=cv_df, x="Модель", y="F1 (macro)", color="k", size=4)
    plt.xlabel("")
    save_fig("fig_cv_boxplot")


def plot_rf_importance(importances, features):
    s = pd.Series(importances, index=features).sort_values()
    plt.figure(figsize=(8, 6))
    s.plot.barh(color="#59a14f")
    plt.xlabel("Важность признака (Gini)")
    save_fig("fig_rf_importance")


def plot_lr_coefs(coef, classes, features):
    plt.figure(figsize=(12, 5))
    sns.heatmap(pd.DataFrame(coef, index=classes, columns=features), cmap="coolwarm", center=0,
                annot=True, fmt=".1f", annot_kws={"size": 7})
    save_fig("fig_lr_coefficients")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import visualizer as viz
from .config import KEY_FEATURES, TARGET


def run_eda(df_raw: pd.DataFrame, df: pd.DataFrame, n_dup: int):
    feats = [c for c in df.columns if c != TARGET]

    info = pd.DataFrame({"Тип": df_raw.dtypes.astype(str), "Пропусков": df_raw.isna().sum(),
                         "Уникальных": df_raw.nunique()})
    viz.save_table(info.rename_axis("Признак"), "t_data_info")
    viz.save_table(df[feats].describe().T.rename_axis("Признак"), "t_describe")

    cc = df[TARGET].value_counts()
    viz.save_table(pd.DataFrame({"Число зёрен": cc, "Доля, %": 100 * cc / cc.sum()}).rename_axis("Сорт"), "t_class_counts")

    q1, q3 = df[feats].quantile(0.25), df[feats].quantile(0.75)
    iqr = q3 - q1
    out = ((df[feats] < q1 - 1.5 * iqr) | (df[feats] > q3 + 1.5 * iqr)).sum()
    viz.save_table(pd.DataFrame({"Выбросов (IQR)": out, "Доля, %": 100 * out / len(df)}).rename_axis("Признак"), "t_outliers")

    corr = df[feats].corr()
    iu = np.triu_indices(len(feats), 1)
    pairs = pd.DataFrame({"Признак 1": corr.index[iu[0]], "Признак 2": corr.columns[iu[1]], "r": corr.values[iu]})
    pairs = pairs[pairs["r"].abs() > 0.9].sort_values("r", key=abs, ascending=False)
    viz.save_table(pairs, "t_high_correlations", index=False)

    Z = PCA(n_components=2, random_state=42)
    emb = Z.fit_transform(StandardScaler().fit_transform(df[feats]))

    viz.plot_scheme()
    viz.plot_class_dist(df, TARGET)
    viz.plot_boxplots_all(df, feats)
    viz.plot_features_by_class(df, KEY_FEATURES, TARGET)
    viz.plot_corr(corr)
    viz.plot_pca(emb, df[TARGET].values, Z.explained_variance_ratio_)

    print(f"[eda] строк до/после очистки: {len(df_raw)} / {len(df)} (дубликатов удалено: {n_dup})")
    print(f"[eda] пропусков: {int(df_raw.isna().sum().sum())}")
    print(f"[eda] пар признаков с |r|>0.9: {len(pairs)}")
    print(f"[eda] PCA: PC1+PC2 = {Z.explained_variance_ratio_.sum():.1%} дисперсии")
    print("[eda] выбросы по IQR (сохранены в выборке):\n", out.to_string())

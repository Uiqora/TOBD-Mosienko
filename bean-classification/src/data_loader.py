import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import DATA_PATH, SEED, TARGET, TEST_SIZE


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def remove_duplicates(df: pd.DataFrame):
    n = int(df.duplicated().sum())
    return df.drop_duplicates().reset_index(drop=True), n


def split_data(df: pd.DataFrame):
    X = df.drop(columns=TARGET)
    le = LabelEncoder().fit(df[TARGET])
    y = le.transform(df[TARGET])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    return X_tr, X_te, y_tr, y_te, le

"""Register the source snapshot and prepare reproducible product-level splits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/SuperKart.csv"
SPLITS = ROOT / "splits"
TARGET = "Product_Store_Sales_Total"
NUM = ["Product_Weight", "Product_Allocated_Area", "Product_MRP"]
CAT = ["Product_Sugar_Content", "Product_Type", "Store_Id"]
FEATURES = NUM + CAT
DESCRIPTORS = ["Store_Establishment_Year", "Store_Size", "Store_Location_City_Type", "Store_Type"]
EXPECTED = ["Product_Id", *FEATURES, *DESCRIPTORS, TARGET]
SEED = 42


def register():
    df = pd.read_csv(SOURCE)
    if set(df) != set(EXPECTED):
        raise ValueError(f"Schema mismatch: missing {set(EXPECTED)-set(df)}, extra {set(df)-set(EXPECTED)}")
    if df.empty or not df.Product_Id.str.fullmatch(r"[A-Za-z]{2}\d+").fillna(False).all():
        raise ValueError("Empty dataset or invalid product identifier")
    for name in [*NUM, TARGET, DESCRIPTORS[0]]:
        df[name] = pd.to_numeric(df[name], errors="raise")
        if not np.isfinite(df[name].dropna()).all():
            raise ValueError(f"Nonfinite {name}")
    if (df[TARGET].isna().any() or df.Store_Id.isna().any() or
            (df[TARGET] < 0).any() or (df[NUM] < 0).any().any() or
            (df.Product_Allocated_Area > 1).any()):
        raise ValueError("Missing outcome/store or invalid revenue, product measure or display share")
    print(f"Registered {len(df):,} rows × {len(df.columns)} columns | {df.Store_Id.nunique()} stores")
    print("SHA256", hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    print("Missing cells:", int(df.isna().sum().sum()), "| Duplicate rows:", int(df.duplicated().sum()))
    return df


def prepare(df):
    clean = df.drop_duplicates().copy()
    if clean.Product_Id.duplicated().any():
        raise ValueError("Repeated product IDs require a grouped split; review this new snapshot")
    if clean.groupby("Store_Id")[DESCRIPTORS].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Store descriptions vary within a store; revisit feature selection")
    for name in CAT:
        clean[name] = clean[name].str.strip()
    clean.Product_Sugar_Content = clean.Product_Sugar_Content.replace({"reg": "Regular"})
    # Store ID encodes the fixed attributes of the four supported stores.
    clean = clean[FEATURES + [TARGET]]
    train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean.Store_Id)
    SPLITS.mkdir(exist_ok=True)
    for name, frame in [("train", train), ("test", test)]:
        frame.to_csv(SPLITS / f"{name}.csv", index=False)
    print(pd.concat([train.Store_Id.value_counts(), test.Store_Id.value_counts()], axis=1,
                    keys=["train", "test"]).sort_index().to_string())
    print(f"Saved {len(train):,} training and {len(test):,} test rows")
    return train, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["register", "prepare"])
    if parser.parse_args().stage == "prepare":
        prepare(register())
    else:
        register()


import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier

INPUT_CSV = os.getenv("INPUT_CSV", "synthetic_crime_dataset.csv")
MODEL_OUT = os.getenv("MODEL_OUT", "models/lightgbm_crime_prediction_model.joblib")
SEED = 42
os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

def cyclical_enc(series, max_x):
    return np.sin(2 * np.pi * series / max_x), np.cos(2 * np.pi * series / max_x)

def make_training_table(df: pd.DataFrame) -> pd.DataFrame:
    if "Hour_Of_Day" in df.columns:
        df["hour"] = df["Hour_Of_Day"]
    if "Day_Of_Week" in df.columns and not np.issubdtype(df["Day_Of_Week"].dtype, np.number):
        mapper = {name: i for i, name in enumerate(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])}
        df["day_of_week"] = df["Day_Of_Week"].map(mapper).fillna(0).astype(int)
    elif "Day_Of_Week" in df.columns:
        df["day_of_week"] = df["Day_Of_Week"]
    if "Location" in df.columns:
        df["district"] = df["Location"]
    if "Season" in df.columns:
        df["season"] = df["Season"]
    if "Weather" in df.columns:
        df["weather"] = df["Weather"]
    if "Latitude" in df.columns:
        df["latitude"] = df["Latitude"]
    if "Longitude" in df.columns:
        df["longitude"] = df["Longitude"]
    if "Crime_Type" not in df.columns and "Primary_Type" in df.columns:
        df["Crime_Type"] = df["Primary_Type"]
    if "Crime_Type" not in df.columns:
        df["Crime_Type"] = "Theft"

    df["hour_sin"], df["hour_cos"] = cyclical_enc(df["hour"].astype(int), 24)
    df["dow_sin"], df["dow_cos"]  = cyclical_enc(df["day_of_week"].astype(int), 7)

    df["lat_rad"] = np.radians(df["latitude"])
    df["lon_rad"] = np.radians(df["longitude"])
    df["lat_lon_product"] = df["latitude"] * df["longitude"]

    pos = df.copy()
    pos["label"] = 1

    neg = df.sample(frac=1.0, random_state=SEED).copy()
    neg["latitude"] += np.random.normal(0, 0.02, size=len(neg))
    neg["longitude"] += np.random.normal(0, 0.02, size=len(neg))
    neg["hour"] = (neg["hour"] + np.random.randint(1, 24, size=len(neg))) % 24
    neg["hour_sin"], neg["hour_cos"] = cyclical_enc(neg["hour"], 24)
    neg["dow_sin"], neg["dow_cos"] = cyclical_enc(neg["day_of_week"], 7)
    neg["lat_rad"] = np.radians(neg["latitude"])
    neg["lon_rad"] = np.radians(neg["longitude"])
    neg["lat_lon_product"] = neg["latitude"] * neg["longitude"]
    neg["label"] = 0

    return pd.concat([pos, neg], ignore_index=True)

def main():
    df = pd.read_csv(INPUT_CSV)
    table = make_training_table(df)

    features_num = ["latitude","longitude","hour","day_of_week","hour_sin","hour_cos","dow_sin","dow_cos",
                    "lat_rad","lon_rad","lat_lon_product"]
    features_cat = ["district","Crime_Type","season","weather"]

    X = table[features_num + features_cat]
    y = table["label"].astype(int)

    pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), features_cat)],
        remainder="passthrough"
    )

    X_pre = pre.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(X_pre, y, test_size=0.2, random_state=SEED, stratify=y)

    clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=SEED)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict_proba(X_te)[:,1]
    roc = roc_auc_score(y_te, y_pred)
    pr  = average_precision_score(y_te, y_pred)
    print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")

    ohe = pre.named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out(features_cat)
    feature_names = list(cat_feature_names) + features_num

    bundle = {"model": clf, "feature_names": feature_names, "cat_features": features_cat}
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(bundle, MODEL_OUT)
    print(f"Saved model to {MODEL_OUT}")

if __name__ == "__main__":
    main()

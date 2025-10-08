# visualizations.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier

sns.set(style="darkgrid")
plt.rcParams["figure.dpi"] = 120

# ---------- CONFIG ----------
CSV_PATH = "synthetic_crime_dataset.csv"   # change if needed
MODEL_PATH = "models/lightgbm_crime_prediction_model.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------- HELPERS ----------
def cyclical_enc(series, period):
    s = np.sin(2 * np.pi * series / period)
    c = np.cos(2 * np.pi * series / period)
    return s, c

def prepare_table(df):
    """Map columns from CSV to the training schema used by the API/train script."""
    # ensure columns exist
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

    # cyclical encoders
    df["hour_sin"], df["hour_cos"] = cyclical_enc(df["hour"].astype(int), 24)
    df["dow_sin"], df["dow_cos"] = cyclical_enc(df["day_of_week"].astype(int), 7)

    # simple geo features
    df["lat_rad"] = np.radians(df["latitude"])
    df["lon_rad"] = np.radians(df["longitude"])
    df["lat_lon_product"] = df["latitude"] * df["longitude"]

    # ensure a binary label exists (if not, create dummy positive samples)
    if "label" not in df.columns:
        # If dataset is raw events, treat them as positive samples and create jittered negatives
        pos = df.copy(); pos["label"] = 1
        neg = df.sample(frac=1.0, random_state=RANDOM_STATE).copy()
        neg["latitude"] += np.random.normal(0, 0.02, size=len(neg))
        neg["longitude"] += np.random.normal(0, 0.02, size=len(neg))
        neg["hour"] = (neg["hour"] + np.random.randint(1, 24, size=len(neg))) % 24
        neg["hour_sin"], neg["hour_cos"] = cyclical_enc(neg["hour"], 24)
        neg["dow_sin"], neg["dow_cos"] = cyclical_enc(neg["day_of_week"], 7)
        neg["lat_rad"] = np.radians(neg["latitude"])
        neg["lon_rad"] = np.radians(neg["longitude"])
        neg["lat_lon_product"] = neg["latitude"] * neg["longitude"]
        neg["label"] = 0
        df = pd.concat([pos, neg], ignore_index=True)
    return df

def build_features_and_model(df):
    """Build X, y; fit a ColumnTransformer + LightGBM if model not found."""
    table = prepare_table(df)

    numeric_features = ["latitude","longitude","hour","day_of_week",
                        "hour_sin","hour_cos","dow_sin","dow_cos",
                        "lat_rad","lon_rad","lat_lon_product"]
    categorical_features = ["district","Crime_Type","season","weather"]

    X = table[numeric_features + categorical_features]
    y = table["label"].astype(int)

    # create preprocessing and transform to final matrix
    pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
        remainder="passthrough"
    )
    X_pre = pre.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(X_pre, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)
    # Save bundle (model + feature info)
    feature_names = list(pre.named_transformers_["cat"].get_feature_names_out(categorical_features)) + numeric_features
    bundle = {"model": clf, "preprocessor": pre, "feature_names": feature_names}
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle, X_te, y_te, pre

def load_or_train(df):
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        # bundle expected keys: model, feature_names or preprocessor
        model = bundle.get("model")
        pre = bundle.get("preprocessor", None)
        return bundle, pre
    else:
        bundle, X_te, y_te, pre = build_features_and_model(df)
        return bundle, pre

# ---------- MAIN ----------
if __name__ == "__main__":
    # 1) load data
    df = pd.read_csv(CSV_PATH)
    print("Loaded", len(df), "rows")

    # 2) prepare and train/load model
    table = prepare_table(df.copy())  # returns table with label column too
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        model = bundle["model"]
        pre = bundle.get("preprocessor", None)
        # If preprocessor not stored, reconstruct one using training procedure (assuming same columns)
        if pre is None:
            print("WARNING: model bundle missing 'preprocessor'; training fresh model to ensure consistent preprocessing.")
            bundle, X_te, y_te, pre = build_features_and_model(df)
            model = bundle["model"]
    else:
        print("No saved model found — training a fresh model (this may take a minute)...")
        bundle, pre = build_features_and_model(df)
        model = bundle["model"]

    # 3) Build a full training table to evaluate
    full = table.copy()
    numeric_features = ["latitude","longitude","hour","day_of_week",
                        "hour_sin","hour_cos","dow_sin","dow_cos",
                        "lat_rad","lon_rad","lat_lon_product"]
    categorical_features = ["district","Crime_Type","season","weather"]

    X_all = full[numeric_features + categorical_features]
    y_all = full["label"].astype(int)

    # transform with preprocessor to model input matrix
    X_pre_all = pre.transform(X_all)
    # predict probabilities
    y_scores = model.predict_proba(X_pre_all)[:, 1]
    y_pred = (y_scores >= 0.5).astype(int)

    # -------------- Plot 1: ROC & PR curves --------------
    fpr, tpr, _ = roc_curve(y_all, y_scores)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_all, y_scores)
    ap = average_precision_score(y_all, y_scores)

    plt.figure(figsize=(7,4))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0,1], [0,1], linestyle='--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_curve.png")
    plt.show()

    plt.figure(figsize=(7,4))
    plt.plot(recall, precision, label=f'PR (AP = {ap:.3f})')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("pr_curve.png")
    plt.show()

    # -------------- Plot 2: Confusion Matrix --------------
    cm = confusion_matrix(y_all, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (threshold=0.5)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    print("\nClassification report (threshold=0.5):\n")
    print(classification_report(y_all, y_pred, digits=3))

    # -------------- Plot 3: 24-hour average predicted risk curve --------------
    # group by hour and average predicted score
    df_scores = full.copy()
    df_scores["pred_score"] = y_scores
    hourly = df_scores.groupby("hour")["pred_score"].mean().reindex(range(24), fill_value=0)

    plt.figure(figsize=(9,3))
    plt.plot(hourly.index, hourly.values, marker='o')
    plt.xticks(range(0,24))
    plt.xlabel("Hour of day")
    plt.ylabel("Avg predicted risk")
    plt.title("24-hour Average Predicted Risk Curve")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("24h_risk_curve.png")
    plt.show()

    # -------------- Plot 4: Hour vs Day-of-week heatmap of avg risk --------------
    heat = df_scores.pivot_table(index="day_of_week", columns="hour", values="pred_score", aggfunc="mean")
    # map day index 0..6 to names
    day_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    heat.index = [day_names[int(i)] for i in heat.index]

    plt.figure(figsize=(12,4))
    sns.heatmap(heat, cmap="rocket_r", annot=False, cbar_kws={'label': 'Avg risk'})
    plt.xlabel("Hour")
    plt.ylabel("Day of week")
    plt.title("Hour vs Day-of-week: Average Predicted Risk")
    plt.tight_layout()
    plt.savefig("hour_dow_heatmap.png")
    plt.show()

    # -------------- Plot 5: Geo hexbin heat (lat/lon vs avg risk) --------------
    plt.figure(figsize=(6,5))
    plt.hexbin(df_scores["longitude"], df_scores["latitude"], C=df_scores["pred_score"],
               gridsize=70, reduce_C_function=np.mean, cmap="magma")
    cb = plt.colorbar()
    cb.set_label("Avg predicted risk")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Geographical heat (hexbin) of predicted risk")
    plt.tight_layout()
    plt.savefig("geo_hexbin_risk.png")
    plt.show()

    print("\nSaved plots: roc_curve.png, pr_curve.png, confusion_matrix.png, 24h_risk_curve.png, hour_dow_heatmap.png, geo_hexbin_risk.png")

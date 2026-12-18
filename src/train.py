import hashlib

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CSV_YOLU = "data/raw/ai4i2020.csv"
MLFLOW_URI = "http://127.0.0.1:5000"
MODEL_ADI = "predictive-maintenance-rf"

# ---------- Veri hazirlama (API'deki on isleme ile BIREBIR ayni) ----------
df = pd.read_csv(CSV_YOLU)
df.columns = [
    "udi", "product_id", "type", "air_temperature", "process_temperature",
    "rotational_speed", "torque", "tool_wear", "machine_failure",
    "twf", "hdf", "pwf", "osf", "rnf",
]
df["type"] = df["type"].map({"L": 0, "M": 1, "H": 2})
df["power_w"] = df["torque"] * df["rotational_speed"] * (2 * np.pi / 60)
df["temp_diff_k"] = df["process_temperature"] - df["air_temperature"]

X = df[["type", "air_temperature", "process_temperature", "rotational_speed",
        "torque", "tool_wear", "power_w", "temp_diff_k"]]
y = df["machine_failure"]

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Egitim:", x_train.shape, "Test:", x_test.shape, "Test ariza sayisi:", int(y_test.sum()))

with open(CSV_YOLU, "rb") as f:
    data_md5 = hashlib.md5(f.read()).hexdigest()

# ---------- MLflow ----------
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("predictive-maintenance")


def kaydet(run_adi, n_estimators, max_depth, class_weight):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            class_weight=class_weight, random_state=42, n_jobs=-1)),
    ])
    model.fit(x_train, y_train)
    with mlflow.start_run(run_name=run_adi):
        y_pred = model.predict(x_test)
        metrikler = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }
        mlflow.log_params({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "class_weight": class_weight,
        })
        mlflow.log_metrics(metrikler)
        mlflow.set_tag("data_md5", data_md5)
        bilgi = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=x_test.head(5),
            registered_model_name=MODEL_ADI,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    print(run_adi, {k: round(float(v), 3) for k, v in metrikler.items()})
    return str(bilgi.registered_model_version)


v_a = kaydet("RF_A_f1_registry", 200, 20, None)
v_b = kaydet("RF_B_Recall_registry", 200, 10, "balanced")

client = MlflowClient()
client.set_registered_model_alias(MODEL_ADI, "champion", v_a)
client.set_registered_model_alias(MODEL_ADI, "challenger", v_b)
print(f"Tamam: v{v_a} @champion, v{v_b} @challenger")
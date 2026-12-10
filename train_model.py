from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "masini_sh.csv"
MODEL_PATH = BASE_DIR / "models" / "model_auto.pkl"

NUM_COLS = ["an_fabricatie", "kilometraj", "capacitate_cm3", "putere_cp"]
CAT_COLS = ["marca", "combustibil", "transmisie", "model"]
INR_TO_EUR = 1.0 / 90.0


def main():
    """Train a RandomForestRegressor pipeline on numeric and categorical car features."""
    df = pd.read_csv(DATA_PATH).dropna(subset=NUM_COLS + ["marca", "combustibil", "transmisie", "pret"]).copy()
    df["model"] = df["model"].fillna("") if "model" in df.columns else ""

    for col in CAT_COLS:
        df[col] = df[col].astype(str).str.strip()

    df = df.drop_duplicates(subset=NUM_COLS + CAT_COLS + ["pret"])

    X = df[NUM_COLS + CAT_COLS]
    y = df["pret"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Antrenăm atât cu modelul specificat, cât și cu model="" (opțional)
    X_train_aug = pd.concat([X_train, X_train.assign(model="")], ignore_index=True)
    y_train_aug = pd.concat([y_train, y_train], ignore_index=True)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)),
        ]
    )

    pipeline.fit(X_train_aug, y_train_aug)
    preds_with = pipeline.predict(X_test)
    preds_without = pipeline.predict(X_test.assign(model=""))

    r2_with = r2_score(y_test, preds_with)
    mae_with = mean_absolute_error(y_test * INR_TO_EUR, preds_with * INR_TO_EUR)
    r2_without = r2_score(y_test, preds_without)
    mae_without = mean_absolute_error(y_test * INR_TO_EUR, preds_without * INR_TO_EUR)
    print(f"Cu model   -> R2: {r2_with:.4f} | MAE: {mae_with:.0f} EUR")
    print(f"Fără model -> R2: {r2_without:.4f} | MAE: {mae_without:.0f} EUR")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model salvat în {MODEL_PATH}")


if __name__ == "__main__":
    main()
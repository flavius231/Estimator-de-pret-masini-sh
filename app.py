import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_auto.pkl"
DATA_PATH = BASE_DIR / "data" / "masini_sh.csv"

# Setul de date original (Car details v3.csv) are prețurile în INR;
# convertim în EUR (1 EUR ≈ 90 INR) și rotunjim la număr întreg.
INR_TO_EUR = 1.0 / 90.0
SAMPLE_SIZE = 100

CHART_SPECS = (
    ("general", "General", "0 – 100.000 €", 0, 100_000, 42),
    ("low", "Low Price", "0 – 10.000 €", 0, 10_000, 101),
    ("mid", "Mid Price", "10.000 – 30.000 €", 10_000, 30_000, 102),
    ("high", "High Price", "30.000 – 50.000 €", 30_000, 50_000, 103),
    ("luxury", "Luxury", "Peste 50.000 €", 50_000, None, 104),
)

FEATURE_FIELDS = (
    ("an_fabricatie", "An fabricație", int, 1990, 2026, True),
    ("kilometraj", "Kilometraj", int, 0, 1_000_000, True),
    ("capacitate_cm3", "Capacitate cilindrică (cm³)", float, 0, 5000, False),
    ("putere_cp", "Putere (CP)", float, 0, 800, False),
)

CAT_FIELDS = (
    ("marca", "Marcă"),
    ("combustibil", "Combustibil"),
    ("transmisie", "Transmisie"),
)

NUM_COLS = [field[0] for field in FEATURE_FIELDS]
CAT_COLS = [field[0] for field in CAT_FIELDS]
ALL_COLS = NUM_COLS + CAT_COLS
MODEL_COLS = ALL_COLS + ["model"]

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Lipsește modelul {MODEL_PATH}. Rulează mai întâi 'python train_model.py'.")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Lipsește setul de date {DATA_PATH}. Rulează mai întâi 'python converteste.py'.")

model = joblib.load(MODEL_PATH)


def _to_eur_int(amount_inr: float) -> int:
    """Converteste din INR in EUR si rotunjeste ."""
    return max(0, int(round(amount_inr * INR_TO_EUR)))


def _format_eur(amount_eur: int) -> str:
    """Formatează o sumă întreagă în EUR, folosind punctul ca separator pentru mii și simbolul €."""
    return f"{amount_eur:,}".replace(",", ".") + " €"


def _load_dataset_and_charts():
    """Pregateste datele statistice si pentru formular si pentru cele 5 grafice ."""
    df = pd.read_csv(DATA_PATH).dropna(subset=ALL_COLS + ["pret"]).copy()
    df["model"] = df["model"].fillna("") if "model" in df.columns else ""

    for col in CAT_COLS + ["model"]:
        df[col] = df[col].astype(str).str.strip()

    df["_real_eur"] = [_to_eur_int(val) for val in df["pret"].to_numpy(dtype=float)]
    cat_options = {col: sorted(df[col].unique().tolist()) for col in CAT_COLS}
    brand_models = {
        str(marca): sorted([m for m in grp["model"].unique().tolist() if m])
        for marca, grp in df.groupby("marca")
    }

    charts = {}
    used_indices = set()

    GENERAL_STRATA = (
        (0, 10_000, 15),
        (10_000, 20_000, 15),
        (20_000, 30_000, 15),
        (30_000, 40_000, 15),
        (40_000, 50_000, 14),
        (50_000, 60_000, 14),
        (60_000, 70_000, 10),
        (70_000, 100_000, 2),
    )

    for key, label, desc, min_eur, max_eur, seed in CHART_SPECS:
        if key == "general":
            parts = []
            for s_min, s_max, n_take in GENERAL_STRATA:
                s_mask = df["_real_eur"] > s_min if s_min > 0 else df["_real_eur"] >= 0
                s_mask &= df["_real_eur"] <= s_max
                avail = df[s_mask]
                if len(avail) > 0:
                    parts.append(avail.sample(n=min(n_take, len(avail)), random_state=seed))
            subset = df[df["_real_eur"] <= 100_000]
            sample_df = (
                pd.concat(parts).sample(frac=1, random_state=seed)
                if parts
                else subset.iloc[0:0]
            )
        else:
            mask = pd.Series(True, index=df.index)
            if min_eur is not None:
                mask &= df["_real_eur"] > min_eur if min_eur > 0 else df["_real_eur"] >= 0
            if max_eur is not None:
                mask &= df["_real_eur"] <= max_eur

            subset = df[mask]
            unused = subset.drop(index=used_indices, errors="ignore")
            pool = unused if len(unused) >= SAMPLE_SIZE else subset
            sample_df = (
                pool.sample(n=min(SAMPLE_SIZE, len(pool)), random_state=seed)
                if len(pool) > 0
                else pool
            )

        used_indices.update(sample_df.index.tolist())

        if len(sample_df) > 0:
            raw_preds = model.predict(sample_df[MODEL_COLS])
            real_eur = sample_df["_real_eur"].to_numpy(dtype=int)
            pred_eur = np.array([_to_eur_int(val) for val in raw_preds], dtype=int)
            abs_err = np.abs(pred_eur - real_eur)
            mae_eur = int(round(float(np.mean(abs_err))))
            mape_pct = float(np.mean(abs_err / np.maximum(real_eur, 1)) * 100.0)
            points = [
                {
                    "marca": str(marca),
                    "model": str(car_model),
                    "an": int(an),
                    "real": int(r),
                    "estimat": int(p),
                }
                for marca, car_model, an, r, p in zip(
                    sample_df["marca"],
                    sample_df["model"],
                    sample_df["an_fabricatie"],
                    real_eur,
                    pred_eur,
                )
            ]
        else:
            mae_eur, mape_pct, points = 0, 0.0, []

        unique_count = len({(pt["real"], pt["estimat"]) for pt in points})

        charts[key] = {
            "key": key,
            "label": label,
            "desc": desc,
            "count": len(sample_df),
            "unique_count": unique_count,
            "total_in_tier": len(subset),
            "mae": f"{_format_eur(mae_eur)} ({mape_pct:.1f}%)",
            "points": points,
        }

    return cat_options, brand_models, charts


CAT_OPTIONS, BRAND_MODELS, CHARTS = _load_dataset_and_charts()


def _parse_features(form):
    """Analizează și validează datele de intrare numerice și categorice sub forma unui DataFrame cu un singur rând."""
    row = {}
    for field_name, label, caster, min_val, max_val, min_inclusive in FEATURE_FIELDS:
        raw_value = (form.get(field_name) or "").strip()
        if not raw_value:
            raise ValueError(f"Câmpul '{label}' este obligatoriu.")
        try:
            num = caster(raw_value)
        except ValueError as exc:
            raise ValueError(f"Valoare invalidă pentru '{label}'. Introdu un număr valid.") from exc

        if not math.isfinite(num):
            raise ValueError(f"Valoare invalidă pentru '{label}'.")
        if min_inclusive and num < min_val:
            raise ValueError(f"Câmpul '{label}' trebuie să fie cel puțin {min_val:,}.".replace(",", "."))
        if not min_inclusive and num <= min_val:
            raise ValueError(f"Câmpul '{label}' trebuie să fie mai mare decât {min_val}.")
        if num > max_val:
            raise ValueError(f"Câmpul '{label}' poate fi cel mult {max_val:,}.".replace(",", "."))

        row[field_name] = num

    for field_name, label in CAT_FIELDS:
        val = (form.get(field_name) or "").strip()
        if not val:
            raise ValueError(f"Câmpul '{label}' este obligatoriu.")
        if val not in CAT_OPTIONS[field_name]:
            raise ValueError(f"Valoare invalidă pentru '{label}'.")
        row[field_name] = val

    car_model = (form.get("model") or "").strip()
    if car_model and car_model not in BRAND_MODELS.get(row["marca"], []):
        raise ValueError("Modelul selectat nu este valid pentru marca aleasă.")
    row["model"] = car_model

    return pd.DataFrame([row], columns=MODEL_COLS)


def _render_page(pret_estimat=None, error=None, form_data=None):
    """Afișează pagina principală, împreună cu opțiunile din meniurile derulante și cele 5 grafice de comparație.."""
    return render_template(
        "index.html",
        pret_estimat=pret_estimat,
        error=error,
        form_data=form_data or {},
        cat_options=CAT_OPTIONS,
        brand_models=BRAND_MODELS,
        charts=CHARTS,
    )


@app.route("/", methods=["GET"])
def index():
    """Afișează formularul principal de predicție."""
    return _render_page()


@app.route("/predict", methods=["POST"])
def predict():
    """Validate form inputs and return the predicted car price in EUR."""
    form_data = request.form.to_dict()
    try:
        features_df = _parse_features(request.form)
        raw_prediction = float(model.predict(features_df)[0])
        predicted_eur = _to_eur_int(raw_prediction)
        return _render_page(pret_estimat=_format_eur(predicted_eur), form_data=form_data)
    except ValueError as exc:
        return _render_page(error=str(exc), form_data=form_data), 400
    except Exception:
        app.logger.exception("Eroare neașteptată la calcularea predicției")
        return _render_page(
            error="A apărut o eroare la calcularea predicției. Verifică datele introduse.",
            form_data=form_data,
        ), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode)

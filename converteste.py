from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "Car details v3.csv"
OUT_PATH = BASE_DIR / "data" / "masini_sh.csv"


def numar(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def main():
    raw = pd.read_csv(RAW_PATH)
    clean_name = raw["name"].astype(str).str.strip()

    df = pd.DataFrame({
        "an_fabricatie": pd.to_numeric(raw["year"], errors="coerce"),
        "kilometraj": pd.to_numeric(raw["km_driven"], errors="coerce"),
        "capacitate_cm3": numar(raw["engine"]),
        "putere_cp": (numar(raw["max_power"]) * 1.01387).round(),  # bhp -> CP
        "marca": clean_name.str.split().str[0].str.strip(),
        "model": clean_name.str.split(n=1).str[1].fillna("").str.strip(),
        "combustibil": raw["fuel"].astype(str).str.strip(),
        "transmisie": raw["transmission"].astype(str).str.strip(),
        "pret": pd.to_numeric(raw["selling_price"], errors="coerce"),
    }).dropna()

    # Eliminăm valorile invalide (ex. 0 CP, 0 cm3, preț <= 0) și duplicatele
    df = df[
        (df["an_fabricatie"] >= 1990)
        & (df["kilometraj"] >= 0)
        & (df["capacitate_cm3"] > 0)
        & (df["putere_cp"] > 0)
        & (df["pret"] > 0)
    ].drop_duplicates()

    df["an_fabricatie"] = df["an_fabricatie"].astype(int)
    df["kilometraj"] = df["kilometraj"].astype(int)
    df["putere_cp"] = df["putere_cp"].astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(df.head())
    print("Total rânduri curate:", len(df))


if __name__ == "__main__":
    main()
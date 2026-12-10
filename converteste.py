import pandas as pd

raw = pd.read_csv("data/Car details v3.csv")


def numar(col):
    return pd.to_numeric(raw[col].str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


df = pd.DataFrame({
    "an_fabricatie": raw["year"],
    "kilometraj": raw["km_driven"],
    "capacitate_cm3": numar("engine"),
    "putere_cp": (numar("max_power") * 1.01387).round(),  # bhp -> CP
    "marca": raw["name"].str.split().str[0],
    "model": raw["name"].str.split(n=1).str[1].fillna(""),
    "combustibil": raw["fuel"],
    "transmisie": raw["transmission"],
    "pret": raw["selling_price"],
}).dropna()

df.to_csv("data/masini_sh.csv", index=False)
print(df.head())
print("Total rânduri curate:", len(df))
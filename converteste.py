import pandas as pd

raw = pd.read_csv("data/Car details v3.csv")

def numar(col):
    return pd.to_numeric(raw[col].str.extract(r"(\d+\.?\d*)")[0], errors="coerce")

df = pd.DataFrame({
    "an_fabricatie": raw["year"],
    "kilometraj": raw["km_driven"],
    "capacitate_cm3": numar("engine"),
    "putere_cp": (numar("max_power") * 1.01387).round(),  # bhp -> CP
    "pret": raw["selling_price"],
})
df.to_csv("data/masini_sh.csv", index=False)
print(df.head())
print(df.isnull().sum())
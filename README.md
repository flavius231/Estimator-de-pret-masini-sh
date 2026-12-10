# 🚗 Estimator de Preț pentru Mașini Second-Hand

Aplicație web dezvoltată cu **Flask** și **scikit-learn** care estimează prețul în **EUR** (rotunjit la număr întreg) al unui autoturism second-hand pe baza caracteristicilor sale tehnice și de identificare.

Proiectul utilizează un pipeline de Machine Learning (`StandardScaler` + `OneHotEncoder` + `RandomForestRegressor`) antrenat pe 8 caracteristici și include o interfață web interactivă cu grafice comparative pe 5 categorii de preț.

---

## 📁 Structura proiectului

```text
├── data/
│   ├── Car details v3.csv   # Setul de date brut (prețuri în INR)
│   └── masini_sh.csv        # Setul de date curățat (generat de converteste.py)
├── models/
│   └── model_auto.pkl       # Modelul ML antrenat și serializat (generat de train_model.py)
├── templates/
│   └── index.html           # Interfața web Flask + grafice interactive HTML5 Canvas
├── converteste.py           # Script de curățare și pregătire a datelor
├── train_model.py           # Script de antrenare și evaluare a modelului ML
├── app.py                   # Serverul web Flask
├── requirements.txt         # Librăriile Python necesare
└── README.md                # Documentația proiectului
```

---

## ⚙️ Cerințe preliminare

* **Python 3.10+** instalat pe sistem
* **pip** (managerul de pachete Python)
* **Git LFS** (opțional, doar dacă descarci fișierul `.pkl` direct din repository fără a-l reantrena local)

---

## 🛠️ Instalare (Pas cu pas)

### 1. Clonează sau descarcă proiectul
Deschide un terminal (Command Prompt, PowerShell, Git Bash sau terminalul din VS Code) în folderul proiectului.

### 2. Creează și activează un mediu virtual (Recomandat)
Crearea unui mediu virtual evită conflictele între versiunile librăriilor din sistem.

* **Pe Windows (PowerShell / CMD):**
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```

* **Pe Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Instalează librăriile din `requirements.txt`
Cu mediul virtual activat, rulează comanda:
```bash
pip install -r requirements.txt
```

*(Dacă primești eroare că `pip` nu este recunoscut, folosește `python -m pip install -r requirements.txt`.)*

---

## ▶️ Cum se rulează proiectul

Rulează scripturile în **această ordine** din folderul principal al proiectului:

### Pasul 1: Curățarea și pregătirea datelor
Extrage valorile numerice (capacitate cilindrică, putere convertită din `bhp` în `CP`), separă marca și modelul și generează `data/masini_sh.csv`:
```bash
python converteste.py
```

### Pasul 2: Antrenarea modelului Machine Learning
Antrenează pipeline-ul `RandomForestRegressor` (inclusiv pentru cazul în care modelul mașinii este lăsat necompletat) și salvează fișierul `models/model_auto.pkl`:
```bash
python train_model.py
```

### Pasul 3: Pornirea aplicației web Flask
```bash
python app.py
```

După pornire, deschide browserul și accesează adresa afișată în terminal:
👉 **`http://127.0.0.1:5000`**

---

## ⚡ Rulare rapidă (o singură comandă)

Dacă vrei să execuți toți cei 3 pași consecutiv într-o singură linie:

* **Windows (CMD / Git Bash) sau Linux / macOS:**
  ```bash
  python converteste.py && python train_model.py && python app.py
  ```

* **Windows (PowerShell):**
  ```powershell
  python converteste.py; python train_model.py; python app.py
  ```

---

## 📊 Caracteristici și Validare

Aplicația acceptă următoarele câmpuri de intrare:
1. **An fabricație:** între `1990` și `2026`
2. **Kilometraj:** între `0` și `1.000.000` km
3. **Capacitate cilindrică:** mai mare decât `0` și maxim `5.000` cm³
4. **Putere:** mai mare decât `0` și maxim `800` CP
5. **Marcă:** selectată din lista mărcilor disponibile în setul de date
6. **Model:** opțional (populat dinamic în funcție de marca aleasă)
7. **Combustibil:** *Diesel, Petrol, CNG, LPG*
8. **Transmisie:** *Manual, Automatic*

> **Notă:** Prețurile originale din `Car details v3.csv` sunt exprimate în rupii indiene (INR) și sunt convertite automat în euro folosind rata `1 EUR = 90 INR`.
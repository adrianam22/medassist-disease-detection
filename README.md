# 🩺 MedAssist - Machine Learning Disease Detection

**MedAssist** este o aplicație bazată pe Machine Learning creată pentru detectarea și diagnosticarea afecțiunilor medicale pe baza simptomelor și a datelor clinice.

---

## 📊 Date și Modele Machine Learning

* **Dataset:** Proiectul utilizează setul de date **DDXPlus**, un dataset sintetic medical complex conceput pentru diagnosticarea automată pe baza simptomelor și dovezilor clinice.
* **Modelul Selectat:** **TabNet** – ales ca model principal datorită performanțelor superioare obținute în urma procesului de evaluare comparativă.
* **Modele Comparate:** Arhitectura TabNet a fost evaluată comparativ alături de **XGBoost** și un **MLP (Multi-Layer Perceptron)**, dovedindu-se cea mai eficientă opțiune pentru structura datelor din DDXPlus.

---

## 🛠️ Tehnologii și Cerințe de Sistem

Pentru a rula această aplicație, ai nevoie de următoarele cerințe preliminare:

* **Mediu de dezvoltare recomandat:** PyCharm (Community sau Professional Edition)
* **Limbaj de programare:** Python 3.14

### Librării principale utilizate:
* **Interfață Utilizator:** `Streamlit` (1.57.0)
* **Machine Learning & Deep Learning:** `pytorch-tabnet` (4.1.0), `PyTorch` (2.12.0), `XGBoost` (3.2.0), `Scikit-Learn` (1.8.0)
* **Procesare de date:** `Pandas` (3.0.2), `NumPy` (2.4.4)
* **API & Backend:** `FastAPI` (0.136.1), `Uvicorn` (0.46.0)

---

## 🚀 Ghid de Instalare și Rulare

Urmează pașii de mai jos pentru a configura și rula proiectul local:

### 1. Clonarea repository-ului
Deschide terminalul și clonează proiectul:
```bash
git clone [https://github.com/adrianam22/medassist-disease-detection.git](https://github.com/adrianam22/medassist-disease-detection.git)
cd medassist-disease-detection

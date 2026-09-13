"""
Preprocesare dataset DDXPlus pentru antrenarea
=====================================================
Ce face acest script:
  1. Citeste 200.000 de randuri din release_train_patients.csv
  2. Parseaza campul EVIDENCES din string in lista Python
  3. Transforma fiecare simptom intr-o coloana 0/1
  4. Encodeaza PATHOLOGY (numele bolii) intr-un numar (0-48)
  5. Salveaza rezultatul ca CSV curat gata de antrenat
  6. Salveaza LabelEncoder ca sa putem converti numarul inapoi la nume
"""

import ast
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

DATA_DIR = r"E:\Documente\LICENTA\MedAssist\data\\"
N_RANDURI = 200_000

print("Prepocesare setului de date DDXPlus")

# Fisierul release_evidences.json ne spune:
#   - ce cod are fiecare simptom (ex: "E_91")
#   - ce tip e (B = binar, C = categorial, M = multi-choice)
#   - ce valori posibile are (pentru C si M)
print("\n Citire release_evidences.json ...")
with open(DATA_DIR + "release_evidences.json", encoding="utf-8") as f:
    evidences = json.load(f)

# Construim lista tuturor coloanelor posibile
# - simptomele binare devin direct "E_X"
# - simptomele categoriale/multi-choice devin "E_X_V_Y" (cate una per valoare)
coloane_simptome = []

for cod, info in evidences.items():
    tip = info.get("data_type", "B")
    if tip == "B":
        # Binar: o singura coloana
        coloane_simptome.append(cod)
    else:
        # Categorial sau Multi-choice: cate o coloana per valoare posibila
        valori_posibile = info.get("possible-values", [])
        for val in valori_posibile:
            coloane_simptome.append(f"{cod}_{val}")

print(f" Coloane simptome generate: {len(coloane_simptome)}")

print(f"\n Citire {N_RANDURI:,} randuri din CSV ...")
df = pd.read_csv(
    DATA_DIR + "release_train_patients.csv",
    nrows=N_RANDURI
)
print(f"    Randuri citite: {len(df):,}")
print(f"    Coloane originale: {list(df.columns)}")

# Campul EVIDENCES e stocat ca text: "['E_91', 'E_54_@_V_161']"
# ast.literal_eval() il transforma in lista Python reala
print("\n Parsare camp EVIDENCES ...")

def parseaza_evidences(text):
    try:
        return ast.literal_eval(text)
    except Exception:
        return []

df["EVIDENCES_PARSED"] = df["EVIDENCES"].apply(parseaza_evidences)

#din lista de simptome a fiecarui pacient ("E_91", "E_54_@_V_161") construim un vector cu 0 peste tot, si 1
# doar la pozitiile simptomelor pe care pacientul chiar le are
print("\n Constructie matrice simptome ...")

# dictionar simptom - index de coloana, ca sa gasim rapid unde punem 1
index_coloana = {col: i for i, col in enumerate(coloane_simptome)}

# pornim cu o matrice plina de zerouri: (nr. pacienti, nr. simptome)
matrice = np.zeros((len(df), len(coloane_simptome)), dtype=np.int8)

for i, lista_ev in enumerate(df["EVIDENCES_PARSED"]):
    for cod_brut in lista_ev:
        # Normalizam codul:
        # "E_91"         -> "E_91"           (binar, ramane la fel)
        # "E_54_@_V_161" -> "E_54_V_161"     (scoatem @)
        cod_normalizat = cod_brut.replace("_@_", "_")

        # Setam 1 pe pozitia corespunzatoare
        if cod_normalizat in index_coloana:
            matrice[i, index_coloana[cod_normalizat]] = 1

    # Progres la fiecare 50.000 randuri
    if (i + 1) % 50_000 == 0:
        print(f"    Procesat: {i+1:,} / {len(df):,} randuri")

print(f"    Dimensiune matrice finala: {matrice.shape}")

# Transformam numele bolii in numar: "Pneumonia" -> 27
# Salvam encoder-ul ca sa putem face conversia inversa in aplicatie
print("\n Encodare etichete PATHOLOGY ...")

label_enc = LabelEncoder()
y = label_enc.fit_transform(df["PATHOLOGY"])

print(f"    Numar boli unice: {len(label_enc.classes_)}")
print(f"    Primele 5 boli: {list(label_enc.classes_[:5])}")

# Salvam encoder-ul - pentru aplicatia Streamlit
with open(DATA_DIR + "label_encoder.pkl", "wb") as f:
    pickle.dump(label_enc, f)
print(f"    Encoder salvat: {DATA_DIR}label_encoder.pkl")

# Salvam si lista coloanelor - pentru a construi vectorul in aplicatie
with open(DATA_DIR + "feature_columns.pkl", "wb") as f:
    pickle.dump(coloane_simptome, f)
print(f"    Coloane salvate: {DATA_DIR}feature_columns.pkl")

df_final = pd.DataFrame(matrice, columns=coloane_simptome)
df_final["AGE"]       = df["AGE"].values
df_final["SEX"]       = (df["SEX"] == "M").astype(int)  # M=1, F=0
df_final["PATHOLOGY"] = y

df_final.to_csv(DATA_DIR + "train_patients.csv", index=False)

print("Preprocesare finalizata!")
print(f"  Fisier salvat : {DATA_DIR}train_patients.csv")
print(f"  Dimensiune    : {df_final.shape[0]:,} randuri x {df_final.shape[1]} coloane")
print(f"  Coloane       : {len(coloane_simptome)} simptome + AGE + SEX + PATHOLOGY")
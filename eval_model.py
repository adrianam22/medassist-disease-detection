import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from pytorch_tabnet.tab_model import TabNetClassifier
import os

DATA_DIR  = r"E:\Documente\LICENTA\MedAssist\data\\"
MODEL_DIR = r"E:\Documente\LICENTA\MedAssist\modele\\"

#incarcare model
model = TabNetClassifier()
model.load_model(os.path.join(MODEL_DIR, "tabnet_model.zip"))

with open(DATA_DIR + "label_encoder.pkl", "rb") as f:
    label_enc = pickle.load(f)

with open(DATA_DIR + "feature_columns.pkl", "rb") as f:
    feat_cols = pickle.load(f)

#incarcare set de test
df_test = pd.read_csv(DATA_DIR + "test_patients.csv")
X_test  = df_test.drop(columns=["PATHOLOGY"]).values.astype(np.float32)
y_test  = df_test["PATHOLOGY"].values
print(f"  Test: {X_test.shape}")

#evaluare pe test complet
y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
f1     = f1_score(y_test, y_pred, average="weighted")

print(f"\nEvaluare pe setul de test COMPLET (~20 simptome/pacient):")
print(f"  Accuracy : {acc*100:.2f}%")
print(f"  F1-score : {f1*100:.2f}%")

#Evaluare pe subseturi mici
print(f"\nEvaluare pe subseturi de simptome:")

def augmenteaza_subset(df, n_simptome, seed_offset=0):
    rng = np.random.RandomState(42 + seed_offset)
    X   = df[feat_cols].values.astype(np.int8)
    out = np.zeros_like(X)
    for i in range(len(X)):
        activi = np.where(X[i] > 0)[0]
        if len(activi) <= n_simptome:
            out[i] = X[i]
        else:
            alesi = rng.choice(activi, size=n_simptome, replace=False)
            out[i, alesi] = 1
    return out, df['AGE'].values, df['SEX'].values, df['PATHOLOGY'].values

rezultate_subseturi = {}
for k in [3, 5, 8, 12]:
    Xk, agek, sexk, _ = augmenteaza_subset(df_test, k, seed_offset=999)
    X_test_k = np.column_stack([
        Xk.astype(np.float32),
        agek.astype(np.float32),
        sexk.astype(np.float32)
    ])
    y_pred_k = model.predict(X_test_k)
    acc_k    = accuracy_score(y_test, y_pred_k)
    rezultate_subseturi[k] = acc_k
    print(f"  {k:2d} simptome  ->  Accuracy: {acc_k*100:.2f}%")
    del Xk, X_test_k

print(f"\nRaport detaliat per boala (test complet):")
raport = classification_report(
    y_test, y_pred,
    target_names = label_enc.classes_,
    digits       = 3
)
print(raport)

with open(MODEL_DIR + "raport_evaluare.txt", "w", encoding="utf-8") as f:
    f.write("Model: TabNet cu Symptom Dropout Augmentation\n")
    f.write(f"Best val_accuracy (epoca 41): 96.557%\n\n")
    f.write(f"Accuracy  (test complet): {acc*100:.2f}%\n")
    f.write(f"F1-score  (test complet): {f1*100:.2f}%\n\n")
    f.write("Accuracy pe subseturi mici:\n")
    for k, acc_k in rezultate_subseturi.items():
        f.write(f"  {k} simptome: {acc_k*100:.2f}%\n")
    f.write("\n")
    f.write(raport)

print(f"\nRaport salvat: {MODEL_DIR}raport_evaluare.txt")

print("\nCalcul feature importances (sample 5000 randuri) ...")
try:
    idx_sample = np.random.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
    importanta = model._compute_feature_importances(X_test[idx_sample])

    feat_all = feat_cols + ["AGE", "SEX"]
    df_imp = pd.DataFrame({"simptom": feat_all, "importanta": importanta})
    df_imp = df_imp.sort_values("importanta", ascending=False)
    df_imp.to_csv(MODEL_DIR + "feature_importance.csv", index=False)
    print(f"Feature importance salvat: {MODEL_DIR}feature_importance.csv")
    print("\nTop 10 simptome cele mai importante:")
    print(df_imp.head(10).to_string(index=False))
except Exception as e:
    print(f"Feature importances nu s-au putut calcula: {e}")
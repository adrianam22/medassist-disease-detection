
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

DATA_DIR = r"E:\Documente\LICENTA\MedAssist\data\\"
MODEL_DIR = r"E:\Documente\LICENTA\MedAssist\modele\\"
os.makedirs(MODEL_DIR, exist_ok=True)

#date
df_train = pd.read_csv(DATA_DIR + "train_patients.csv")
df_val = pd.read_csv(DATA_DIR + "validate_patients.csv")
df_test = pd.read_csv(DATA_DIR + "test_patients.csv")

feat_cols = [c for c in df_train.columns if c not in ["PATHOLOGY", "AGE", "SEX"]]

X_train_np = df_train.drop(columns=["PATHOLOGY"]).values.astype(np.float32)
y_train_np = df_train["PATHOLOGY"].values

X_val_np = df_val.drop(columns=["PATHOLOGY"]).values.astype(np.float32)
y_val_np = df_val["PATHOLOGY"].values

X_test = df_test.drop(columns=["PATHOLOGY"]).values.astype(np.float32)
y_test = df_test["PATHOLOGY"].values

with open(DATA_DIR + "label_encoder.pkl", "rb") as f:
    label_enc = pickle.load(f)

# XGBoost si MLP au nevoie de etichete numerice 0..N-1 separate,
# ca sa nu depindem de encoder-ul salvat pentru TabNet
le_num = LabelEncoder()
y_train_enc = le_num.fit_transform(y_train_np)
y_val_enc = le_num.transform(y_val_np)
y_test_enc = le_num.transform(y_test)

N_CLASE = len(label_enc.classes_)
N_FEATURES = X_test.shape[1]

print(f"Train {len(X_train_np):,} | Validare {len(X_val_np):,} | Test {len(X_test):,}")
print(f"Features {N_FEATURES} | Boli {N_CLASE}")


# SUBSETURI DE TEST (simuleaza un utilizator cu putine simptome)
def augmenteaza_subset(df, n_simptome, seed_offset=0):
    rng = np.random.RandomState(42 + seed_offset)
    X = df[feat_cols].values.astype(np.int8)
    out = np.zeros_like(X)
    for i in range(len(X)):
        activi = np.where(X[i] > 0)[0]
        if len(activi) <= n_simptome:
            out[i] = X[i]
        else:
            alesi = rng.choice(activi, size=n_simptome, replace=False)
            out[i, alesi] = 1
    X_result = np.column_stack([
        out.astype(np.float32),
        df["AGE"].values.astype(np.float32),
        df["SEX"].values.astype(np.float32),
    ])
    return X_result, df["PATHOLOGY"].values


subseturi_test = {k: augmenteaza_subset(df_test, k, seed_offset=999) for k in [3, 5, 8, 12]}


def evalueaza(predict_fn, nume, varianta="default"):
    #Ruleaza un model pe testul complet si pe fiecare subset, si aduna rezultatele intr-un dictionar
    rez = {"model": nume, "varianta": varianta}
    y_pred = predict_fn(X_test)
    rez["acc_complet"] = round(accuracy_score(y_test, y_pred) * 100, 2)
    rez["f1_complet"] = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)
    for k, (Xk, yk) in subseturi_test.items():
        rez[f"acc_{k}sim"] = round(accuracy_score(yk, predict_fn(Xk)) * 100, 2)
    return rez


# XGBOOST
toate_rezultate = [
    {
        "model": "XGBoost", "varianta": "default",
        "acc_complet": 99.73, "f1_complet": 99.73,
        "acc_3sim": 47.90, "acc_5sim": 64.08, "acc_8sim": 78.37, "acc_12sim": 87.48,
        "timp_min": 45.1,
    },
    {
        "model": "XGBoost", "varianta": "fine-tuned",
        "acc_complet": 99.74, "f1_complet": 99.74,
        "acc_3sim": 48.97, "acc_5sim": 64.62, "acc_8sim": 78.67, "acc_12sim": 87.63,
        "timp_min": "—",
    },
]

print("\nXGBoost (rezultate din rularea anterioara):")
for rez in toate_rezultate:
    print(f"  {rez['model']} ({rez['varianta']}): {rez['acc_complet']}% complet, {rez['acc_3sim']}% la 3 simptome")


#MLP optimizat
class MLPOptimizat(nn.Module):
    #Retea feed-forward: 512 -> 256 -> 128 -> 64, cu BatchNorm si Dropout dupa fiecare strat

    def __init__(self, n_input, n_clase):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_input, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, n_clase),
        )

    def forward(self, x):
        return self.net(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nAntrenam MLP ({N_FEATURES} -> 512 -> 256 -> 128 -> 64 -> {N_CLASE}) pe {device}...")

train_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_train_np), torch.LongTensor(y_train_enc)),
    batch_size=2048, shuffle=True,
)
val_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_val_np), torch.LongTensor(y_val_enc)),
    batch_size=2048, shuffle=False,
)

mlp = MLPOptimizat(N_FEATURES, N_CLASE).to(device)
optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
criterion = nn.CrossEntropyLoss()

MAX_EPOCHS = 80
PATIENCE = 10
best_val_acc = 0.0
patience_cnt = 0
best_weights = None

t0 = time.time()
for epoch in range(1, MAX_EPOCHS + 1):
    mlp.train()
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(mlp(Xb), yb)
        loss.backward()
        optimizer.step()

    mlp.eval()
    preds_val = []
    with torch.no_grad():
        for Xb, _ in val_loader:
            preds_val.extend(mlp(Xb.to(device)).argmax(dim=1).cpu().numpy())
    val_acc = accuracy_score(y_val_enc, preds_val) * 100
    scheduler.step(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_weights = {k: v.clone() for k, v in mlp.state_dict().items()}
        patience_cnt = 0
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"Early stopping la epoca {epoch} (best val_acc: {best_val_acc:.2f}%)")
            break

t_mlp = time.time() - t0
mlp.load_state_dict(best_weights)
mlp.eval()
torch.save(best_weights, MODEL_DIR + "mlp_optimizat.pt")
print(f"MLP antrenat in {t_mlp / 60:.1f} minute, best val_accuracy {best_val_acc:.2f}%")


def predict_mlp(X_np):
    mlp.eval()
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_np)), batch_size=2048, shuffle=False)
    preds = []
    with torch.no_grad():
        for (Xb,) in loader:
            preds.extend(mlp(Xb.to(device)).argmax(dim=1).cpu().numpy())
    return le_num.inverse_transform(np.array(preds))


rez_mlp = evalueaza(predict_mlp, "MLP Optimizat", "PyTorch")
rez_mlp["timp_min"] = round(t_mlp / 60, 1)
toate_rezultate.append(rez_mlp)
print(f"MLP: {rez_mlp['acc_complet']}% complet, {rez_mlp['acc_3sim']}% la 3 simptome")


#TABNET
tabnet = TabNetClassifier()
tabnet.load_model(os.path.join(MODEL_DIR, "tabnet_model.zip"))

rez_tabnet = evalueaza(lambda X: tabnet.predict(X), "TabNet", "augmentat")
rez_tabnet["timp_min"] = "~240"
toate_rezultate.append(rez_tabnet)
print(f"TabNet: {rez_tabnet['acc_complet']}% complet, {rez_tabnet['acc_3sim']}% la 3 simptome")


# tabel comparativ
cols = ["model", "varianta", "acc_complet", "f1_complet", "acc_3sim", "acc_5sim", "acc_8sim", "acc_12sim", "timp_min"]
df_rez = pd.DataFrame(toate_rezultate)[cols]

cols_ro = {
    "model": "Model", "varianta": "Variantă",
    "acc_complet": "Acc. complet (%)", "f1_complet": "F1 (%)",
    "acc_3sim": "3 simpt. (%)", "acc_5sim": "5 simpt. (%)",
    "acc_8sim": "8 simpt. (%)", "acc_12sim": "12 simpt. (%)",
    "timp_min": "Timp (min)",
}

print("\nRezultate finale:")
print(df_rez.rename(columns=cols_ro).to_string(index=False))

csv_path = MODEL_DIR + "comparatie_modele.csv"
df_rez.to_csv(csv_path, index=False, encoding="utf-8-sig")

txt_path = MODEL_DIR + "comparatie_modele.txt"
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("COMPARATIE MODELE — MedAssist\n\n")
    f.write("Dataset  : DDXPlus\n")
    f.write(f"Patologii: {N_CLASE} | Features: {N_FEATURES}\n")
    f.write(f"Train    : {len(X_train_np):,} pacienti\n")
    f.write(f"Validare : {len(X_val_np):,} pacienti\n")
    f.write(f"Test     : {len(X_test):,} pacienti\n\n")
    f.write("Scenarii de testare:\n")
    f.write("  - Test complet   : ~20 simptome/pacient (setul original)\n")
    f.write("  - 3/5/8/12 simpt.: subseturi aleatorii, simuleaza\n")
    f.write("    utilizatorul real care introduce putine simptome\n\n")
    f.write(df_rez.rename(columns=cols_ro).to_string(index=False))
    f.write("\n\nCONCLUZII:\n")
    for col, label in [("acc_complet", "Test complet"), ("acc_3sim", "3 simptome"), ("acc_5sim", "5 simptome")]:
        df_num = df_rez.copy()
        df_num[col] = pd.to_numeric(df_num[col], errors="coerce")
        best = df_num.loc[df_num[col].idxmax()]
        f.write(f"Cel mai bun la {label}: {best['model']} ({best['varianta']}) — {best[col]}%\n")

print(f"\nCSV salvat: {csv_path}")
print(f"Raport salvat: {txt_path}")
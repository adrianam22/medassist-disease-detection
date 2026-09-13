import gc
import os
import pickle

import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

DATA_DIR = r"E:\Documente\LICENTA\MedAssist\data\\"
MODEL_DIR = r"E:\Documente\LICENTA\MedAssist\modele\\"
os.makedirs(MODEL_DIR, exist_ok=True)

SUBSETURI = [3, 5, 8, 12]   # cate simptome pastram in fiecare versiune augmentata
np.random.seed(42)

def augmenteaza_subset(df, feat_cols, n_simptome, seed_offset=0):
    #Pentru fiecare pacient, pastreaza doar n_simptome alese aleator dintre cele prezente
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
    return out, df["AGE"].values, df["SEX"].values, df["PATHOLOGY"].values

#date
df_train = pd.read_csv(DATA_DIR + "train_patients.csv")
df_val = pd.read_csv(DATA_DIR + "validate_patients.csv")
df_test = pd.read_csv(DATA_DIR + "test_patients.csv")

with open(DATA_DIR + "label_encoder.pkl", "rb") as f:
    label_enc = pickle.load(f)

feat_cols = [c for c in df_train.columns if c not in ["PATHOLOGY", "AGE", "SEX"]]

print(f"Train {len(df_train):,} | Validare {len(df_val):,} | Test {len(df_test):,}")
print(f"Simptome: {len(feat_cols)} | Boli: {len(label_enc.classes_)}")

# Pornim de la datele originale si adaugam cate o versiune redusa pentru fiecare k
X_parts = [df_train[feat_cols].values.astype(np.int8)]
age_parts = [df_train["AGE"].values]
sex_parts = [df_train["SEX"].values]
y_parts = [df_train["PATHOLOGY"].values]

for i, k in enumerate(SUBSETURI):
    Xk, agek, sexk, yk = augmenteaza_subset(df_train, feat_cols, k, seed_offset=i * 100)
    X_parts.append(Xk)
    age_parts.append(agek)
    sex_parts.append(sexk)
    y_parts.append(yk)

X_aug = np.concatenate(X_parts, axis=0)
age_aug = np.concatenate(age_parts, axis=0)
sex_aug = np.concatenate(sex_parts, axis=0)
y_aug = np.concatenate(y_parts, axis=0)

idx = np.random.RandomState(42).permutation(len(X_aug))
X_aug, age_aug, sex_aug, y_aug = X_aug[idx], age_aug[idx], sex_aug[idx], y_aug[idx]

print(f"Train augmentat: {len(X_aug):,} randuri ({len(SUBSETURI) + 1}x mai mare)")

# validarea primeste doar un subset mic (5 simptome), suficient pentru early stopping
Xv5, agev5, sexv5, yv5 = augmenteaza_subset(df_val, feat_cols, 5, seed_offset=200)
X_val_np = np.concatenate([df_val[feat_cols].values.astype(np.int8), Xv5])
age_val_np = np.concatenate([df_val["AGE"].values, agev5])
sex_val_np = np.concatenate([df_val["SEX"].values, sexv5])
y_val_np = np.concatenate([df_val["PATHOLOGY"].values, yv5])

idxv = np.random.RandomState(42).permutation(len(X_val_np))
X_val_np, age_val_np = X_val_np[idxv], age_val_np[idxv]
sex_val_np, y_val_np = sex_val_np[idxv], y_val_np[idxv]

del df_train, X_parts, age_parts, sex_parts, y_parts, Xv5, agev5, sexv5, yv5
gc.collect()

# matrice finale (simptome + varsta + sex)
X_train = np.column_stack([X_aug.astype(np.float32), age_aug.astype(np.float32), sex_aug.astype(np.float32)])
y_train = y_aug

X_val = np.column_stack([X_val_np.astype(np.float32), age_val_np.astype(np.float32), sex_val_np.astype(np.float32)])
y_val = y_val_np

X_test = df_test.drop(columns=["PATHOLOGY"]).values.astype(np.float32)
y_test = df_test["PATHOLOGY"].values

del X_aug, age_aug, sex_aug, y_aug, X_val_np, age_val_np, sex_val_np, y_val_np
gc.collect()

print(f"X_train {X_train.shape} (~{X_train.nbytes / 1e9:.1f} GB) | X_val {X_val.shape} | X_test {X_test.shape}")
#model si antrenare
model = TabNetClassifier(
    n_d=32,
    n_a=32,
    n_steps=5,
    gamma=1.3,
    n_independent=2,
    n_shared=2,
    momentum=0.02,
    clip_value=2.0,
    lambda_sparse=5e-4,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-3),
    scheduler_params={"step_size": 10, "gamma": 0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type="entmax",
    verbose=1,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_name=["val"],
    eval_metric=["accuracy"],
    max_epochs=150,
    patience=20,
    batch_size=2048,
    virtual_batch_size=256,
    num_workers=0,
    drop_last=False,
)

#evaluare
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

print(f"\nTest complet: accuracy {acc * 100:.2f}%, F1 {f1 * 100:.2f}%")

print("\nAccuracy pe subseturi mici (simuleaza un utilizator cu putine simptome):")
for k in SUBSETURI:
    Xk, agek, sexk, _ = augmenteaza_subset(df_test, feat_cols, k, seed_offset=999)
    X_test_k = np.column_stack([Xk.astype(np.float32), agek.astype(np.float32), sexk.astype(np.float32)])
    acc_k = accuracy_score(y_test, model.predict(X_test_k))
    print(f"  {k:2d} simptome -> {acc_k * 100:.2f}%")
    del Xk, X_test_k
    gc.collect()

raport = classification_report(y_test, y_pred, target_names=label_enc.classes_, digits=3)

with open(MODEL_DIR + "raport_evaluare.txt", "w", encoding="utf-8") as f:
    f.write("Model: TabNet cu Symptom Dropout Augmentation\n")
    f.write(f"Subseturi augmentare: {SUBSETURI}\n")
    f.write(f"Accuracy (test complet): {acc * 100:.2f}%\n")
    f.write(f"F1-score (test complet): {f1 * 100:.2f}%\n\n")
    f.write(raport)

print(f"Raport salvat: {MODEL_DIR}raport_evaluare.txt")

#salvare model
model.save_model(MODEL_DIR + "tabnet_model")
print(f"Model salvat: {MODEL_DIR}tabnet_model.zip")

feat_all = feat_cols + ["AGE", "SEX"]
df_imp = pd.DataFrame({"simptom": feat_all, "importanta": model.feature_importances_})
df_imp = df_imp.sort_values("importanta", ascending=False)
df_imp.to_csv(MODEL_DIR + "feature_importance.csv", index=False)

print(f"Feature importance salvat: {MODEL_DIR}feature_importance.csv")
print("\nTop 15 simptome dupa importanta:")
print(df_imp.head(15).to_string(index=False))
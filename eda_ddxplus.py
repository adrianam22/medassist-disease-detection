#EDA — Analiza exploratorie a datasetului DDXPlus
import ast
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_DIR = r"E:\Documente\LICENTA\MedAssist\data\\"
OUTPUT_DIR = r"E:\Documente\LICENTA\MedAssist\eda_output\\"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.family"] = "DejaVu Sans"

C_TRAIN, C_VALIDATE, C_TEST = "#2563EB", "#7C3AED", "#059669"
CULORI = [C_TRAIN, C_VALIDATE, C_TEST]
SETURI = {
    "Train": "release_train_patients.csv",
    "Validate": "release_validate_patients.csv",
    "Test": "release_test_patients.csv",
}

def count_evidences(ev_str):
    try:
        return len(ast.literal_eval(ev_str))
    except Exception:
        return 0

def inspecteaza_structura():
    with open(DATA_DIR + "release_evidences.json", encoding="utf-8") as f:
        evidences = json.load(f)
    with open(DATA_DIR + "release_conditions.json", encoding="utf-8") as f:
        conditions = json.load(f)

    print(f"\nTotal evidente (simptome + antecedente): {len(evidences)}")
    simptome = [k for k, v in evidences.items() if not v.get("is_antecedent", False)]
    antecedente = [k for k, v in evidences.items() if v.get("is_antecedent", False)]
    print(f"  Simptome    : {len(simptome)}")
    print(f"  Antecedente : {len(antecedente)}")

    tipuri = {}
    for v in evidences.values():
        t = v.get("data_type", "?")
        tipuri[t] = tipuri.get(t, 0) + 1
    denum = {"B": "Binar", "C": "Categorial", "M": "Multi-choice"}
    print("\nTipuri de evidenta:")
    for t, cnt in tipuri.items():
        print(f"  {t} : {cnt}  ({denum.get(t, '?')})")

    print(f"\nTotal boli: {len(conditions)}")
    for i, (key, val) in enumerate(conditions.items(), 1):
        print(f"  {i:2d}. {val.get('condition_name', key)}")

    print("\n Structura evidente (primele 3 intrari):")
    for i, (key, val) in enumerate(evidences.items()):
        if i >= 3:
            break
        print(f"  [{key}] -> {val}")

    return evidences, conditions

def analizeaza_seturi():
    rezumat = {}
    for nume_set, fisier in SETURI.items():
        print(f"\n--- {nume_set} ({fisier}) ---")
        df = pd.read_csv(DATA_DIR + fisier)
        df["n_evidences"] = df["EVIDENCES"].apply(count_evidences)

        print(f"  Randuri: {df.shape[0]:,}   Coloane: {df.shape[1]}")
        print(f"  Valori lipsa: {df.isnull().sum().sum()}")

        sex = df["SEX"].value_counts()
        for s, cnt in sex.items():
            print(f"  Sex {s}: {cnt:,} ({cnt / len(df) * 100:.1f}%)")

        print(
            f"  Varsta: min={df['AGE'].min()} max={df['AGE'].max()} "
            f"medie={df['AGE'].mean():.1f}"
        )
        boli_dist = df["PATHOLOGY"].value_counts()
        raport = boli_dist.max() / boli_dist.min()
        print(f"  Boli unice: {df['PATHOLOGY'].nunique()}")
        print(
            f"  Min/Max cazuri per boala: {boli_dist.min():,} ({boli_dist.idxmin()}) / "
            f"{boli_dist.max():,} ({boli_dist.idxmax()})"
        )
        print(f"  Raport dezechilibru max/min: {raport:.1f}x")
        print(
            f"  Simptome/pacient: medie={df['n_evidences'].mean():.1f} "
            f"min={df['n_evidences'].min()} max={df['n_evidences'].max()}"
        )
        rezumat[nume_set] = {"df": df, "boli": boli_dist, "raport": raport}

    print("TABEL COMPARATIV")
    print(
        f"{'Set':<12}{'Randuri':>10}{'Boli':>6}{'%F':>7}{'%M':>7}"
        f"{'V.medie':>9}{'Simpt/pac':>11}"
    )
    for nume, r in rezumat.items():
        df = r["df"]
        pf = (df["SEX"] == "F").mean() * 100
        pm = (df["SEX"] == "M").mean() * 100
        print(
            f"{nume:<12}{df.shape[0]:>10,}{df['PATHOLOGY'].nunique():>6}"
            f"{pf:>7.1f}{pm:>7.1f}{df['AGE'].mean():>9.1f}"
            f"{df['n_evidences'].mean():>11.1f}"
        )

    return rezumat

def genereaza_grafice(rezumat):
    # 1. Distributie sex
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Distributia pacientilor dupa sex", fontsize=14, fontweight="bold", y=1.02)
    for ax, nume, culoare in zip(axes, SETURI, CULORI):
        df = rezumat[nume]["df"]
        sex = df["SEX"].value_counts()
        labels = ["Feminin" if s == "F" else "Masculin" for s in sex.index]
        ax.pie(
            sex.values, labels=labels, autopct="%1.1f%%",
            colors=["#EC4899", culoare], startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        ax.set_title(f"{nume}\n({len(df):,} pacienti)", fontsize=12, fontweight="bold", color=culoare)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "01_distributie_sex.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  01_distributie_sex.png")

    # 2. Distributie varsta
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Distributia varstei pacientilor", fontsize=14, fontweight="bold", y=1.02)
    for ax, nume, culoare in zip(axes, SETURI, CULORI):
        df = rezumat[nume]["df"]
        ax.hist(df["AGE"], bins=30, color=culoare, edgecolor="white", alpha=0.85)
        ax.axvline(df["AGE"].mean(), color="#EF4444", linestyle="--", label=f"Medie: {df['AGE'].mean():.1f}")
        ax.set_title(nume, fontsize=12, fontweight="bold", color=culoare)
        ax.set_xlabel("Varsta (ani)")
        ax.legend(fontsize=8.5)
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "02_distributie_varsta.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  02_distributie_varsta.png")

    # 3. Distributie simptome per pacient
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Numarul de simptome si antecedente per pacient", fontsize=14, fontweight="bold", y=1.02)
    for ax, nume, culoare in zip(axes, SETURI, CULORI):
        df = rezumat[nume]["df"]
        ax.hist(df["n_evidences"], bins=25, color=culoare, edgecolor="white", alpha=0.85)
        ax.axvline(
            df["n_evidences"].mean(), color="#EF4444", linestyle="--",
            label=f"Medie: {df['n_evidences'].mean():.1f}",
        )
        ax.set_title(nume, fontsize=12, fontweight="bold", color=culoare)
        ax.set_xlabel("Numar simptome/antecedente")
        ax.legend(fontsize=8.5)
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "03_simptome_per_pacient.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  03_simptome_per_pacient.png")

    # 4. Dimensiune seturi
    fig, ax = plt.subplots(figsize=(7, 5))
    valori = [len(rezumat[s]["df"]) for s in SETURI]
    bars = ax.bar(list(SETURI.keys()), valori, color=CULORI, edgecolor="white", width=0.5)
    for bar, val in zip(bars, valori):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + max(valori) * 0.012,
            f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    ax.set_title("Numarul de inregistrari per set de date", fontsize=13, fontweight="bold")
    ax.set_ylabel("Numar pacienti")
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "04_dimensiune_seturi.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  04_dimensiune_seturi.png")

    # 5. Distributie completa a bolilor
    ordine = rezumat["Train"]["boli"].index.tolist()
    n_boli = len(ordine)
    for nume, culoare in zip(SETURI, CULORI):
        df = rezumat[nume]["df"]
        counts = df["PATHOLOGY"].value_counts().reindex(ordine).fillna(0).astype(int)
        max_val = counts.max()

        fig, ax = plt.subplots(figsize=(10, 14))
        y_pos = range(n_boli)
        bars = ax.barh(
            list(y_pos), counts.values, color=culoare, edgecolor="white",
            linewidth=0.5, height=0.72, alpha=0.88,
        )
        for bar, val in zip(bars, counts.values):
            if val > 0:
                ax.text(
                    bar.get_width() + max_val * 0.006, bar.get_y() + bar.get_height() / 2,
                    f"{int(val):,}", va="center", fontsize=7, color="#374151",
                )
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(ordine, fontsize=9)
        ax.invert_yaxis()
        medie = counts[counts > 0].mean()
        ax.axvline(medie, color="#EF4444", linestyle="--", label=f"Medie: {int(medie):,}")
        ax.set_title(
            f"Distributia bolilor — {nume} ({len(df):,} pacienti)",
            fontsize=13, fontweight="bold", color=culoare,
        )
        ax.set_xlabel("Numar pacienti")
        ax.legend(fontsize=9, loc="lower right")
        sns.despine(ax=ax)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR + f"05_distributie_boli_{nume.lower()}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  05_distributie_boli_{nume.lower()}.png")

    # 6. Comparatie top 15 boli intre seturi
    top15 = ordine[:15]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, nume, culoare in zip(axes, SETURI, CULORI):
        df = rezumat[nume]["df"]
        vals = df["PATHOLOGY"].value_counts().reindex(top15).fillna(0)
        vals.plot(kind="bar", ax=ax, color=culoare, edgecolor="white")
        ax.set_title(f"{nume} — top 15 boli", fontsize=11)
        ax.tick_params(axis="x", rotation=70, labelsize=7)
        sns.despine(ax=ax)
    plt.suptitle("Comparatie top 15 boli intre Train/Validate/Test", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "06_comparatie_top15_boli.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  06_comparatie_top15_boli.png")


if __name__ == "__main__":
    inspecteaza_structura()
    rezumat = analizeaza_seturi()
    genereaza_grafice(rezumat)
    print("\n" + "=" * 70)
    print(f"EDA FINALIZAT. Grafice salvate in: {OUTPUT_DIR}")
    print("=" * 70)
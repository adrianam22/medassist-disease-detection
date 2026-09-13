import json
import pickle
import numpy as np
import os
import httpx
from collections import defaultdict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from pytorch_tabnet.tab_model import TabNetClassifier

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "modele")

app = FastAPI(title="MedAssist API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model = TabNetClassifier()
model.load_model(os.path.join(MODEL_DIR, "tabnet_model.zip"))

with open(os.path.join(DATA_DIR, "label_encoder.pkl"), "rb") as f:
    label_enc = pickle.load(f)
with open(os.path.join(DATA_DIR, "feature_columns.pkl"), "rb") as f:
    feature_columns = pickle.load(f)
with open(os.path.join(DATA_DIR, "release_evidences.json"), encoding="utf-8") as f:
    evidences = json.load(f)
with open(os.path.join(DATA_DIR, "release_conditions.json"), encoding="utf-8") as f:
    conditions = json.load(f)

traduceri = {}
trad_path = os.path.join(DATA_DIR, "traduceri_ro.json")
if os.path.exists(trad_path):
    with open(trad_path, encoding="utf-8") as f:
        traduceri = json.load(f)

print(f"Model incarcat: {len(feature_columns)} features, {len(label_enc.classes_)} boli.")

# Construim trei dictionare pentru a sugera simptome relevante:
#   boala_la_simptome — pentru fiecare boala, ce simptome si antecedente are
#   simptom_la_boli   — pentru fiecare simptom, la ce boli apare
#   cod_boala_map     — leaga numele bolii de codul ei intern
N_BOLI = len(conditions)

boala_la_simptome: dict[str, dict] = {}
simptom_la_boli:   dict[str, set]  = defaultdict(set)
cod_boala_map:     dict[str, str]  = {}

for cod_boala, info in conditions.items():
    cname = info.get("condition_name", cod_boala)
    cod_boala_map[cname] = cod_boala

    symp_raw = info.get("possible_symptoms", info.get("symptoms", {}))
    symp = set(symp_raw.keys()) if isinstance(symp_raw, dict) else set(symp_raw)

    ant_raw = info.get("antecedents", {})
    ant = set(ant_raw.keys()) if isinstance(ant_raw, dict) else set(ant_raw)

    boala_la_simptome[cod_boala] = {"symp": symp, "ant": ant}
    for c in symp:
        simptom_la_boli[c].add(cod_boala)
#Calcul scor de raritate pt fiecare simptom: cu cat apare la mai putine boli, cu atat scorul e mai mare.
simptom_idf: dict[str, float] = {
    c: np.log(N_BOLI / (1 + len(b))) for c, b in simptom_la_boli.items()
}

col_index_global = {col: i for i, col in enumerate(feature_columns)}

EXCLUSE_SUGGEST = {
    "E_55", "E_56", "E_57", "E_58", "E_59",
    "E_130", "E_131", "E_132", "E_133", "E_134", "E_135", "E_136",
}

BOLI_RO = {
    "Acute COPD exacerbation / infection": "Exacerbare acută BPOC / infecție",
    "Acute dystonic reactions": "Reacții distonice acute",
    "Acute laryngitis": "Laringită acută",
    "Acute otitis media": "Otită medie acută",
    "Acute pulmonary edema": "Edem pulmonar acut",
    "Acute rhinosinusitis": "Rinosinuzită acută",
    "Allergic sinusitis": "Sinuzită alergică",
    "Anaphylaxis": "Anafilaxie",
    "Anemia": "Anemie",
    "Atrial fibrillation": "Fibrilație atrială",
    "Boerhaave": "Sindrom Boerhaave",
    "Bronchiectasis": "Bronșiectazie",
    "Bronchiolitis": "Bronșiolită",
    "Bronchitis": "Bronșită",
    "Bronchospasm / acute asthma exacerbation": "Bronhospasm / astm acut",
    "Chagas": "Boala Chagas",
    "Chronic rhinosinusitis": "Rinosinuzită cronică",
    "Cluster headache": "Cefalee în cluster",
    "Croup": "Crup",
    "Ebola": "Ebola",
    "Epiglottitis": "Epiglotită",
    "GERD": "Reflux gastroesofagian (GERD)",
    "Guillain-Barré syndrome": "Sindrom Guillain-Barré",
    "HIV (initial infection)": "HIV (infecție inițială)",
    "Influenza": "Gripă",
    "Inguinal hernia": "Hernie inghinală",
    "Larygospasm": "Laringospasm",
    "Localized edema": "Edem localizat",
    "Myasthenia gravis": "Miastenie gravă",
    "Myocarditis": "Miocardită",
    "PSVT": "Tahicardie supraventriculară paroxistică",
    "Pancreatic neoplasm": "Neoplasm pancreatic",
    "Panic attack": "Atac de panică",
    "Pericarditis": "Pericardită",
    "Pneumonia": "Pneumonie",
    "Possible NSTEMI / STEMI": "Posibil infarct miocardic (NSTEMI/STEMI)",
    "Pulmonary embolism": "Embolie pulmonară",
    "Pulmonary neoplasm": "Neoplasm pulmonar",
    "SLE": "Lupus eritematos sistemic (LES)",
    "Sarcoidosis": "Sarcoidoză",
    "Scombroid food poisoning": "Intoxicație scombroidă",
    "Spontaneous pneumothorax": "Pneumotorax spontan",
    "Spontaneous rib fracture": "Fractură costală spontană",
    "Stable angina": "Angină stabilă",
    "Tuberculosis": "Tuberculoză",
    "URTI": "Infecție respiratorie superioară (URTI)",
    "Unstable angina": "Angină instabilă",
    "Viral pharyngitis": "Faringită virală",
    "Whooping cough": "Tuse convulsivă",
}

#Transforma lista de simptome intr-un vector numeric
def construieste_vector(simptome: List[str], varsta: int, sex: str) -> np.ndarray:
    v = np.zeros(len(feature_columns) + 2, dtype=np.float32)
    for s in simptome:
        if s in col_index_global:
            v[col_index_global[s]] = 1.0
    v[len(feature_columns)]     = varsta
    v[len(feature_columns) + 1] = 1.0 if sex == "M" else 0.0
    return v

#Returneaza numele in romana al unui simptom
def nume_simptom(cod: str) -> str:
    return traduceri.get(cod, {}).get("intrebare",
           evidences.get(cod, {}).get("question_en", cod))
#Cauta informatiile despre un simptom
def info_simptom(cod: str) -> dict:
    info = evidences.get(cod, {})
    tip  = info.get("data_type", "B")
    valori        = info.get("possible-values", [])
    value_meaning = info.get("value_meaning", {})
    optiuni = []
    for v in valori:
        val = value_meaning.get(str(v), str(v)) if value_meaning else str(v)
        label = val.get("en", str(v)) if isinstance(val, dict) else str(val)
        label = traduceri.get(cod, {}).get("optiuni", {}).get(str(v), label)
        optiuni.append({"cod": str(v), "label": label})
    return {
        "cod":           cod,
        "nume":          nume_simptom(cod),
        "tip":           tip,
        "optiuni":       optiuni,
        "is_antecedent": info.get("is_antecedent", False),
    }
# Trimite vectorul de simptome la model si primeste inapoi probabilitatile
# pentru fiecare dintre cele 49 de boli posibile
def calculeaza_probs(simptome: List[str], varsta: int, sex: str) -> np.ndarray:
    v = construieste_vector(simptome, varsta, sex)
    return model.predict_proba(v.reshape(1, -1))[0]
# Din lista de probabilitati, selecteaza primele n boli cu cea mai mare probabilitate
def boli_curente_din_probs(probs: np.ndarray, n: int = 3) -> List[dict]:
    top = np.argsort(probs)[::-1][:n]
    return [{
        "boala":         label_enc.classes_[i],
        "boala_ro":      BOLI_RO.get(label_enc.classes_[i], label_enc.classes_[i]),
        "probabilitate": round(float(probs[i]) * 100, 1)
    } for i in top]

#Decide ce intrebari vor fi sugerate utilizatorului
def calculeaza_sugestii(
    simptome_set: set,
    excluse_set:  set,
    probs:        np.ndarray,
    top_boli:     int = 15,
    n:            int = 10,
    include_ant:  bool = True,
) -> List[dict]:
    #Detectam daca modelul e nesigur
    probs_safe    = np.clip(probs, 1e-10, 1.0)
    entropia_real = -np.sum(probs_safe * np.log(probs_safe))
    entropia_max  = np.log(len(probs))
    model_nesigur = (entropia_real / entropia_max) > 0.80

    if model_nesigur:
        # bolile care contin simptomele selectate
        probs_folosite = probs.copy()
        for idx, cname in enumerate(label_enc.classes_):
            cod_b = cod_boala_map.get(cname)
            if not cod_b:
                continue
            toate = boala_la_simptome[cod_b]["symp"] | boala_la_simptome[cod_b]["ant"]
            overlap = sum(
                1 for s in simptome_set
                if s in toate or any(t in toate and s.startswith(t + "_V_") for t in toate)
            )
            if overlap > 0:
                probs_folosite[idx] *= (3.0 ** overlap)
        s = probs_folosite.sum()
        if s > 0:
            probs_folosite /= s
    else:
        probs_folosite = probs

    probs_sqrt = np.sqrt(probs_folosite)
    probs_sqrt /= probs_sqrt.sum()

    top_idx = np.argsort(probs_folosite)[::-1][:top_boli]

    scor_symp = defaultdict(float)
    scor_ant  = defaultdict(float)

    for idx in top_idx:
        prob_s = float(probs_sqrt[idx])
        prob_o = float(probs_folosite[idx])
        if prob_o < 0.0001:
            continue

        cond_name = label_enc.classes_[idx]
        cod_boala = cod_boala_map.get(cond_name)
        if not cod_boala:
            continue

        for cod in boala_la_simptome[cod_boala]["symp"]:
            if cod in simptome_set or cod in excluse_set or cod in EXCLUSE_SUGGEST:
                continue
            if any(s == cod or s.startswith(cod + "_V_") for s in simptome_set):
                continue
            if cod not in evidences:
                continue
            if cod not in col_index_global and not any(
                c.startswith(cod + "_V_") for c in col_index_global
            ):
                continue
            scor_symp[cod] += prob_s * simptom_idf.get(cod, 0.0)

        if include_ant:
            for cod in boala_la_simptome[cod_boala]["ant"]:
                if cod in simptome_set or cod in excluse_set:
                    continue
                if cod not in evidences:
                    continue
                if cod not in col_index_global and not any(
                    c.startswith(cod + "_V_") for c in col_index_global
                ):
                    continue
                scor_ant[cod] += prob_s

    top_symp = sorted(scor_symp.items(), key=lambda x: x[1], reverse=True)
    top_ant  = sorted(scor_ant.items(),  key=lambda x: x[1], reverse=True)

    n_ant  = min(len(top_ant),  max(2, n // 3)) if include_ant else 0
    n_symp = min(len(top_symp), n - n_ant)

    rezultat = []
    for cod, _ in top_symp[:n_symp]:
        obj = info_simptom(cod)
        obj["is_antecedent"] = False
        rezultat.append(obj)
    for cod, _ in top_ant[:n_ant]:
        obj = info_simptom(cod)
        obj["is_antecedent"] = True
        rezultat.append(obj)

    return rezultat

@app.get("/api/evidences")
def get_evidences():
    out = []
    for cod, info in evidences.items():
        tip   = info.get("data_type", "B")
        valori = info.get("possible-values", [])
        vm     = info.get("value_meaning", {})
        optiuni = []
        for v in valori:
            val   = vm.get(str(v), str(v)) if vm else str(v)
            label = val.get("en", str(v)) if isinstance(val, dict) else str(val)
            label = traduceri.get(cod, {}).get("optiuni", {}).get(str(v), label)
            optiuni.append({"cod": str(v), "label": label})
        out.append({
            "cod":           cod,
            "nume":          nume_simptom(cod),
            "tip":           tip,
            "optiuni":       optiuni,
            "is_antecedent": info.get("is_antecedent", False),
        })
    return {"simptome": out, "total": len(out)}

class PredictRequest(BaseModel):
    varsta:   int
    sex:      str
    simptome: List[str]

@app.post("/api/predict")
def predict(req: PredictRequest):
    probs = calculeaza_probs(req.simptome, req.varsta, req.sex)
    top3  = np.argsort(probs)[::-1][:3]
    rezultate = [{
        "boala":         label_enc.classes_[i],
        "boala_ro":      BOLI_RO.get(label_enc.classes_[i], label_enc.classes_[i]),
        "probabilitate": round(float(probs[i]) * 100, 1)
    } for i in top3]
    return {"rezultate": rezultate, "simptome_count": len(req.simptome)}

class SuggestRequest(BaseModel):
    varsta:   int
    sex:      str
    simptome: List[str]       # toate simptomele selectate pana acum
    excluse:  List[str] = []  # coduri deja afisate in UI
    n:        int = 10        # cate sugestii vrem

@app.post("/api/suggest")
def suggest(req: SuggestRequest):
    probs = calculeaza_probs(req.simptome, req.varsta, req.sex)

    top3_idx = np.argsort(probs)[::-1][:3]
    print(f"\n[SUGGEST] simptome primite: {req.simptome}")
    print(f"[SUGGEST] excluse primite:  {req.excluse}")
    print(f"[SUGGEST] top3 boli: {[(label_enc.classes_[i], round(float(probs[i])*100,1)) for i in top3_idx]}")

    probs_safe    = np.clip(probs, 1e-10, 1.0)
    entropia_real = -np.sum(probs_safe * np.log(probs_safe))
    entropia_max  = np.log(len(probs))
    print(f"[SUGGEST] entropie: {entropia_real:.3f} / {entropia_max:.3f} = {entropia_real/entropia_max:.2%} (nesigur={entropia_real/entropia_max > 0.80})")

    sugestii = calculeaza_sugestii(
        simptome_set = set(req.simptome),
        excluse_set  = set(req.excluse),
        probs        = probs,
        top_boli     = 15,
        n            = req.n,
        include_ant  = True,
    )

    print(f"[SUGGEST] sugestii returnate: {[s['cod'] for s in sugestii]}")

    return {
        "sugestii":     sugestii,
        "boli_curente": boli_curente_din_probs(probs, 3),
    }

# Returnam 5 intrebari noi, focusate pe bolile care au `simptom_nou`
class FollowUpRequest(BaseModel):
    varsta:      int
    sex:         str
    simptome:    List[str]  # toate simptomele selectate (inclusiv cel nou)
    simptom_nou: str        # codul simptomului la care s-a raspuns DA
    excluse:     List[str]  # tot ce a fost deja afisat
    n:           int = 5

@app.post("/api/followup")
def followup(req: FollowUpRequest):
    probs = calculeaza_probs(req.simptome, req.varsta, req.sex)

    # Focusam pe bolile care contin simptom_nou
    boli_cu_simptom = simptom_la_boli.get(req.simptom_nou, set())

    probs_boost = probs.copy()
    for idx, cname in enumerate(label_enc.classes_):
        cod_b = cod_boala_map.get(cname)
        if cod_b and cod_b in boli_cu_simptom:
            probs_boost[idx] *= 2.0
    s = probs_boost.sum()
    if s > 0:
        probs_boost /= s

    sugestii = calculeaza_sugestii(
        simptome_set = set(req.simptome),
        excluse_set  = set(req.excluse),
        probs        = probs_boost,
        top_boli     = 10,
        n            = req.n,
        include_ant  = True,
    )

    return {
        "sugestii":     sugestii,
        "boli_curente": boli_curente_din_probs(probs, 3),  # probs reale (fara boost)
    }

class DescriereRequest(BaseModel):
    boala_en:      str
    boala_ro:      str
    probabilitate: float
    varsta:        Optional[int] = 30
    sex:           Optional[str] = "F"  # "M" sau "F"

@app.post("/api/descriere")
async def descriere(req: DescriereRequest):
    GROQ_API_KEY = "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"

    sex_text = "feminin" if req.sex == "F" else "masculin"

    prompt = f"""Ești un asistent medical educațional. Pacientul are {req.varsta} ani, sex {sex_text}.
Modelul AI a prezis că afecțiunea probabilă este: "{req.boala_en}" (în română: "{req.boala_ro}"), cu o probabilitate de {req.probabilitate:.1f}%.

Generează o descriere medicală concisă și utilă în limba română, structurată EXACT în acest format JSON.
Nu adăuga niciun text în afara JSON-ului, fără backticks, fără explicații:
{{
  "manifestari": "2-3 propoziții despre cum se manifestă această afecțiune, simptomele tipice și evoluția obișnuită.",
  "actiuni": ["acțiune concretă 1", "acțiune concretă 2", "acțiune concretă 3", "acțiune concretă 4"],
  "atentie": ["semn de alarmă specific 1", "semn de alarmă specific 2", "semn de alarmă specific 3"]
}}

Regulile de redactare:
- Ton calm, empatic și informativ — nu alarmist
- Acțiunile să fie practice și specifice bolii (nu generice)
- Semnele de alarmă să fie simptome concrete care necesită prezentare urgentă la medic
- Menționează în actiuni că este recomandat consultul unui medic specialist
- Limbaj accesibil, nu prea tehnic"""

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type":  "application/json",
                },
                json={
                    "model":       "openai/gpt-oss-20b",
                    "temperature": 0.3,
                    "max_tokens":  1000,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ]
                }
            )
        r.raise_for_status()
        data = r.json()

        text  = data["choices"][0]["message"]["content"]
        clean = text.strip()

        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()

        obj = json.loads(clean)
        return {
            "manifestari": obj.get("manifestari", ""),
            "actiuni":     obj.get("actiuni", []),
            "atentie":     obj.get("atentie", []),
            "eroare":      None,
        }

    except httpx.HTTPStatusError as e:
        print(f"[DESCRIERE ERROR] status={e.response.status_code}")
        print(f"[DESCRIERE ERROR] body={e.response.text}")
        return {
            "eroare":      f"Eroare API Groq: HTTP {e.response.status_code}",
            "manifestari": None, "actiuni": None, "atentie": None,
        }
    except json.JSONDecodeError as e:
        return {
            "eroare":      "Raspuns invalid de la model AI.",
            "manifestari": None, "actiuni": None, "atentie": None,
        }
    except httpx.TimeoutException:
        return {
            "eroare":      "Timeout. Incearca din nou.",
            "manifestari": None, "actiuni": None, "atentie": None,
        }
    except Exception as e:
        return {
            "eroare":      str(e),
            "manifestari": None, "actiuni": None, "atentie": None,
        }
@app.get("/")
def root():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
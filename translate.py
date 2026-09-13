import json
import time
from deep_translator import GoogleTranslator

DATA_DIR = "E:/Documente/LICENTA/MedAssist/data/"

with open(DATA_DIR + "release_evidences.json", encoding="utf-8") as f:
    evidences = json.load(f)

translator = GoogleTranslator(source="en", target="ro")
traduceri = {}
erori = []

#Incearca o traducere; daca esueaza, pastreaza textul original
def tradu(text):
    try:
        return translator.translate(text)
    except Exception:
        return text


for cod, info in evidences.items():
    text_en = info.get("question_en", "")
    text_ro = tradu(text_en) if text_en else cod

    # simptomele categoriale si multi-choice au si optiuni de tradus
    optiuni_ro = {}
    for val_cod, val_info in info.get("value_meaning", {}).items():
        text_opt_en = val_info.get("en", str(val_cod)) if isinstance(val_info, dict) else str(val_info)
        optiuni_ro[val_cod] = tradu(text_opt_en)
        time.sleep(0.05)  # evitam sa lovim rate limit-ul Google

    traduceri[cod] = {"intrebare": text_ro, "optiuni": optiuni_ro}
    if text_ro == text_en and text_en:
        erori.append(cod)

    time.sleep(0.1)

output_path = DATA_DIR + "traduceri_ro.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(traduceri, f, ensure_ascii=False, indent=2)

print(f"Traduse {len(evidences) - len(erori)}/{len(evidences)} simptome.")
if erori:
    print(f"Au ramas in engleza: {erori}")
print(f"Salvat in: {output_path}")
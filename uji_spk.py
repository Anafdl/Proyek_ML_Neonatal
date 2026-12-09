import pandas as pd
import spk

df = pd.read_csv("neonatal_mortality_dataset.csv", keep_default_na=False)
model, auc, rec = spk.latih_model(df)
print(f"Model: AUC data uji = {auc:.3f}, Recall Died = {rec:.3f}\n")

# (nama kasus, bw, ga, ma, anc, comp, place, imd, level_akhir_yang_diharapkan)
KASUS = [
    ("1. Cukup bulan, tanpa faktor risiko", 3.3, 39, 27, 8, "None", "Hospital", 11, "RENDAH"),
    ("2. Prematur ringan, tanpa komplikasi", 2.6, 35, 25, 5, "None", "Clinic", 10, "RENDAH"),
    ("3. Preeklamsia, cukup bulan", 3.1, 38, 30, 6, "Preeclampsia", "Hospital", 8, "RENDAH"),
    ("4. Asfiksia, cukup bulan", 3.0, 39, 28, 5, "Asphyxia", "Hospital", 5, "SEDANG"),
    ("5. BBLR dan prematur", 2.0, 33, 22, 3, "None", "Clinic", 10, "TINGGI"),
    ("6. Sepsis, BBLR, persalinan di rumah", 1.2, 29, 17, 1, "Sepsis", "Home", 12, "TINGGI"),
]
baris = []
for nama, *x, harap in KASUS:
    r = spk.nilai_risiko(model, *x)
    baris.append({"Kasus": nama, "Skor aturan": r["skor_aturan"], "Level aturan": r["level_aturan"],
                  "Prob. ML": r["probabilitas"], "Level ML": r["level_ml"], "Level akhir": r["level_akhir"],
                  "Diharapkan": harap, "Sesuai": "ya" if r["level_akhir"] == harap else "TIDAK"})
hasil = pd.DataFrame(baris)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print("TABEL KASUS UJI"); print(hasil.to_string(index=False))
assert (hasil["Sesuai"] == "ya").all(), "Ada kasus uji yang tidak sesuai harapan, periksa aturan di spk.py"

print("\nTABEL VALIDASI ATURAN (seluruh 500 bayi)")
print(spk.validasi_aturan(df))
import os
os.makedirs("hasil", exist_ok=True)
hasil.to_csv("hasil/spk_kasus_uji.csv", index=False)
spk.validasi_aturan(df).to_csv("hasil/spk_validasi_aturan.csv")
print("\nDaftar aturan:")
for a in spk.ATURAN:
    print(f'  +{a["poin"]}  {a["nama"]}   sumber: {a["sumber"]}')

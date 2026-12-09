"""
spk.py - Sistem Pendukung Keputusan (SPK) risiko kematian neonatal
Dikelola oleh: Anggota 6 (aturan klinis, validasi, kasus uji)
Dipakai oleh : app.py (dashboard, Anggota 5) dan notebook bagian 5

SPK menggabungkan dua sumber penilaian:
  1. ATURAN klinis berbasis poin (mudah dijelaskan, bersumber literatur)
  2. MODEL ML (Random Forest) yang menghasilkan probabilitas meninggal
Tingkat risiko akhir = yang TERTINGGI di antara keduanya (prinsip kehati-hatian).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["Birth_Weight_kg", "Gestational_Age_weeks", "Maternal_Age_years", "Antenatal_Visits", "Breastfeeding_Initiation_hrs"]
CAT = ["Delivery_Complications", "Place_of_Delivery"]
TARGET = "Neonatal_Outcome"
URUT = ["RENDAH", "SEDANG", "TINGGI"]

# ---------------------------------------------------------------------------
# 1. ATURAN KLINIS  (Anggota 6: lengkapi kolom 'sumber' dengan sitasi IEEE [n] dari literatur)
#    Tiap aturan: nama, poin, fungsi pemeriksa (x = dict input), sumber
# ---------------------------------------------------------------------------
ATURAN = [
    {"nama": "Berat lahir sangat rendah (< 1,5 kg)", "poin": 3, "cek": lambda x: x["bw"] < 1.5, "sumber": "[isi sumber]"},
    {"nama": "Berat lahir rendah (1,5 - 2,5 kg)", "poin": 2, "cek": lambda x: 1.5 <= x["bw"] < 2.5, "sumber": "[isi sumber]"},
    {"nama": "Sangat prematur (usia gestasi < 32 minggu)", "poin": 3, "cek": lambda x: x["ga"] < 32, "sumber": "[isi sumber]"},
    {"nama": "Prematur (usia gestasi 32 - 36 minggu)", "poin": 2, "cek": lambda x: 32 <= x["ga"] < 37, "sumber": "[isi sumber]"},
    {"nama": "Komplikasi asfiksia atau sepsis", "poin": 3, "cek": lambda x: x["comp"] in ("Asphyxia", "Sepsis"), "sumber": "[isi sumber]"},
    {"nama": "Komplikasi preeklamsia", "poin": 1, "cek": lambda x: x["comp"] == "Preeclampsia", "sumber": "[isi sumber]"},
    {"nama": "Usia ibu berisiko (< 20 atau > 35 tahun)", "poin": 1, "cek": lambda x: x["ma"] < 20 or x["ma"] > 35, "sumber": "[isi sumber]"},
    {"nama": "Kunjungan antenatal kurang dari 4 kali", "poin": 1, "cek": lambda x: x["anc"] < 4, "sumber": "[isi sumber]"},
    {"nama": "Persalinan di rumah (tanpa fasilitas kesehatan)", "poin": 1, "cek": lambda x: x["place"] == "Home", "sumber": "[isi sumber]"},
]
BATAS_SEDANG, BATAS_TINGGI = 3, 5          # skor >= 3 sedang, skor >= 5 tinggi
BATAS_PROB_SEDANG, BATAS_PROB_TINGGI = 0.30, 0.60

REKOMENDASI = {
    "TINGGI": "Rujuk ke fasilitas dengan NICU, pantau intensif 24 jam, siapkan penanganan komplikasi.",
    "SEDANG": "Pantau ketat, kontrol ulang dalam 24-48 jam, edukasi ibu tentang tanda bahaya neonatal.",
    "RENDAH": "Perawatan rutin neonatal dan kunjungan neonatal terjadwal.",
}


def level_skor(skor):
    return "TINGGI" if skor >= BATAS_TINGGI else "SEDANG" if skor >= BATAS_SEDANG else "RENDAH"


def level_prob(p):
    return "TINGGI" if p >= BATAS_PROB_TINGGI else "SEDANG" if p >= BATAS_PROB_SEDANG else "RENDAH"


def hitung_skor(bw, ga, ma, anc, comp, place):
    """Bagian 1: penilaian berbasis aturan. Mengembalikan (skor, daftar aturan yang terpenuhi)."""
    x = {"bw": bw, "ga": ga, "ma": ma, "anc": anc, "comp": comp, "place": place}
    kena = [a for a in ATURAN if a["cek"](x)]
    return sum(a["poin"] for a in kena), [f'{a["nama"]} (+{a["poin"]})' for a in kena]


# ---------------------------------------------------------------------------
# 2. MODEL ML
# ---------------------------------------------------------------------------
def latih_model(df):
    """Melatih Random Forest. Mengembalikan (pipeline, AUC data uji, Recall Died data uji)."""
    X, y = df.drop(columns=[TARGET]), (df[TARGET] == "Died").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=6, class_weight="balanced", random_state=42)),
    ]).fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    return pipe, roc_auc_score(yte, p), recall_score(yte, p >= 0.5)


# ---------------------------------------------------------------------------
# 3. GABUNGAN ATURAN + ML
# ---------------------------------------------------------------------------
def nilai_risiko(model, bw, ga, ma, anc, comp, place, imd):
    skor, alasan = hitung_skor(bw, ga, ma, anc, comp, place)
    x = pd.DataFrame([{"Birth_Weight_kg": bw, "Gestational_Age_weeks": ga, "Maternal_Age_years": ma, "Antenatal_Visits": anc,
                       "Delivery_Complications": comp, "Place_of_Delivery": place, "Breastfeeding_Initiation_hrs": imd}])
    p = float(model.predict_proba(x)[0, 1])
    l_aturan, l_ml = level_skor(skor), level_prob(p)
    akhir = max(l_aturan, l_ml, key=URUT.index)
    return {"skor_aturan": skor, "level_aturan": l_aturan, "probabilitas": round(p, 3), "level_ml": l_ml,
            "level_akhir": akhir, "alasan": alasan, "rekomendasi": REKOMENDASI[akhir]}


def validasi_aturan(df):
    """Memeriksa aturan pada seluruh data: berapa % bayi meninggal di tiap tingkat risiko aturan."""
    skor = df.apply(lambda r: hitung_skor(r["Birth_Weight_kg"], r["Gestational_Age_weeks"], r["Maternal_Age_years"],
                                          r["Antenatal_Visits"], r["Delivery_Complications"], r["Place_of_Delivery"])[0], axis=1)
    lv = skor.map(level_skor)
    t = df.groupby(lv)[TARGET].agg(jumlah="size", meninggal=lambda s: int((s == "Died").sum()),
                                   persen_meninggal=lambda s: round((s == "Died").mean() * 100, 1))
    return t.reindex(URUT)

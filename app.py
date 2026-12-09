# app.py - Dashboard Streamlit: Analitik Risiko Kematian Neonatal
# Dikelola oleh: Anggota 5 (tampilan dashboard dan deploy)
# Logika penilaian risiko ada di spk.py (Anggota 6) - jangan menyalin ulang aturan ke sini.
#
# Jalankan lokal:  pip install -r requirements.txt   lalu   streamlit run app.py
# Berkas yang harus berada di folder yang sama: app.py, spk.py, neonatal_mortality_dataset.csv
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import spk
from spk import CAT, NUM, TARGET

st.set_page_config(page_title="Risiko Kematian Neonatal", layout="wide")

TREND_BINS = {
    "Birth_Weight_kg": ([0, 1.5, 2.5, 3.5, 10], ["< 1,5", "1,5-2,5", "2,5-3,5", "> 3,5"]),
    "Gestational_Age_weeks": ([0, 31, 36, 50], ["< 32 minggu", "32-36 minggu", ">= 37 minggu"]),
    "Maternal_Age_years": ([0, 19, 35, 100], ["< 20", "20-35", "> 35"]),
    "Antenatal_Visits": ([-1, 1, 3, 5, 20], ["0-1", "2-3", "4-5", ">= 6"]),
}


@st.cache_data
def load():
    # keep_default_na=False: "None" pada Delivery_Complications adalah kategori, bukan missing value
    return pd.read_csv("neonatal_mortality_dataset.csv", keep_default_na=False)


@st.cache_resource
def train(df):
    return spk.latih_model(df)


@st.cache_data
def cluster(df, k=3):
    F = pd.DataFrame({"Birth_Weight_kg": df["Birth_Weight_kg"], "Gestational_Age_weeks": df["Gestational_Age_weeks"],
                      "Ada_Komplikasi": (df["Delivery_Complications"] != "None").astype(int)})
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(F))
    out = df.copy()
    out["Cluster"] = labels
    died = out.groupby("Cluster")[TARGET].apply(lambda s: (s == "Died").mean()).sort_values()
    out["Tingkat risiko"] = out["Cluster"].map(dict(zip(died.index, ["Rendah", "Sedang", "Tinggi"])))
    return out


def tren_risiko(data, kolom):
    batas, label = TREND_BINS[kolom]
    grup = pd.cut(data[kolom], bins=batas, labels=label)
    return data.groupby(grup, observed=True)[TARGET].agg(
        n="size", persen_meninggal=lambda s: (s == "Died").mean() * 100).round(1)


df = load()
model, auc, rec = train(df)
st.title("Analitik Risiko Kematian Neonatal")
st.caption("Projek Akhir Pembelajaran Mesin 2026 - Universitas Sriwijaya. "
           "Alat bantu edukasi, bukan pengganti penilaian tenaga kesehatan.")

tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan Data", "Tren Risiko", "Cluster Risiko", "Prediksi dan Rekomendasi"])

# ---------------------------------------------------------------- tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah bayi", len(df))
    c2.metric("Angka kematian", f"{(df[TARGET] == 'Died').mean() * 100:.1f}%")
    c3.metric("AUC model (data uji)", f"{auc:.3f}")
    kol = st.selectbox("Variabel numerik", NUM)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(data=df, x=kol, hue=TARGET, kde=True, palette=["#4C9F70", "#D1495B"], ax=ax)
    st.pyplot(fig)
    kat = st.selectbox("Variabel kategorik", CAT)
    st.bar_chart(df.groupby(kat)[TARGET].apply(lambda s: (s == "Died").mean() * 100).rename("% meninggal"))

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write("Persentase bayi meninggal pada tiap tingkat faktor risiko.")
    kol = st.selectbox("Faktor", list(TREND_BINS), key="trenkol")
    t = tren_risiko(df, kol)
    st.line_chart(t["persen_meninggal"])
    st.dataframe(t)

# ---------------------------------------------------------------- tab 3
with tab3:
    cl = cluster(df)
    prof = cl.groupby("Tingkat risiko").agg(
        jumlah=("Cluster", "size"), berat_lahir=("Birth_Weight_kg", "mean"), usia_gestasi=("Gestational_Age_weeks", "mean"),
        persen_komplikasi=("Delivery_Complications", lambda s: (s != "None").mean() * 100),
        persen_meninggal=(TARGET, lambda s: (s == "Died").mean() * 100)).round(2).reindex(["Rendah", "Sedang", "Tinggi"])
    st.dataframe(prof)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=cl, x="Gestational_Age_weeks", y="Birth_Weight_kg", hue="Tingkat risiko",
                    hue_order=["Rendah", "Sedang", "Tinggi"], palette=["#4C9F70", "#E6B31E", "#D1495B"], ax=ax)
    st.pyplot(fig)

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Input data bayi dan ibu")
    a, b = st.columns(2)
    bw = a.number_input("Berat lahir (kg)", 0.5, 6.0, 2.8, 0.1)
    ga = a.number_input("Usia gestasi (minggu)", 24, 44, 36)
    ma = a.number_input("Usia ibu (tahun)", 14, 50, 28)
    anc = b.number_input("Jumlah kunjungan antenatal", 0, 15, 4)
    comp = b.selectbox("Komplikasi persalinan", ["None", "Asphyxia", "Sepsis", "Preeclampsia"])
    place = b.selectbox("Tempat persalinan", ["Hospital", "Clinic", "Home"])
    imd = b.number_input("Inisiasi menyusu dini (jam setelah lahir)", 0, 24, 1)

    if st.button("Hitung risiko"):
        r = spk.nilai_risiko(model, bw, ga, ma, anc, comp, place, imd)
        warna = {"RENDAH": "green", "SEDANG": "orange", "TINGGI": "red"}[r["level_akhir"]]
        st.markdown(f"### Tingkat risiko: :{warna}[{r['level_akhir']}]")
        m1, m2, m3 = st.columns(3)
        m1.metric("Skor aturan", f"{r['skor_aturan']} ({r['level_aturan']})")
        m2.metric("Probabilitas model ML", f"{r['probabilitas'] * 100:.1f}% ({r['level_ml']})")
        m3.metric("Tingkat akhir", r["level_akhir"])
        st.write("**Faktor risiko yang terdeteksi (aturan):**")
        for x in r["alasan"] or ["Tidak ada faktor risiko aturan yang terpenuhi"]:
            st.write(f"- {x}")
        st.info(f"Rekomendasi: {r['rekomendasi']}")
        st.caption("Tingkat akhir diambil dari yang tertinggi antara penilaian aturan dan model ML (prinsip kehati-hatian).")

    with st.expander("Lihat aturan klinis yang dipakai"):
        st.dataframe(pd.DataFrame([{"Aturan": x["nama"], "Poin": x["poin"], "Sumber": x["sumber"]} for x in spk.ATURAN]))
        st.write(f"Skor >= {spk.BATAS_SEDANG}: SEDANG; skor >= {spk.BATAS_TINGGI}: TINGGI. "
                 f"Probabilitas ML >= {spk.BATAS_PROB_SEDANG:.0%}: SEDANG; >= {spk.BATAS_PROB_TINGGI:.0%}: TINGGI.")

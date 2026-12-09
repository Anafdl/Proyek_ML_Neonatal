# Dashboard Streamlit - Prediksi Risiko Kematian Neonatal
# Jalankan dari folder project:
# streamlit run app.py

from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from spk import NUM, CAT, TARGET, latih_model, nilai_risiko

# ------------------------------------------------------------
# KONFIGURASI HALAMAN
# ------------------------------------------------------------
st.set_page_config(
    page_title="Risiko Kematian Neonatal",
    page_icon="🍼",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #F4F7FC; }
    [data-testid="stSidebar"] { background-color: #142B4A; }
    [data-testid="stSidebar"] * {
    color: white !important;
    }
    h1, h2, h3 { color: #142B4A; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background-color: white;
        padding: 8px 14px;
        border-radius: 10px;
        border: 1px solid #E1E8F0;
        box-shadow: 0 2px 6px rgba(20, 43, 74, 0.04);
    }
    div[data-baseweb="tab-list"] { gap: 10px; }
    button[data-baseweb="tab"] {
        background-color: white;
        border-radius: 8px;
        padding: 9px 15px;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# KONSTANTA DAN FUNGSI
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "neonatal_mortality_dataset.csv"

TREND_BINS = {
    "Birth_Weight_kg": (
        [0, 1.5, 2.5, 3.5, 10],
        ["< 1,5 kg", "1,5–2,5 kg", "2,5–3,5 kg", "> 3,5 kg"]
    ),
    "Gestational_Age_weeks": (
        [0, 32, 37, 50],
        ["< 32 minggu", "32–36 minggu", "≥ 37 minggu"]
    ),
    "Maternal_Age_years": (
        [0, 20, 36, 100],
        ["< 20 tahun", "20–35 tahun", "> 35 tahun"]
    ),
    "Antenatal_Visits": (
        [-1, 2, 4, 7, 20],
        ["0–1 kali", "2–3 kali", "4–6 kali", "≥ 7 kali"]
    ),
}

@st.cache_data
def load_data(csv_path: str):
    # "None" adalah kategori tanpa komplikasi, bukan nilai kosong.
    return pd.read_csv(csv_path, keep_default_na=False)

@st.cache_resource
def train_model(data):
    return latih_model(data)

@st.cache_data
def make_clusters(data, k=3):
    features = pd.DataFrame({
        "Birth_Weight_kg": pd.to_numeric(data["Birth_Weight_kg"]),
        "Gestational_Age_weeks": pd.to_numeric(data["Gestational_Age_weeks"]),
        "Ada_Komplikasi": (data["Delivery_Complications"] != "None").astype(int),
    })
    scaled = StandardScaler().fit_transform(features)
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)

    result = data.copy()
    result["Cluster"] = labels

    # Urutkan cluster berdasarkan proporsi outcome "Died".
    mortality = result.groupby("Cluster")[TARGET].apply(
        lambda values: (values == "Died").mean()
    ).sort_values()

    risk_names = ["Rendah", "Sedang", "Tinggi"]
    mapping = {
        cluster_id: risk_names[index]
        for index, cluster_id in enumerate(mortality.index)
    }
    result["Tingkat risiko"] = result["Cluster"].map(mapping)
    return result

def trend_table(data, column):
    bins, labels = TREND_BINS[column]
    values = pd.to_numeric(data[column], errors="coerce")
    groups = pd.cut(values, bins=bins, labels=labels, include_lowest=True)
    table = data.groupby(groups, observed=False)[TARGET].agg(
        jumlah="size",
        meninggal=lambda s: int((s == "Died").sum()),
        persen_meninggal=lambda s: (s == "Died").mean() * 100
    )
    return table.round(1)

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.title("Analitik Risiko Kematian Neonatal")
st.caption(
    "Projek Akhir Pembelajaran Mesin 2026 – Teknik Informatika, "
    "Universitas Sriwijaya."
)
st.info(
    "Dashboard ini merupakan prototipe edukatif untuk analisis dataset, "
    "bukan alat diagnosis atau pengganti penilaian tenaga kesehatan."
)

# ------------------------------------------------------------
# CEK FILE DATASET
# ------------------------------------------------------------
if not DATA_PATH.exists():
    st.error("File dataset belum ditemukan.")
    st.write("Pastikan file **neonatal_mortality_dataset.csv** berada satu folder dengan app.py dan spk.py.")
    st.code(
        "Machine Learning UAS/\n"
        "├── app.py\n"
        "├── spk.py\n"
        "└── neonatal_mortality_dataset.csv"
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH))
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

required_columns = NUM + CAT + [TARGET]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error(f"Kolom berikut tidak ditemukan dalam dataset: {', '.join(missing_columns)}")
    st.write("Kolom yang terbaca:", list(df.columns))
    st.stop()

# Pastikan kolom numerik terbaca sebagai angka.
for column in NUM:
    df[column] = pd.to_numeric(df[column], errors="coerce")

if df[required_columns].isna().any().any():
    st.warning("Ada nilai kosong atau non-numerik pada kolom yang digunakan. Periksa dataset sebelum analisis.")
    st.dataframe(df[required_columns].isna().sum().rename("Jumlah nilai kosong"))

if df[TARGET].nunique() < 2:
    st.error("Kolom Neonatal_Outcome harus memiliki dua kelas, misalnya Alive dan Died.")
    st.stop()

try:
    with st.spinner("Melatih model dan menyiapkan dashboard..."):
        model, auc, recall = train_model(df)
except Exception as error:
    st.error(f"Model gagal dilatih: {error}")
    st.exception(error)
    st.stop()

# ------------------------------------------------------------
# TAB DASHBOARD
# ------------------------------------------------------------
tab_ringkasan, tab_tren, tab_cluster, tab_prediksi = st.tabs([
    "Ringkasan Data",
    "Tren Risiko",
    "Cluster Risiko",
    "Prediksi dan Rekomendasi"
])

# TAB 1: RINGKASAN
with tab_ringkasan:
    st.subheader("Gambaran umum dataset")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah data", f"{len(df):,}")
    col2.metric("Jumlah outcome Alive", f"{(df[TARGET] == 'Alive').sum():,}")
    col3.metric("Jumlah outcome Died", f"{(df[TARGET] == 'Died').sum():,}")
    col4.metric("AUC model (data uji)", f"{auc:.3f}")

    st.caption(f"Recall kelas Died pada data uji: {recall:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi outcome**")
        outcome_counts = df[TARGET].value_counts()
        st.bar_chart(outcome_counts)

    with right:
        st.markdown("**Statistik deskriptif variabel numerik**")
        st.dataframe(df[NUM].describe().T.round(2), use_container_width=True)

    st.markdown("**Distribusi variabel numerik**")
    selected_numeric = st.selectbox(
        "Pilih variabel numerik",
        NUM,
        key="summary_numeric"
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=df,
        x=selected_numeric,
        hue=TARGET,
        kde=False,
        ax=ax
    )
    ax.set_title(f"Distribusi {selected_numeric}")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Persentase outcome Died berdasarkan variabel kategorik**")
    selected_category = st.selectbox(
        "Pilih variabel kategorik",
        CAT,
        key="summary_category"
    )
    category_rate = (
        df.groupby(selected_category)[TARGET]
        .apply(lambda values: (values == "Died").mean() * 100)
        .sort_values(ascending=False)
        .rename("Persentase Died")
    )
    st.bar_chart(category_rate)

# TAB 2: TREN RISIKO
with tab_tren:
    st.subheader("Analisis tren berdasarkan kelompok faktor")
    selected_trend = st.selectbox(
        "Pilih faktor yang dianalisis",
        list(TREND_BINS.keys()),
        format_func=lambda value: value.replace("_", " "),
        key="trend_factor"
    )
    trend = trend_table(df, selected_trend)

    st.markdown("**Persentase outcome Died pada setiap kelompok**")
    st.line_chart(trend["persen_meninggal"])
    st.dataframe(trend, use_container_width=True)

    st.caption(
        "Persentase pada grafik dihitung dari data dalam dataset dan "
        "bukan estimasi risiko klinis individual."
    )

# TAB 3: CLUSTER
with tab_cluster:
    st.subheader("Pengelompokan data menggunakan K-Means")
    if len(df) < 3:
        st.warning("Diperlukan minimal tiga baris data untuk membuat tiga cluster.")
    else:
        try:
            clustered = make_clusters(df)
            profile = clustered.groupby("Tingkat risiko").agg(
                jumlah=("Cluster", "size"),
                rata_rata_berat_lahir=("Birth_Weight_kg", "mean"),
                rata_rata_usia_gestasi=("Gestational_Age_weeks", "mean"),
                persen_komplikasi=(
                    "Delivery_Complications",
                    lambda values: (values != "None").mean() * 100
                ),
                persen_outcome_died=(
                    TARGET,
                    lambda values: (values == "Died").mean() * 100
                )
            ).round(2).reindex(["Rendah", "Sedang", "Tinggi"])

            st.markdown("**Profil setiap cluster**")
            st.dataframe(profile, use_container_width=True)

            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(
                data=clustered,
                x="Gestational_Age_weeks",
                y="Birth_Weight_kg",
                hue="Tingkat risiko",
                hue_order=["Rendah", "Sedang", "Tinggi"],
                ax=ax
            )
            ax.set_title("Cluster berdasarkan usia gestasi dan berat lahir")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as error:
            st.error(f"Proses clustering gagal: {error}")
            st.exception(error)

# TAB 4: PREDIKSI DAN SPK
with tab_prediksi:
    st.subheader("Input data untuk prototipe SPK")
    st.warning(
        "Hasil hanya simulasi berdasarkan model dan aturan dalam proyek. "
        "Jangan gunakan hasil ini untuk menentukan tindakan medis."
    )

    col_left, col_right = st.columns(2)

    with col_left:
        birth_weight = st.number_input(
            "Berat lahir (kg)", min_value=0.5, max_value=6.0,
            value=2.8, step=0.1
        )
        gestational_age = st.number_input(
            "Usia gestasi (minggu)", min_value=20, max_value=44,
            value=36, step=1
        )

        st.caption(
            "Data latih mencakup usia gestasi 28-41 minggu. "
            "Input di luar rentang itu adalah ekstrapolasi."
        )

        maternal_age = st.number_input(
            "Usia ibu (tahun)", min_value=14, max_value=55,
            value=28, step=1
        )
        antenatal_visits = st.number_input(
            "Jumlah kunjungan antenatal", min_value=0, max_value=20,
            value=4, step=1
        )

    with col_right:
        complications = st.selectbox(
            "Komplikasi persalinan",
            ["None", "Asphyxia", "Sepsis", "Preeclampsia"]
        )
        delivery_place = st.selectbox(
            "Tempat persalinan",
            ["Hospital", "Clinic", "Home"]
        )
        breastfeeding_hours = st.number_input(
            "Inisiasi menyusu dini (jam setelah lahir)",
            min_value=0, max_value=48, value=1, step=1
        )

    if st.button("Hitung hasil simulasi", type="primary"):
        try:
            result = nilai_risiko(
                model,
                birth_weight,
                gestational_age,
                maternal_age,
                antenatal_visits,
                complications,
                delivery_place,
                breastfeeding_hours
            )

            risk = result["level_akhir"]
            risk_color = {
                "RENDAH": "green",
                "SEDANG": "orange",
                "TINGGI": "red"
            }.get(risk, "gray")

            st.markdown("---")
            st.markdown(
                f"### Tingkat hasil gabungan: :{risk_color}[{risk}]"
            )

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Skor aturan", result["skor_aturan"])
            metric2.metric("Probabilitas model", f"{result['probabilitas'] * 100:.1f}%")
            metric3.metric("Level aturan", result["level_aturan"])

            st.write(f"**Level dari model ML:** {result['level_ml']}")
            st.write("**Faktor aturan yang terdeteksi:**")
            reasons = result["alasan"]
            if reasons:
                for reason in reasons:
                    st.write(f"- {reason}")
            else:
                st.write("- Tidak ada faktor dari daftar aturan yang terpenuhi.")

            st.info(f"Catatan rekomendasi dalam prototipe: {result['rekomendasi']}")
            st.caption(
                "Ambang batas dan rekomendasi pada SPK perlu divalidasi "
                "oleh tenaga kesehatan serta didukung sumber ilmiah sebelum "
                "digunakan di luar demonstrasi akademik."
            )
        except Exception as error:
            st.error(f"Perhitungan SPK gagal: {error}")
            st.exception(error)

# SIDEBAR
with st.sidebar:
    st.title("Neonatal ML")
    st.write("Projek Akhir Pembelajaran Mesin")
    st.divider()
    st.write(f"Jumlah baris dataset: **{len(df)}**")
    st.write(f"Jumlah fitur: **{len(NUM) + len(CAT)}**")
    st.caption("Prototipe akademik – bukan alat diagnosis.")

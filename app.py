# app.py — Aplikasi Web Segmentasi Risiko Kardiovaskular
# Kelompok: Teknik Informatika — Universitas 17 Agustus 1945 Surabaya
# Mata Kuliah: Pemelajaran Mesin 2025-2026
#
# Cara menjalankan:
#   pip install streamlit scikit-learn pandas numpy
#   streamlit run app.py
#
# Pastikan file cardio_clustering_model.pkl ada di direktori yang sama.

import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ── Konfigurasi halaman ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Segmentasi Risiko Kardiovaskular",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS kustom ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .risk-card {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .risk-low    { background-color: #d4edda; border-left: 5px solid #28a745; }
    .risk-medium { background-color: #fff3cd; border-left: 5px solid #ffc107; }
    .risk-high   { background-color: #f8d7da; border-left: 5px solid #dc3545; }
    .metric-box  { text-align: center; padding: 0.5rem; background: #f8f9fa;
                   border-radius: 0.3rem; margin: 0.2rem; }
</style>
""", unsafe_allow_html=True)


# ── Muat model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open("cardio_clustering_model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None


artifacts = load_model()

# Konstanta
FITUR_MODEL = [
    "age_years", "bmi", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "gender"
]

CLUSTER_INFO = {
    "Risiko Rendah": {
        "icon": "🟢",
        "warna_css": "risk-low",
        "cardio_pct": "~44%",
        "rekomendasi": (
            "Kondisi pasien relatif baik. Pertahankan gaya hidup sehat, "
            "lakukan pemeriksaan rutin tahunan, dan jaga pola makan bergizi seimbang."
        ),
        "program": [
            "Edukasi gaya hidup sehat berkala",
            "Pemeriksaan kesehatan tahunan",
            "Olahraga rutin minimal 150 menit/minggu",
        ],
    },
    "Risiko Sedang": {
        "icon": "🟡",
        "warna_css": "risk-medium",
        "cardio_pct": "~47%",
        "rekomendasi": (
            "Beberapa indikator perlu mendapat perhatian lebih. "
            "Disarankan pemeriksaan tekanan darah setiap 6 bulan, "
            "konsultasi gizi, dan program olahraga terstruktur."
        ),
        "program": [
            "Pemeriksaan tekanan darah setiap 6 bulan",
            "Konseling gizi dan kontrol berat badan",
            "Program olahraga terstruktur bersama fisioterapis",
            "Pemantauan kadar kolesterol dan glukosa",
        ],
    },
    "Risiko Tinggi": {
        "icon": "🔴",
        "warna_css": "risk-high",
        "cardio_pct": "~73%",
        "rekomendasi": (
            "Pasien memiliki profil risiko tinggi terhadap penyakit kardiovaskular. "
            "Segera konsultasikan ke dokter spesialis jantung dan ikuti program "
            "pengelolaan hipertensi serta berat badan secara intensif."
        ),
        "program": [
            "Konsultasi dokter spesialis jantung segera",
            "Program pengelolaan hipertensi intensif",
            "Pengelolaan berat badan dan diet ketat",
            "Pemantauan rutin setiap bulan",
            "Edukasi tanda-tanda serangan jantung",
        ],
    },
}


# ── Header utama ──────────────────────────────────────────────────────────────
st.title("❤️ Sistem Segmentasi Profil Risiko Kardiovaskular")
st.markdown(
    "Aplikasi ini menggunakan **K-Means Clustering** untuk mengelompokkan pasien "
    "berdasarkan karakteristik kesehatan menjadi tiga segmen risiko kardiovaskular."
)
st.warning(
    "⚠️ **Disclaimer:** Hasil segmentasi ini **bukan diagnosis medis** dan hanya "
    "digunakan sebagai alat bantu pengambilan keputusan berbasis data oleh tenaga kesehatan."
)
st.divider()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Informasi Model")

    if artifacts:
        metrics = artifacts.get("metrics", {})
        st.metric("Algoritma", "K-Means Clustering")
        st.metric("Jumlah Cluster (K)", artifacts.get("best_k", 3))
        st.metric("Silhouette Score", f"{metrics.get('silhouette', 0):.4f}")
        st.metric("Davies-Bouldin Index", f"{metrics.get('davies_bouldin', 0):.4f}")
        st.metric("Calinski-Harabasz", f"{metrics.get('calinski_harabasz', 0):.0f}")
    else:
        st.warning("Model belum dimuat. Pastikan file `cardio_clustering_model.pkl` tersedia.")

    st.divider()
    st.markdown("**Dataset:**")
    st.caption("Cardiovascular Disease Dataset (Kaggle)")
    st.caption("70.000 pasien, 13 fitur")
    st.divider()
    st.markdown("**Dikembangkan oleh:**")
    st.caption("Program Studi Teknik Informatika")
    st.caption("Universitas 17 Agustus 1945 Surabaya")
    st.caption("Mata Kuliah: Pemelajaran Mesin — 2025-2026")


# ── Cek ketersediaan model ────────────────────────────────────────────────────
if not artifacts:
    st.error(
        "❌ File model `cardio_clustering_model.pkl` tidak ditemukan. "
        "Jalankan notebook PBL Pertemuan 15 terlebih dahulu untuk menghasilkan file model, "
        "lalu letakkan di direktori yang sama dengan `app.py`."
    )
    st.stop()

kmeans    = artifacts["kmeans"]
scaler    = artifacts["scaler"]
fitur     = artifacts.get("fitur_model", FITUR_MODEL)
label_map = artifacts["label_map"]


# ── Tab ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Individu",
    "📋 Prediksi Batch (CSV)",
    "ℹ️ Panduan Cluster"
])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDIKSI INDIVIDU
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Input Data Pasien")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🧑 Data Demografis**")
        age_years = st.number_input("Usia (tahun)", min_value=18, max_value=100,
                                     value=50, step=1)
        gender    = st.selectbox(
            "Jenis Kelamin",
            options=[1, 2],
            format_func=lambda x: "Perempuan (1)" if x == 1 else "Laki-laki (2)"
        )
        height_cm = st.number_input("Tinggi Badan (cm)", min_value=100, max_value=220,
                                     value=165, step=1)
        weight_kg = st.number_input("Berat Badan (kg)", min_value=30, max_value=200,
                                     value=70, step=1)
        bmi = weight_kg / (height_cm / 100) ** 2
        bmi_kategori = (
            "Kurus" if bmi < 18.5 else
            "Normal" if bmi < 25 else
            "Overweight" if bmi < 30 else "Obesitas"
        )
        st.info(f"BMI dihitung otomatis: **{bmi:.2f}** ({bmi_kategori})")

    with col2:
        st.markdown("**🩺 Tekanan Darah & Metabolik**")
        ap_hi = st.number_input("Tekanan Darah Sistolik (mmHg)",
                                 min_value=60, max_value=250, value=120, step=1)
        ap_lo = st.number_input("Tekanan Darah Diastolik (mmHg)",
                                 min_value=40, max_value=200, value=80, step=1)
        if ap_hi <= ap_lo:
            st.warning("⚠️ Sistolik harus lebih besar dari diastolik.")

        cholesterol = st.selectbox(
            "Kadar Kolesterol",
            options=[1, 2, 3],
            format_func=lambda x: {
                1: "1 — Normal",
                2: "2 — Di atas normal",
                3: "3 — Jauh di atas normal"
            }[x]
        )
        gluc = st.selectbox(
            "Kadar Glukosa",
            options=[1, 2, 3],
            format_func=lambda x: {
                1: "1 — Normal",
                2: "2 — Di atas normal",
                3: "3 — Jauh di atas normal"
            }[x]
        )

    with col3:
        st.markdown("**🏃 Gaya Hidup**")
        smoke = st.radio(
            "Apakah merokok?",
            options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya",
            horizontal=True
        )
        alco = st.radio(
            "Konsumsi alkohol?",
            options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya",
            horizontal=True
        )
        active = st.radio(
            "Aktif berolahraga?",
            options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya",
            horizontal=True,
            index=1
        )

    st.divider()

    if st.button("🔍 Prediksi Profil Risiko", type="primary", use_container_width=True):
        if ap_hi <= ap_lo:
            st.error("Perbaiki nilai tekanan darah sebelum melanjutkan.")
        else:
            input_df = pd.DataFrame([{
                "age_years": float(age_years),
                "bmi": float(bmi),
                "ap_hi": float(ap_hi),
                "ap_lo": float(ap_lo),
                "cholesterol": float(cholesterol),
                "gluc": float(gluc),
                "smoke": float(smoke),
                "alco": float(alco),
                "active": float(active),
                "gender": float(gender),
            }])[fitur]

            X_in    = scaler.transform(input_df)
            cluster = int(kmeans.predict(X_in)[0])
            label   = label_map[cluster]
            info    = CLUSTER_INFO[label]

            # ── Tampilkan hasil ───────────────────────────────────────────────
            st.subheader("Hasil Prediksi")

            col_r1, col_r2 = st.columns([1, 2])

            with col_r1:
                st.metric("Cluster", f"Cluster {cluster}")
                st.metric("Profil Risiko", f"{info['icon']} {label}")
                st.metric("BMI", f"{bmi:.2f} ({bmi_kategori})")
                st.metric("Proporsi Cardio di Cluster", info["cardio_pct"])

            with col_r2:
                css_class = info["warna_css"]
                st.markdown(
                    f'<div class="risk-card {css_class}">'
                    f"<strong>Rekomendasi:</strong><br>{info['rekomendasi']}"
                    f"</div>",
                    unsafe_allow_html=True
                )
                st.markdown("**Program yang Disarankan:**")
                for prog in info["program"]:
                    st.markdown(f"  ✔️ {prog}")

            # Jarak ke semua centroid
            st.markdown("**Jarak ke Setiap Centroid:**")
            distances = kmeans.transform(X_in)[0]
            df_dist = pd.DataFrame({
                "Cluster": [f"Cluster {i} — {label_map[i]}" for i in range(len(distances))],
                "Jarak ke Centroid": [f"{d:.4f}" for d in distances],
                "Terpilih": ["✅" if i == cluster else "" for i in range(len(distances))]
            })
            st.dataframe(df_dist, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — PREDIKSI BATCH
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Prediksi Massal dari File CSV")
    st.markdown(
        "Upload file CSV dengan kolom berikut: "
        "`age` (hari), `height` (cm), `weight` (kg), `ap_hi`, `ap_lo`, "
        "`cholesterol` (1/2/3), `gluc` (1/2/3), `smoke` (0/1), `alco` (0/1), "
        "`active` (0/1), `gender` (1/2)"
    )

    # Template download
    template_df = pd.DataFrame([
        {"age": 18393, "height": 168, "weight": 62,
         "ap_hi": 110, "ap_lo": 80, "cholesterol": 1,
         "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "gender": 2},
        {"age": 20228, "height": 156, "weight": 85,
         "ap_hi": 140, "ap_lo": 90, "cholesterol": 3,
         "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "gender": 1},
    ])
    st.download_button(
        label="📥 Download Template CSV",
        data=template_df.to_csv(index=False),
        file_name="template_prediksi_batch.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Upload File CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file, sep=None, engine="python")
            st.success(f"File dimuat: **{len(df_upload):,} baris**")

            # Preprocessing
            df_upload["age_years"] = (df_upload["age"] / 365.25).round(1)
            df_upload["bmi"]       = (
                df_upload["weight"] / (df_upload["height"] / 100) ** 2
            ).round(2)

            # Prediksi
            X_batch           = scaler.transform(df_upload[fitur])
            df_upload["cluster"]       = kmeans.predict(X_batch)
            df_upload["label_cluster"] = df_upload["cluster"].map(label_map)

            # Ringkasan
            st.subheader("Ringkasan Hasil")
            col_s1, col_s2, col_s3 = st.columns(3)
            for col, lbl in zip(
                [col_s1, col_s2, col_s3],
                ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]
            ):
                n   = (df_upload["label_cluster"] == lbl).sum()
                pct = n / len(df_upload) * 100
                icon = CLUSTER_INFO[lbl]["icon"]
                col.metric(f"{icon} {lbl}", f"{n:,} pasien ({pct:.1f}%)")

            # Tabel preview
            st.subheader("Preview Hasil (20 baris pertama)")
            tampil_cols = ["age_years", "bmi", "ap_hi", "ap_lo",
                            "cholesterol", "gluc", "cluster", "label_cluster"]
            st.dataframe(
                df_upload[tampil_cols].head(20),
                use_container_width=True
            )

            # Download hasil
            st.download_button(
                label="📥 Download Hasil Prediksi Lengkap",
                data=df_upload.to_csv(index=False),
                file_name="hasil_prediksi_batch.csv",
                mime="text/csv"
            )

        except KeyError as e:
            st.error(f"Kolom tidak ditemukan: {e}. Pastikan format CSV sesuai template.")
        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — PANDUAN CLUSTER
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Panduan Interpretasi Cluster")

    for label, info in CLUSTER_INFO.items():
        css = info["warna_css"]
        st.markdown(
            f'<div class="risk-card {css}">'
            f"<h4>{info['icon']} {label}</h4>"
            f"<strong>Proporsi Cardio dalam Cluster:</strong> {info['cardio_pct']}<br>"
            f"<strong>Rekomendasi:</strong> {info['rekomendasi']}"
            f"</div>",
            unsafe_allow_html=True
        )
        st.markdown("**Program yang Disarankan:**")
        for prog in info["program"]:
            st.markdown(f"  - {prog}")
        st.markdown("")

    st.divider()
    st.subheader("Fitur yang Digunakan Model")
    fitur_desc = {
        "age_years":   "Usia pasien dalam tahun",
        "bmi":         "Body Mass Index (berat/tinggi²)",
        "ap_hi":       "Tekanan darah sistolik (mmHg)",
        "ap_lo":       "Tekanan darah diastolik (mmHg)",
        "cholesterol": "Kadar kolesterol (1=Normal, 2=Tinggi, 3=Sangat Tinggi)",
        "gluc":        "Kadar glukosa (1=Normal, 2=Tinggi, 3=Sangat Tinggi)",
        "smoke":       "Status merokok (0=Tidak, 1=Ya)",
        "alco":        "Konsumsi alkohol (0=Tidak, 1=Ya)",
        "active":      "Aktivitas fisik (0=Tidak Aktif, 1=Aktif)",
        "gender":      "Jenis kelamin (1=Perempuan, 2=Laki-laki)",
    }
    df_fitur = pd.DataFrame([
        {"Fitur": k, "Deskripsi": v}
        for k, v in fitur_desc.items()
    ])
    st.dataframe(df_fitur, use_container_width=True, hide_index=True)

    st.divider()
    st.caption(
        "⚠️ Model ini adalah alat bantu analisis berbasis data, "
        "bukan pengganti diagnosis medis profesional. "
        "Selalu konsultasikan hasil kepada tenaga kesehatan yang berkompeten."
    )

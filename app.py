from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="CarRisk | Dashboard Risiko Mobil Bekas",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_RandomForest.joblib"

NAVY = "#102A43"
BLUE = "#2F80ED"
TEAL = "#20A38A"
GOLD = "#D89B16"
RED = "#C94A4A"
BG = "#F4F7FB"

st.markdown(
    f"""
    <style>
      .stApp {{ background: {BG}; }}
      [data-testid="stSidebar"] {{ background: {NAVY}; }}
      [data-testid="stSidebar"] * {{ color: #F7FAFC !important; }}
      .hero {{
        background: linear-gradient(115deg, {NAVY} 0%, #1F4E79 68%, {BLUE} 100%);
        padding: 1.45rem 1.65rem; border-radius: 18px; color: white;
        margin-bottom: 1.1rem;
      }}
      .hero h1 {{ color: white; margin: 0 0 .25rem 0; font-size: 2rem; }}
      .hero p {{ color: #EAF2F8; margin: 0; }}
      .metric-card {{
        background: white; border: 1px solid #E1E8F0; border-radius: 14px;
        padding: 1rem 1.1rem; min-height: 104px;
        box-shadow: 0 2px 8px rgba(16,42,67,.04);
      }}
      .metric-label {{ color: #627D98; font-size: .82rem; }}
      .metric-value {{ color: {NAVY}; font-size: 1.65rem; font-weight: 750; }}
      .small-note {{ color: #627D98; font-size: .83rem; }}
      .risk-low {{ background:#E6F4EA; color:#176B3A; padding:.7rem .9rem; border-radius:10px; font-weight:750; }}
      .risk-medium {{ background:#FFF4D6; color:#8A5A00; padding:.7rem .9rem; border-radius:10px; font-weight:750; }}
      .risk-high {{ background:#FDE8E7; color:#A52822; padding:.7rem .9rem; border-radius:10px; font-weight:750; }}
      h1,h2,h3 {{ color: {NAVY}; }}
      div[data-testid="stDataFrame"] {{ background:white; border-radius:12px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Test-set metrics transcribed from the final research report and executed LoRA notebook.
MODEL_RESULTS = pd.DataFrame([
    {"Model": "Decision Tree", "Kondisi": "Semantic Deletion", "Representasi": "N-Gram",
     "Accuracy": 73.30, "Precision Macro": 73.58, "Recall Macro": 75.09, "Macro F1": 73.92},
    {"Model": "Random Forest", "Kondisi": "Random Insertion", "Representasi": "N-Gram",
     "Accuracy": 74.55, "Precision Macro": 75.57, "Recall Macro": 74.21, "Macro F1": 74.74},
    {"Model": "BiLSTM", "Kondisi": "EDA Combined", "Representasi": "Urutan token",
     "Accuracy": 76.34, "Precision Macro": 74.24, "Recall Macro": 77.73, "Macro F1": 75.66},
    {"Model": "IndoBERT Full Fine-Tuning", "Kondisi": "Semantic Insertion", "Representasi": "IndoBERT tokenizer",
     "Accuracy": 83.94, "Precision Macro": 84.92, "Recall Macro": 85.66, "Macro F1": 84.95},
    {"Model": "IndoBERT + LoRA", "Kondisi": "Semantic Insertion", "Representasi": "IndoBERT + LoRA (r=8)",
     "Accuracy": 76.744, "Precision Macro": 76.001, "Recall Macro": 79.451, "Macro F1": 77.321},
])

VALIDATION_RESULTS = pd.DataFrame([
    {"Model": "Decision Tree", "Macro F1 Validation": 76.04},
    {"Model": "Random Forest", "Macro F1 Validation": 76.05},
    {"Model": "BiLSTM", "Macro F1 Validation": 77.87},
    {"Model": "IndoBERT Full Fine-Tuning", "Macro F1 Validation": 86.27},
    {"Model": "IndoBERT + LoRA", "Macro F1 Validation": 78.90},
])

CLASS_DISTRIBUTION = pd.DataFrame([
    {"Kategori": "Risiko Rendah", "Jumlah": 6244, "Persentase": 55.85},
    {"Kategori": "Risiko Sedang", "Jumlah": 3389, "Persentase": 30.31},
    {"Kategori": "Risiko Tinggi", "Jumlah": 1547, "Persentase": 13.84},
])

SPLIT_DATA = pd.DataFrame([
    {"Subset": "Training", "Jumlah": 7826, "Proporsi": "70%"},
    {"Subset": "Validation", "Jumlah": 1118, "Proporsi": "10%"},
    {"Subset": "Testing", "Jumlah": 2236, "Proporsi": "20%"},
])

RF_CLASS_REPORT = pd.DataFrame([
    {"Kategori": "Risiko Rendah", "Precision": 80.28, "Recall": 76.94, "F1-score": 78.58, "Support": 1249},
    {"Kategori": "Risiko Sedang", "Precision": 61.84, "Recall": 69.32, "F1-score": 65.37, "Support": 678},
    {"Kategori": "Risiko Tinggi", "Precision": 84.59, "Recall": 76.38, "F1-score": 80.27, "Support": 309},
])

LORA_CLASS_REPORT = pd.DataFrame([
    {"Kategori": "Risiko Rendah", "Precision": 86.52, "Recall": 75.02, "F1-score": 80.36, "Support": 1249},
    {"Kategori": "Risiko Sedang", "Precision": 62.69, "Recall": 74.34, "F1-score": 68.02, "Support": 678},
    {"Kategori": "Risiko Tinggi", "Precision": 78.80, "Recall": 89.00, "F1-score": 83.59, "Support": 309},
])

RF_CM = np.array([[961, 275, 13], [178, 470, 30], [58, 15, 236]])
LABELS = ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="small-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(title, subtitle):
    st.markdown(f"<h2>{title}</h2><p class='small-note'>{subtitle}</p>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model Random Forest...")
def load_model(model_path: str):
    """Load model once per app process; viewers do not upload or retrain it."""
    return joblib.load(model_path)


st.sidebar.markdown("## 🚗 CarRisk")
st.sidebar.caption("Dashboard klasifikasi risiko mobil bekas")
page = st.sidebar.radio(
    "Navigasi",
    ["Ringkasan", "Eksplorasi Data", "Evaluasi Model", "Prediksi Risiko", "Tentang"],
)
st.sidebar.divider()
st.sidebar.caption("Model prediksi: Random Forest + CountVectorizer N-Gram.")
st.sidebar.caption("Hasil evaluasi LoRA ditampilkan sebagai eksperimen pembanding.")

if page == "Ringkasan":
    st.markdown(
        """
        <div class="hero">
          <h1>CarRisk Analytics</h1>
          <p>Dashboard klasifikasi tingkat risiko mobil bekas berdasarkan teks deskripsi iklan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Dataset awal", "13.000", "baris iklan")
    with c2:
        metric_card("Data setelah audit", "11.180", "dokumen unik")
    with c3:
        metric_card("Random Forest · Macro F1", "74,74%", "model utama penelitian")
    with c4:
        metric_card("IndoBERT + LoRA · Macro F1", "77,32%", "eksperimen fine-tuning efisien")

    st.markdown("### Gambaran penelitian")
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown(
            """
            Penelitian membangun klasifikasi teks untuk membantu calon pembeli melakukan **penyaringan awal**
            terhadap iklan mobil bekas. Model mempelajari pola deskripsi iklan dan mengelompokkan teks ke
            dalam tiga kategori risiko.

            **Tiga kategori target**
            - 🟢 Risiko Rendah
            - 🟡 Risiko Sedang
            - 🔴 Risiko Tinggi
            """
        )
        st.info(
            "Prediksi bukan hasil inspeksi mekanik atau verifikasi legal kendaraan. "
            "Keputusan pembelian tetap memerlukan pemeriksaan langsung."
        )
    with right:
        fig = px.bar(
            MODEL_RESULTS,
            x="Model",
            y="Macro F1",
            text=MODEL_RESULTS["Macro F1"].map(lambda x: f"{x:.2f}%"),
            color="Model",
            title="Macro F1 pada test set",
            range_y=[0, 100],
        )
        fig.update_layout(showlegend=False, yaxis_title="Macro F1 (%)", xaxis_title="", plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Alur sistem")
    st.markdown(
        """
        **Deskripsi iklan → Normalisasi teks → CountVectorizer N-Gram → Random Forest → Kategori risiko**

        Dataset dibagi secara stratified menjadi 70% training, 10% validation, dan 20% testing.
        Pemilihan konfigurasi dilakukan berdasarkan Macro F1 validation; test set digunakan untuk evaluasi akhir.
        """
    )

elif page == "Eksplorasi Data":
    page_header("Eksplorasi Dataset", "Ringkasan audit, distribusi kelas, dan pembagian data.")
    a, b, c = st.columns(3)
    with a:
        metric_card("Teks kosong", "64", "dikeluarkan saat audit")
    with b:
        metric_card("Kelompok konflik label", "45", "melibatkan 1.202 baris")
    with c:
        metric_card("Duplikasi akhir dihapus", "554", "setelah teks kosong dan konflik ditangani")

    st.markdown("### Distribusi label setelah audit")
    fig = px.bar(
        CLASS_DISTRIBUTION,
        x="Kategori",
        y="Jumlah",
        text="Jumlah",
        color="Kategori",
        title="11.180 dokumen unik",
        color_discrete_map={
            "Risiko Rendah": "#20A36B",
            "Risiko Sedang": "#E5A000",
            "Risiko Tinggi": "#D64545",
        },
    )
    fig.update_layout(showlegend=False, plot_bgcolor="white", xaxis_title="", yaxis_title="Jumlah dokumen")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(CLASS_DISTRIBUTION, use_container_width=True, hide_index=True)

    st.markdown("### Pembagian data")
    st.dataframe(SPLIT_DATA, use_container_width=True, hide_index=True)
    st.caption(
        "Pemeriksaan notebook melaporkan tidak ada overlap teks identik antar-subset "
        "training, validation, dan testing."
    )

elif page == "Evaluasi Model":
    page_header(
        "Evaluasi dan Perbandingan Model",
        "Hasil konfigurasi terpilih pada test set; LoRA merupakan eksperimen tambahan IndoBERT.",
    )
    st.markdown("### Perbandingan performa pada test set")
    formatted = MODEL_RESULTS.copy()
    st.dataframe(
        formatted.style.format({
            "Accuracy": "{:.2f}%",
            "Precision Macro": "{:.2f}%",
            "Recall Macro": "{:.2f}%",
            "Macro F1": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig = px.bar(
        MODEL_RESULTS,
        x="Model",
        y="Macro F1",
        color="Model",
        text=MODEL_RESULTS["Macro F1"].map(lambda x: f"{x:.2f}%"),
        title="Macro F1 test set",
        range_y=[0, 100],
    )
    fig.update_layout(showlegend=False, plot_bgcolor="white", yaxis_title="Macro F1 (%)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Perbandingan validasi dan test")
    st.dataframe(VALIDATION_RESULTS, use_container_width=True, hide_index=True)
    st.caption(
        "Macro F1 validation digunakan untuk pemilihan checkpoint/konfigurasi. "
        "Macro F1 test digunakan untuk pelaporan performa akhir."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("### Detail Random Forest per kelas")
        st.dataframe(
            RF_CLASS_REPORT.style.format({
                "Precision": "{:.2f}%",
                "Recall": "{:.2f}%",
                "F1-score": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )
        fig_cm = go.Figure(data=go.Heatmap(
            z=RF_CM,
            x=LABELS,
            y=LABELS,
            colorscale="Blues",
            text=RF_CM,
            texttemplate="%{text}",
            showscale=True,
        ))
        fig_cm.update_layout(
            xaxis_title="Prediksi",
            yaxis_title="Aktual",
            yaxis=dict(autorange="reversed"),
            height=390,
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.warning(
            "Pada Random Forest, kelas Risiko Sedang memiliki F1-score terendah (65,37%). "
            "Sebanyak 178 data Risiko Sedang diprediksi sebagai Risiko Rendah."
        )

    with right:
        st.markdown("### Detail IndoBERT + LoRA per kelas")
        st.dataframe(
            LORA_CLASS_REPORT.style.format({
                "Precision": "{:.2f}%",
                "Recall": "{:.2f}%",
                "F1-score": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("### Konfigurasi LoRA")
        st.write(
            "- Rank (r): **8**\n"
            "- Alpha: **16**\n"
            "- Dropout: **0,10**\n"
            "- Target modules: **Query dan Value**\n"
            "- Parameter dilatih: **297.219 / 124.740.870 (0,2383%)**"
        )
        st.info(
            "Macro F1 LoRA 77,32%, lebih rendah 7,63 poin persentase daripada IndoBERT "
            "full fine-tuning (84,95%). LoRA mengurangi jumlah parameter yang dilatih, "
            "dengan kompromi performa pada eksperimen ini."
        )

    st.caption(
        "Angka evaluasi berasal dari laporan penelitian dan output notebook LoRA. "
        "Dashboard tidak melakukan training ulang."
    )

elif page == "Prediksi Risiko":
    page_header(
        "Prediksi Risiko Iklan Mobil Bekas",
        "Masukkan deskripsi iklan untuk memperoleh prediksi dari model Random Forest yang sudah dilatih.",
    )
    st.write(
        "Prediksi menggunakan Random Forest dengan Random Insertion dan fitur N-Gram, "
        "sesuai konfigurasi terbaik Random Forest pada laporan."
    )

    if not MODEL_PATH.exists():
        st.warning(
            "Model Random Forest (.joblib) belum ada di folder `models/`. "
            "Halaman analitik tetap dapat dibuka, tetapi prediksi langsung baru aktif "
            "setelah file model dimasukkan ke repository GitHub."
        )
        st.code(
            "models/\n"
            "└── best_RandomForest.joblib",
            language="text",
        )
        st.markdown(
            "File model dibuat dari dataset penelitian dengan skrip `train_random_forest.py`. "
            "Jangan unggah dataset mentah ke repository publik."
        )
    else:
        try:
            model = load_model(str(MODEL_PATH))
        except Exception as exc:
            st.error(f"Model gagal dimuat. Periksa versi scikit-learn/joblib yang digunakan saat training. Detail: {exc}")
            st.stop()

        st.success("Model Random Forest berhasil dimuat dari server.")
        description = st.text_area(
            "Deskripsi iklan mobil bekas",
            height=180,
            placeholder=(
                "Contoh: Toyota Avanza 2018, transmisi matic, kilometer 65.000, "
                "pajak hidup, surat lengkap, mesin normal..."
            ),
        )
        if st.button("Analisis tingkat risiko", type="primary", disabled=not description.strip()):
            normalized = " ".join(description.lower().split())
            prediction = str(model.predict([normalized])[0]).strip().lower()
            st.markdown("### Hasil prediksi")

            if "tinggi" in prediction:
                st.markdown('<div class="risk-high">🔴 RISIKO TINGGI</div>', unsafe_allow_html=True)
            elif "sedang" in prediction:
                st.markdown('<div class="risk-medium">🟡 RISIKO SEDANG</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="risk-low">🟢 RISIKO RENDAH</div>', unsafe_allow_html=True)

            st.write(f"Kategori model: **{prediction.title()}**")
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([normalized])[0]
                classes = getattr(model, "classes_", None)
                if classes is None and hasattr(model, "named_steps"):
                    classes = model.named_steps["classifier"].classes_
                prob_df = pd.DataFrame({
                    "Kategori": [str(x).title() for x in classes],
                    "Probabilitas": probabilities * 100,
                }).sort_values("Probabilitas", ascending=False)
                fig = px.bar(
                    prob_df,
                    x="Kategori",
                    y="Probabilitas",
                    color="Kategori",
                    title="Distribusi probabilitas prediksi",
                    range_y=[0, 100],
                )
                fig.update_layout(showlegend=False, plot_bgcolor="white", yaxis_title="Probabilitas (%)")
                st.plotly_chart(fig, use_container_width=True)

            st.info(
                "Gunakan hasil ini hanya sebagai penyaringan awal. Lakukan inspeksi mekanik, "
                "pemeriksaan dokumen, dan verifikasi riwayat kendaraan sebelum membeli."
            )

elif page == "Tentang":
    page_header("Tentang Dashboard", "Informasi model, batasan, dan cara kerja aplikasi.")
    st.markdown(
        """
        ### Tujuan
        Dashboard ini menyajikan hasil penelitian klasifikasi tingkat risiko mobil bekas
        berdasarkan teks deskripsi iklan.

        ### Model prediksi langsung
        Prediksi interaktif menggunakan **Random Forest + CountVectorizer N-Gram**.
        IndoBERT full fine-tuning dan IndoBERT + LoRA ditampilkan sebagai model pembanding
        pada halaman Evaluasi Model.

        ### Batasan
        - Model hanya membaca teks deskripsi iklan.
        - Model tidak memeriksa foto, kondisi fisik, nomor rangka/mesin, atau keaslian dokumen.
        - Label prediksi mengikuti pola label pada dataset, bukan diagnosis teknis kendaraan.
        - Prediksi Risiko Rendah bukan jaminan kendaraan bebas masalah.
        - Keputusan pembelian harus didukung inspeksi mekanik dan verifikasi dokumen.

        ### Dataset dan pembagian
        Dataset awal: 13.000 baris. Setelah audit: 11.180 dokumen unik.
        Pembagian stratified: 70% training, 10% validation, dan 20% testing.
        """
    )

st.sidebar.divider()
st.sidebar.caption("CarRisk · Proyek Machine Learning")

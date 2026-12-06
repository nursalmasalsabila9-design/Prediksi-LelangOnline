import os
import joblib
import pandas as pd
import streamlit as st

# ==================================================
# KONFIGURASI HALAMAN
# ==================================================
st.set_page_config(
    page_title="Auction Insight | Analisis Lelang",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# MODE TAMPILAN
# ==================================================
with st.sidebar:
    st.markdown("## Auction Insight")
    st.caption("Sistem analisis dan prediksi harga akhir lelang")
    st.divider()

    mode_tampilan = st.radio(
        "Mode Tampilan",
        ["Light Mode", "Dark Mode"],
        horizontal=True
    )

if mode_tampilan == "Dark Mode":
    warna_latar = "#101827"
    warna_panel = "#1B293D"
    warna_panel_kedua = "#22334A"
    warna_teks = "#F1F5F9"
    warna_teks_sekunder = "#AAB8CC"
    warna_batas = "#34465F"
    warna_input = "#24354C"
    warna_aksen = "#38BDF8"
    warna_aksen_kedua = "#2DD4BF"
    warna_emas = "#FBBF24"
else:
    warna_latar = "#F2F6FC"
    warna_panel = "#FFFFFF"
    warna_panel_kedua = "#E8F0FA"
    warna_teks = "#172033"
    warna_teks_sekunder = "#52647A"
    warna_batas = "#D6E1EF"
    warna_input = "#FFFFFF"
    warna_aksen = "#2563EB"
    warna_aksen_kedua = "#0F9D91"
    warna_emas = "#B7791F"

# ==================================================
# STYLE DINAMIS
# ==================================================
st.markdown(f"""
<style>
    .stApp {{
        background-color: {warna_latar};
        color: {warna_teks};
    }}

    [data-testid="stSidebar"] {{
        background-color: {warna_panel};
        border-right: 1px solid {warna_batas};
    }}

    [data-testid="stSidebar"] * {{
        color: {warna_teks};
    }}

    .hero {{
        background: linear-gradient(
            120deg,
            #172033 0%,
            #24466B 60%,
            #0F766E 100%
        );
        padding: 30px 34px;
        border-radius: 18px;
        margin-bottom: 25px;
        border: 1px solid #355778;
    }}

    .hero-label {{
        color: #7DD3FC;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }}

    .hero-title {{
        color: #FFFFFF;
        font-size: 2.35rem;
        font-weight: 800;
        margin-top: 8px;
        margin-bottom: 8px;
    }}

    .hero-description {{
        color: #D8E6F5;
        font-size: 1.05rem;
        max-width: 900px;
        line-height: 1.7;
    }}

    .section-heading {{
        color: {warna_teks};
        font-size: 1.45rem;
        font-weight: 750;
        margin-top: 10px;
        margin-bottom: 4px;
    }}

    .section-description {{
        color: {warna_teks_sekunder};
        font-size: 0.98rem;
        line-height: 1.65;
        margin-bottom: 18px;
    }}

    .info-panel {{
        background: {warna_panel};
        border: 1px solid {warna_batas};
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
    }}

    .info-panel-title {{
        color: {warna_aksen};
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: 8px;
    }}

    .info-panel-text {{
        color: {warna_teks_sekunder};
        font-size: 0.95rem;
        line-height: 1.7;
    }}

    .result-panel {{
        background: linear-gradient(
            135deg,
            {warna_panel},
            {warna_panel_kedua}
        );
        border: 1px solid {warna_batas};
        border-radius: 16px;
        padding: 24px;
        min-height: 145px;
    }}

    .result-label {{
        color: {warna_teks_sekunder};
        font-size: 0.95rem;
    }}

    .result-value {{
        color: {warna_aksen};
        font-size: 2rem;
        font-weight: 800;
        margin-top: 8px;
    }}

    .result-caption {{
        color: {warna_teks_sekunder};
        font-size: 0.85rem;
        margin-top: 8px;
    }}

    div[data-testid="stMetric"] {{
        background-color: {warna_panel};
        border: 1px solid {warna_batas};
        border-radius: 13px;
        padding: 16px;
    }}

    div[data-testid="stForm"] {{
        background-color: {warna_panel};
        border: 1px solid {warna_batas};
        border-radius: 16px;
        padding: 24px;
    }}

    div[data-testid="stExpander"] {{
        background-color: {warna_panel};
        border: 1px solid {warna_batas};
        border-radius: 12px;
    }}

    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] {{
        background-color: {warna_input};
    }}

    .stButton button,
    .stFormSubmitButton button {{
        border-radius: 10px;
        font-weight: 700;
        min-height: 46px;
    }}

    .footer-note {{
        color: {warna_teks_sekunder};
        font-size: 0.85rem;
        line-height: 1.6;
    }}
</style>
""", unsafe_allow_html=True)

# ==================================================
# MEMUAT MODEL DAN DATASET
# ==================================================
@st.cache_resource
def load_model():
    return joblib.load("model_random_forest.pkl")

@st.cache_data
def load_data():
    if os.path.exists("auction.csv"):
        return pd.read_csv("auction.csv")
    return None

try:
    model = load_model()
except Exception:
    st.error(
        "Model tidak dapat dimuat. Pastikan file "
        "`model_random_forest.pkl` berada di folder yang sama dengan `app.py`."
    )
    st.stop()

data = load_data()

# ==================================================
# SIDEBAR: INFORMASI APLIKASI
# ==================================================
with st.sidebar:
    st.divider()

    st.markdown("### Tentang Aplikasi")
    st.write(
        "Auction Insight merupakan aplikasi analisis dan prediksi harga "
        "akhir lelang online. Aplikasi menggunakan informasi barang dan "
        "aktivitas penawaran pada periode awal untuk memperkirakan harga "
        "akhir lelang."
    )

    st.markdown("### Model Prediksi")
    st.write("**Random Forest Regressor**")

    st.markdown("### Hasil Evaluasi")
    st.write("MAE: **91,19 USD**")
    st.write("RMSE: **215,90 USD**")
    st.write("R²: **0,8150**")

    st.divider()
    st.markdown(
        '<div class="footer-note">'
        'Prediksi bersifat estimasi. Hasil aktual dapat berbeda dari '
        'perkiraan model, terutama pada lelang dengan harga tinggi.'
        '</div>',
        unsafe_allow_html=True
    )

# ==================================================
# HEADER
# ==================================================
st.markdown("""
<div class="hero">
    <div class="hero-label">Online Auction Analytics</div>
    <div class="hero-title">Auction Insight</div>
    <div class="hero-description">
        Dashboard untuk memahami data lelang online dan memperkirakan
        harga akhir berdasarkan informasi barang, durasi lelang,
        serta aktivitas penawaran pada periode awal.
    </div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# RINGKASAN DATASET
# ==================================================
st.markdown(
    '<div class="section-heading">Ringkasan Dataset</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-description">'
    'Bagian ini memberikan gambaran umum mengenai data yang digunakan '
    'dalam pengembangan model prediksi, termasuk jumlah aktivitas bid, '
    'jumlah lelang, jenis barang, dan rata-rata harga akhir.'
    '</div>',
    unsafe_allow_html=True
)

if data is not None:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Jumlah Baris Data", f"{len(data):,}")
        st.caption("Jumlah catatan aktivitas bid dalam dataset.")

    with col2:
        jumlah_lelang = data["auctionid"].nunique()
        st.metric("Jumlah Lelang", f"{jumlah_lelang:,}")
        st.caption("Jumlah lelang unik yang tercatat.")

    with col3:
        jumlah_barang = data["item"].nunique()
        st.metric("Jenis Barang", f"{jumlah_barang}")
        st.caption("Jumlah kategori barang yang dianalisis.")

    with col4:
        harga_rata = data["price"].mean()
        st.metric("Rata-rata Harga Akhir", f"${harga_rata:,.2f}")
        st.caption("Rata-rata harga akhir pada dataset.")

    with st.expander("Lihat rincian distribusi data"):
        kolom_barang, kolom_durasi = st.columns(2)

        with kolom_barang:
            st.markdown("**Distribusi berdasarkan barang**")
            tabel_barang = (
                data["item"]
                .value_counts()
                .rename_axis("Nama Barang")
                .reset_index(name="Jumlah Data")
            )
            st.dataframe(
                tabel_barang,
                use_container_width=True,
                hide_index=True
            )

        with kolom_durasi:
            st.markdown("**Distribusi berdasarkan durasi lelang**")
            tabel_durasi = (
                data["auction_type"]
                .value_counts()
                .rename_axis("Durasi Lelang")
                .reset_index(name="Jumlah Data")
            )
            st.dataframe(
                tabel_durasi,
                use_container_width=True,
                hide_index=True
            )
else:
    st.warning(
        "File `auction.csv` tidak ditemukan. Letakkan file tersebut "
        "di folder yang sama dengan `app.py` agar ringkasan dataset dapat ditampilkan."
    )

st.divider()

# ==================================================
# FORM PREDIKSI
# ==================================================
st.markdown(
    '<div class="section-heading">Prediksi Harga Akhir Lelang</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-description">'
    'Masukkan karakteristik barang dan aktivitas penawaran pada periode awal. '
    'Model akan menggunakan informasi tersebut untuk menghasilkan estimasi '
    'harga akhir dalam dolar AS dan rupiah.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("form_prediksi"):
    st.markdown("#### 1. Informasi Barang dan Lelang")
    st.write(
        "Pilih barang yang dilelang, masukkan harga pembukaan, dan tentukan "
        "durasi lelang sesuai informasi yang tersedia."
    )

    kolom1, kolom2 = st.columns(2)

    with kolom1:
        item = st.selectbox(
            "Jenis barang",
            [
                "Palm Pilot M515 PDA",
                "Xbox game console",
                "Cartier wristwatch"
            ]
        )

        openbid = st.number_input(
            "Harga pembukaan (USD)",
            min_value=0.0,
            value=1.0,
            step=1.0
        )

    with kolom2:
        durasi_hari = st.selectbox(
            "Durasi lelang",
            [3, 5, 7],
            format_func=lambda x: f"{x} hari"
        )

        kurs_usd_idr = st.number_input(
            "Kurs USD ke Rupiah",
            min_value=1.0,
            value=18392.0,
            step=100.0,
            help="Nilai kurs dapat disesuaikan dengan kurs yang ingin digunakan."
        )

    st.divider()

    st.markdown("#### 2. Aktivitas Penawaran pada Periode Awal")
    st.write(
        "Masukkan jumlah bid, jumlah penawar, bid tertinggi, dan rata-rata "
        "rating penawar yang tercatat pada periode awal lelang."
    )

    kolom3, kolom4 = st.columns(2)

    with kolom3:
        jumlah_bid_awal = st.number_input(
            "Jumlah bid awal",
            min_value=0,
            value=0,
            step=1,
            help="Total penawaran yang masuk pada periode awal lelang."
        )

        jumlah_penawar_awal = st.number_input(
            "Jumlah penawar awal",
            min_value=0,
            value=0,
            step=1,
            help="Jumlah penawar unik pada periode awal lelang."
        )

    with kolom4:
        bid_tertinggi_awal = st.number_input(
            "Bid tertinggi awal (USD)",
            min_value=0.0,
            value=1.0,
            step=1.0,
            help="Nilai penawaran tertinggi yang masuk pada periode awal."
        )

        rata_rata_rating_penawar = st.number_input(
            "Rata-rata rating penawar",
            value=0.0,
            step=1.0,
            help="Rata-rata rating dari penawar yang terlibat pada periode awal."
        )

    tombol_prediksi = st.form_submit_button(
        "Prediksi Harga Akhir",
        type="primary",
        use_container_width=True
    )

# ==================================================
# HASIL PREDIKSI
# ==================================================
if tombol_prediksi:
    data_input = pd.DataFrame([{
        "openbid": openbid,
        "item": item,
        "durasi_hari": durasi_hari,
        "jumlah_bid_awal": jumlah_bid_awal,
        "bid_tertinggi_awal": bid_tertinggi_awal,
        "jumlah_penawar_awal": jumlah_penawar_awal,
        "rata_rata_rating_penawar": rata_rata_rating_penawar
    }])

    try:
        prediksi_usd = float(model.predict(data_input)[0])
        prediksi_idr = prediksi_usd * kurs_usd_idr

        st.markdown("### Hasil Estimasi Harga")
        st.markdown(
            "Berikut adalah perkiraan harga akhir berdasarkan informasi "
            "lelang yang kamu masukkan."
        )

        hasil1, hasil2 = st.columns(2)

        with hasil1:
            st.markdown(f"""
            <div class="result-panel">
                <div class="result-label">Perkiraan Harga Akhir dalam USD</div>
                <div class="result-value">${prediksi_usd:,.2f}</div>
                <div class="result-caption">
                    Estimasi berdasarkan model Random Forest
                </div>
            </div>
            """, unsafe_allow_html=True)

        with hasil2:
            st.markdown(f"""
            <div class="result-panel">
                <div class="result-label">Perkiraan Harga Akhir dalam Rupiah</div>
                <div class="result-value">Rp{prediksi_idr:,.0f}</div>
                <div class="result-caption">
                    Konversi menggunakan kurs Rp{kurs_usd_idr:,.0f} per USD
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.success(
            "Prediksi berhasil dibuat. Perlu diingat bahwa hasil ini merupakan "
            "estimasi model dan bukan jaminan harga akhir lelang."
        )

        with st.expander("Tinjau kembali informasi yang digunakan"):
            st.dataframe(
                data_input,
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error("Prediksi tidak berhasil dilakukan.")
        st.exception(e)

# ==================================================
# INFORMASI DAN EVALUASI MODEL
# ==================================================
st.divider()

st.markdown(
    '<div class="section-heading">Performa Model Prediksi</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-description">'
    'Performa model dievaluasi menggunakan data testing yang tidak digunakan '
    'saat pelatihan. MAE dan RMSE mengukur kesalahan prediksi, sedangkan '
    'R² menunjukkan kemampuan model menjelaskan variasi harga.'
    '</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("MAE", "91,19 USD")
    st.caption("Rata-rata kesalahan absolut prediksi.")

with m2:
    st.metric("RMSE", "215,90 USD")
    st.caption("Metrik yang lebih sensitif terhadap kesalahan besar.")

with m3:
    st.metric("R²", "0,8150")
    st.caption("Model menjelaskan sekitar 81,5% variasi harga pada data testing.")

st.markdown(f"""
<div class="info-panel">
    <div class="info-panel-title">Mengapa Random Forest dipilih?</div>
    <div class="info-panel-text">
        Dalam pengujian proyek ini, Random Forest menghasilkan MAE dan RMSE
        yang lebih rendah serta nilai R² yang lebih tinggi dibandingkan
        Decision Tree. Oleh karena itu, Random Forest dipilih sebagai model
        utama untuk aplikasi prediksi harga akhir lelang.
        <br><br>
        Walaupun hasil evaluasinya lebih baik, model masih dapat menghasilkan
        kesalahan prediksi, terutama pada lelang dengan harga aktual tinggi.
        Hasil prediksi sebaiknya digunakan sebagai estimasi, bukan sebagai
        kepastian harga transaksi.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="footer-note">'
    'Auction Insight — Proyek analisis dan prediksi harga akhir lelang online.'
    '</div>',
    unsafe_allow_html=True
)

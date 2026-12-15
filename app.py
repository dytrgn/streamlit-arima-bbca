"""Aplikasi web Streamlit untuk Peramalan Saham BBCA dengan Metode Box-Jenkins ARIMA.

Seluruh perhitungan statistik dilakukan sepenuhnya oleh modul `arima_core.py`.
Antarmuka dirancang bersih, ringkas, dan fokus pada hasil ramalan, data & input,
proses perhitungan Box-Jenkins, keandalan out-of-sample, serta perbandingan model.
"""

from __future__ import annotations

from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import arima_core as ac

# Konfigurasi halaman wajib dipanggil paling awal
st.set_page_config(
    page_title="Peramalan Saham BBCA dengan ARIMA",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Konstanta antarmuka (tanpa angka ajaib)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "BBCA_Saham.xlsx"
AUTO_MODEL_OPTION = "Otomatis"
HIST_TAIL_DAYS_FOR_PROJECTION = 60
HORIZON_PRESETS: Dict[str, Optional[int]] = {
    "5 hari": 5,
    "10 hari": 10,
    "15 hari": 15,
    "20 hari": 20,
    "Kustom": None,
}

# Palet warna bersih bernuansa korporat finansial (BCA navy + amber + slate)
COLOR_PRIMARY = "#0A4D8C"
COLOR_ACCENT = "#B8730B"
COLOR_DARK = "#1C2833"
COLOR_SUCCESS = "#146C43"
COLOR_DANGER = "#B02A37"
COLOR_MUTED = "#6C757D"
COLOR_GRID = "#E9ECEF"
COLOR_BAND_FILL = "rgba(184, 115, 11, 0.14)"
COLOR_EVAL_FILL = "rgba(10, 77, 140, 0.12)"


def format_rupiah(value: float, decimals: int = 2) -> str:
    """Memformat angka ke format mata uang Rupiah gaya Indonesia (titik ribuan, koma desimal)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    formatted = f"{value:,.{decimals}f}"
    indo = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"Rp {indo}"


def format_angka_id(value: float, decimals: int = 2) -> str:
    """Memformat angka desimal gaya Indonesia (titik ribuan, koma desimal)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


@st.cache_data(show_spinner=False)
def load_dataset_cached(file_bytes: Optional[bytes], filename: str) -> pd.DataFrame:
    """Memuat dataset Excel dari unggahan pengguna atau file bawaan dengan caching."""
    _ = filename
    if file_bytes is not None:
        return ac.load_data(BytesIO(file_bytes))
    if not DEFAULT_DATA_PATH.exists():
        raise FileNotFoundError(
            "File data bawaan data/BBCA_Saham.xlsx tidak ditemukan di repositori."
        )
    return ac.load_data(DEFAULT_DATA_PATH)


@st.cache_data(show_spinner=False)
def run_analysis_cached(
    data_bytes_key: str,
    df: pd.DataFrame,
    config_dict: Dict[str, Any],
    selected_model_name: Optional[str],
) -> Tuple[Dict[str, Any], float]:
    """Menjalankan pipeline ARIMA dengan cache berdasarkan kunci data, config, dan model."""
    _ = data_bytes_key
    cfg = ac.Config(**config_dict)
    t0 = time.perf_counter()
    result = ac.run_pipeline(df, cfg, model_name=selected_model_name)
    elapsed = time.perf_counter() - t0
    return result, elapsed


def build_excel_export(kandidat_df: pd.DataFrame, metrik_df: pd.DataFrame) -> bytes:
    """Menyusun file Excel di memori (tanpa menulis ke disk) untuk tabel model dan metrik."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        kandidat_df.to_excel(writer, sheet_name="Perbandingan_Model", index=False)
        metrik_df.to_excel(writer, sheet_name="Metrik_Evaluasi", index=False)
    return buffer.getvalue()


def _apply_clean_layout(fig: go.Figure, yaxis_title: str, height: int = 400) -> go.Figure:
    """Menerapkan gaya visual minimalis dengan legenda horizontal di atas grafik."""
    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=height,
        hovermode="x unified",
        yaxis_title=yaxis_title,
        xaxis=dict(showgrid=False, linecolor="#DEE2E6"),
        yaxis=dict(showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
        ),
        margin=dict(l=45, r=20, t=45, b=35),
    )
    return fig


def plot_proyeksi_hero(df_full: pd.DataFrame, proyeksi_df: pd.DataFrame, model_name: str) -> go.Figure:
    """Membuat grafik utama proyeksi N hari kerja bersama riwayat harga terakhir."""
    hist_tail = df_full.tail(HIST_TAIL_DAYS_FOR_PROJECTION)
    fig = go.Figure()

    # Band interval kepercayaan 95% berbasis bobot psi
    fig.add_trace(
        go.Scatter(
            x=proyeksi_df["Tanggal"],
            y=proyeksi_df["Upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=proyeksi_df["Tanggal"],
            y=proyeksi_df["Lower_95"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=COLOR_BAND_FILL,
            name="Kisaran 95% CI (bobot ψ)",
        )
    )
    # Historis aktual
    fig.add_trace(
        go.Scatter(
            x=hist_tail["date"],
            y=hist_tail["close"],
            mode="lines",
            name=f"Aktual ({len(hist_tail)} hari terakhir)",
            line=dict(color=COLOR_DARK, width=2.0),
        )
    )
    # Garis penghubung terakhir -> proyeksi
    bridge_x = [hist_tail["date"].iloc[-1]] + list(proyeksi_df["Tanggal"])
    bridge_y = [hist_tail["close"].iloc[-1]] + list(proyeksi_df["Ramalan"])
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"Ramalan {model_name}",
            line=dict(color=COLOR_ACCENT, width=2.4, dash="dash"),
            marker=dict(size=6, color=COLOR_ACCENT),
        )
    )
    return _apply_clean_layout(fig, yaxis_title="Harga (Rp)", height=420)


def plot_harga_historis(split: Dict[str, Any]) -> go.Figure:
    """Membuat grafik harga penutupan historis untuk data latih dan data uji."""
    train_df = split["train_df"]
    test_df = split["test_df"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=train_df["date"],
            y=train_df["close"],
            mode="lines",
            name="Data Latih",
            line=dict(color=COLOR_PRIMARY, width=1.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_df["date"],
            y=test_df["close"],
            mode="lines",
            name="Data Uji",
            line=dict(color=COLOR_ACCENT, width=1.8),
        )
    )
    fig.add_vline(x=test_df["date"].iloc[0], line_dash="dash", line_color=COLOR_MUTED)
    return _apply_clean_layout(fig, yaxis_title="Harga Penutupan (Rp)", height=360)


def plot_seri_diff(split: Dict[str, Any], d: int) -> go.Figure:
    """Membuat grafik seri data latih setelah differencing orde d."""
    train_df = split["train_df"]
    diff_vals = train_df["close"].diff(d).dropna() if d > 0 else train_df["close"]
    diff_dates = train_df["date"].iloc[d:]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=diff_dates,
            y=diff_vals,
            mode="lines",
            name=f"Differencing d = {d}",
            line=dict(color=COLOR_PRIMARY, width=1.2),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLOR_MUTED)
    return _apply_clean_layout(fig, yaxis_title="Perubahan Harga (Rp)", height=320)


def plot_acf_pacf_bar(tabel: pd.DataFrame, col: str, batas: float) -> go.Figure:
    """Membuat bar chart ACF atau PACF dengan garis batas signifikansi."""
    colors = [COLOR_DANGER if abs(val) > batas else COLOR_PRIMARY for val in tabel[col]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=tabel["Lag"], y=tabel[col], marker_color=colors, name=col))
    fig.add_hline(y=batas, line_dash="dash", line_color=COLOR_DANGER, annotation_text=f"+{batas:.4f}")
    fig.add_hline(y=-batas, line_dash="dash", line_color=COLOR_DANGER, annotation_text=f"-{batas:.4f}")
    fig.add_hline(y=0, line_color=COLOR_DARK, line_width=1)
    fig = _apply_clean_layout(fig, yaxis_title=col, height=320)
    fig.update_layout(xaxis_title="Lag", showlegend=False)
    return fig


def plot_diagnostik_residual(
    residuals: np.ndarray,
    acf_res: np.ndarray,
    z_val: float,
) -> Tuple[go.Figure, go.Figure, go.Figure]:
    """Membuat tiga grafik diagnostik residual: deret waktu, histogram, dan ACF residual."""
    idx = np.arange(1, len(residuals) + 1)
    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(x=idx, y=residuals, mode="lines", name="Residual", line=dict(color=COLOR_PRIMARY, width=1.1))
    )
    fig_ts.add_hline(y=0, line_dash="dash", line_color=COLOR_DANGER)
    fig_ts = _apply_clean_layout(fig_ts, yaxis_title="Residual", height=300)
    fig_ts.update_layout(xaxis_title="Observasi Efektif", showlegend=False)

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=residuals, nbinsx=30, marker_color=COLOR_PRIMARY, opacity=0.82))
    fig_hist = _apply_clean_layout(fig_hist, yaxis_title="Frekuensi", height=300)
    fig_hist.update_layout(xaxis_title="Nilai Residual", showlegend=False)

    lags = np.arange(1, len(acf_res) + 1)
    batas_res = z_val / np.sqrt(len(residuals))
    colors = [COLOR_DANGER if abs(v) > batas_res else COLOR_PRIMARY for v in acf_res]
    fig_acf = go.Figure()
    fig_acf.add_trace(go.Bar(x=lags, y=acf_res, marker_color=colors))
    fig_acf.add_hline(y=batas_res, line_dash="dash", line_color=COLOR_DANGER)
    fig_acf.add_hline(y=-batas_res, line_dash="dash", line_color=COLOR_DANGER)
    fig_acf.add_hline(y=0, line_color=COLOR_DARK, line_width=1)
    fig_acf = _apply_clean_layout(fig_acf, yaxis_title="ACF Residual", height=300)
    fig_acf.update_layout(xaxis_title="Lag", showlegend=False)
    return fig_ts, fig_hist, fig_acf


def plot_evaluasi_uji(eval_df: pd.DataFrame, model_name: str) -> go.Figure:
    """Membuat grafik aktual vs ramalan out-of-sample dengan band interval 95%."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eval_df["Date"],
            y=eval_df["Upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eval_df["Date"],
            y=eval_df["Lower_95"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=COLOR_EVAL_FILL,
            name="Kisaran 95% CI",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eval_df["Date"],
            y=eval_df["Aktual"],
            mode="lines",
            name="Aktual",
            line=dict(color=COLOR_DARK, width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eval_df["Date"],
            y=eval_df["Ramalan"],
            mode="lines",
            name=f"Prediksi {model_name}",
            line=dict(color=COLOR_PRIMARY, width=1.7, dash="dash"),
        )
    )
    return _apply_clean_layout(fig, yaxis_title="Harga Penutupan (Rp)", height=390)


def plot_perbandingan_aic_bic(kandidat_df: pd.DataFrame) -> go.Figure:
    """Membuat bar chart berdampingan AIC dan BIC antar model kandidat."""
    df_sorted = kandidat_df.sort_values("AIC")
    y_min = float(min(df_sorted["AIC"].min(), df_sorted["BIC"].min())) - 5.0
    y_max = float(max(df_sorted["AIC"].max(), df_sorted["BIC"].max())) + 5.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df_sorted["Model"],
            y=df_sorted["AIC"],
            name="AIC",
            marker_color=COLOR_PRIMARY,
            text=[format_angka_id(v, 2) for v in df_sorted["AIC"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df_sorted["Model"],
            y=df_sorted["BIC"],
            name="BIC",
            marker_color=COLOR_ACCENT,
            text=[format_angka_id(v, 2) for v in df_sorted["BIC"]],
            textposition="outside",
        )
    )
    fig = _apply_clean_layout(fig, yaxis_title="Nilai Kriteria Informasi", height=380)
    fig.update_layout(barmode="group", yaxis=dict(range=[y_min, y_max], showgrid=True, gridcolor=COLOR_GRID))
    return fig


def main() -> None:
    """Fungsi utama antarmuka aplikasi Streamlit."""
    # Sidebar bersih bergaya panel Parameter
    with st.sidebar:
        st.header("Parameter")

        # Tampilkan ringkasan data aktif jika sudah dimuat
        if "hasil_pipeline" in st.session_state:
            sp_prev = st.session_state["hasil_pipeline"]["split"]
            st.caption(
                f"Data: {format_angka_id(sp_prev['n_total'], 0)} hari bursa, "
                f"{sp_prev['tanggal_awal']} sampai {sp_prev['tanggal_akhir']}."
            )

        st.subheader("Ramal berapa hari kerja?")
        horizon_label = st.radio(
            "Pilih horizon proyeksi",
            options=list(HORIZON_PRESETS.keys()),
            index=1,
            horizontal=True,
            label_visibility="collapsed",
        )
        if HORIZON_PRESETS[horizon_label] is None:
            forecast_horizon = st.number_input(
                "Jumlah hari kerja kustom",
                min_value=1,
                max_value=60,
                value=ac.DEFAULT_FORECAST_HORIZON,
                step=1,
            )
        else:
            forecast_horizon = int(HORIZON_PRESETS[horizon_label])

        st.subheader("Model ARIMA")
        available_models = [AUTO_MODEL_OPTION]
        if "hasil_pipeline" in st.session_state:
            available_models.extend(list(st.session_state["hasil_pipeline"]["kandidat"]["Model"]))

        model_choice = st.radio(
            "Pilih model ARIMA",
            options=available_models,
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            help="Otomatis memilih model dengan AIC terendah di antara kandidat yang lolos uji white noise.",
        )

        st.subheader("Data latih")
        split_pct = st.slider(
            "Proporsi data latih (%)",
            min_value=60,
            max_value=90,
            value=int(ac.DEFAULT_SPLIT_RATIO * 100),
            step=5,
            help="Pembagian dilakukan kronologis tanpa pengacakan (shuffle).",
        )
        split_ratio = split_pct / 100.0

        tampilkan_proses = st.toggle(
            "Tampilkan proses perhitungan",
            value=True,
            help="Menampilkan langkah ADF manual, ACF/PACF Durbin-Levinson, dan diagnostik residual.",
        )

        with st.expander("Pengaturan lanjutan & unggah data", expanded=False):
            uploaded_file = st.file_uploader(
                "Unggah file Excel saham (.xlsx)",
                type=["xlsx"],
                help="Kolom wajib: Date dan Close. Kosongkan untuk data bawaan BBCA.",
            )
            alpha = st.select_slider(
                "Tingkat signifikansi (α)",
                options=[0.01, 0.05, 0.10],
                value=ac.DEFAULT_ALPHA,
            )
            z_interval = st.number_input(
                "Nilai z interval kepercayaan",
                min_value=1.00,
                max_value=3.50,
                value=ac.DEFAULT_Z_INTERVAL,
                step=0.01,
            )
            ljung_box_lags = st.number_input(
                "Lag Ljung-Box",
                min_value=5,
                max_value=30,
                value=ac.DEFAULT_LJUNG_BOX_LAGS,
                step=1,
            )
            acf_pacf_lags = st.number_input(
                "Lag ACF & PACF",
                min_value=5,
                max_value=30,
                value=ac.DEFAULT_ACF_PACF_LAGS,
                step=1,
            )
            c_p, c_q = st.columns(2)
            with c_p:
                max_p = st.number_input("Maks p", min_value=1, max_value=3, value=ac.DEFAULT_MAX_P, step=1)
            with c_q:
                max_q = st.number_input("Maks q", min_value=1, max_value=3, value=ac.DEFAULT_MAX_Q, step=1)
            acf_method = st.selectbox(
                "Metode ACF",
                options=["box_jenkins", "sample_correl"],
                index=0,
                format_func=lambda m: "Box-Jenkins (statsmodels)" if m == "box_jenkins" else "Korelasi sampel (Excel)",
            )

        run_clicked = st.button("Jalankan analisis", type="primary", width="stretch")

    # Muat data & validasi ramah pengguna
    file_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    file_label = uploaded_file.name if uploaded_file is not None else DEFAULT_DATA_PATH.name
    data_key = f"{file_label}:{len(file_bytes) if file_bytes is not None else 'default'}"

    try:
        df_data = load_dataset_cached(file_bytes, file_label)
    except (ValueError, FileNotFoundError) as err:
        st.error(f"Gagal memuat data: {err}")
        st.info("Pastikan file berformat .xlsx yang tidak rusak dan memiliki kolom 'Date' serta 'Close'.")
        return
    except Exception:
        st.error("Terjadi kendala saat membaca file Excel. Pastikan file tidak rusak dan sesuai format.")
        return

    cfg = ac.Config(
        split_ratio=float(split_ratio),
        alpha=float(alpha),
        z_interval=float(z_interval),
        ljung_box_lags=int(ljung_box_lags),
        acf_pacf_lags=int(acf_pacf_lags),
        forecast_horizon=int(forecast_horizon),
        max_p=int(max_p),
        max_q=int(max_q),
        acf_method=str(acf_method),
    )
    selected_model_arg = None if model_choice == AUTO_MODEL_OPTION else model_choice
    active_signature = (data_key, asdict(cfg), selected_model_arg)

    # Jalankan otomatis saat pertama kali dibuka, parameter berubah, atau tombol ditekan
    need_run = (
        run_clicked
        or ("hasil_pipeline" not in st.session_state)
        or (st.session_state.get("last_signature") != active_signature)
    )
    if need_run:
        with st.spinner("Menghitung model Box-Jenkins ARIMA..."):
            try:
                hasil, durasi = run_analysis_cached(
                    data_bytes_key=data_key,
                    df=df_data,
                    config_dict=asdict(cfg),
                    selected_model_name=selected_model_arg,
                )
                st.session_state["hasil_pipeline"] = hasil
                st.session_state["durasi_pipeline"] = durasi
                st.session_state["df_data"] = df_data
                st.session_state["last_signature"] = active_signature
            except ValueError as err:
                st.error(f"Validasi data atau parameter gagal: {err}")
                return
            except RuntimeError as err:
                st.error(f"Optimasi model tidak berhasil konvergen: {err}")
                return
            except Exception:
                st.error(
                    "Terjadi kesalahan saat menjalankan perhitungan ARIMA. "
                    "Periksa kembali kelengkapan data atau coba sesuaikan parameter."
                )
                return

    hasil = st.session_state["hasil_pipeline"]
    durasi = st.session_state["durasi_pipeline"]
    df_active = st.session_state["df_data"]
    sel = hasil["model_terpilih"]
    sel_name = sel["model_name"]
    sel_detail = sel["detail"]
    metrik_df = hasil["metrik"]
    proyeksi_df = hasil["proyeksi"]
    split = hasil["split"]
    row_model = metrik_df.iloc[0]

    # Judul utama bersih di atas tab
    st.title("📈 Peramalan Saham BBCA dengan ARIMA")

    tab_ramalan, tab_data, tab_proses, tab_keandalan, tab_banding = st.tabs(
        [
            "Ramalan",
            "Data & input",
            "Proses perhitungan",
            "Keandalan",
            "Perbandingan model",
        ]
    )

    # =========================================================================
    # TAB 1: RAMALAN (HERO TAB)
    # =========================================================================
    with tab_ramalan:
        mode_text = "dipilih otomatis, AIC terendah & lolos white noise" if sel["selection_mode"] == "otomatis_aic" else "dipilih manual"
        tgl_proj_awal = pd.Timestamp(proyeksi_df["Tanggal"].iloc[0]).strftime("%d %b %Y")
        tgl_proj_akhir = pd.Timestamp(proyeksi_df["Tanggal"].iloc[-1]).strftime("%d %b %Y")
        st.caption(
            f"Model {sel_name} ({mode_text}) · metode {sel_detail['metode']} · "
            f"data latih {split['n_train']} hari ({split['rasio_latih']:.0%}) · "
            f"periode ramalan **{tgl_proj_awal} – {tgl_proj_akhir}** · komputasi {durasi:.2f} dtk"
        )

        last_actual = float(df_active["close"].iloc[-1])
        proj_first = float(proyeksi_df["Ramalan"].iloc[0])
        proj_last = float(proyeksi_df["Ramalan"].iloc[-1])
        pct_change = ((proj_last - last_actual) / last_actual) * 100.0
        sign_str = "+" if pct_change >= 0 else ""

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Ramalan hari ke-1",
            format_rupiah(proj_first, 2),
        )
        k2.metric(
            f"Ramalan hari ke-{len(proyeksi_df)}",
            format_rupiah(proj_last, 2),
        )
        k3.metric(
            "Perubahan vs penutupan terakhir",
            f"{sign_str}{format_angka_id(pct_change, 2)}%",
            help=f"Dibandingkan harga penutupan terakhir {format_rupiah(last_actual, 0)}.",
        )
        k4.metric(
            "Galat uji (MAPE)",
            f"{format_angka_id(float(row_model['MAPE_Persen']), 2)}%",
            help="Mean Absolute Percentage Error pada data uji out-of-sample (one-step-ahead).",
        )

        st.plotly_chart(plot_proyeksi_hero(df_active, proyeksi_df, sel_name), width="stretch")

        # Tabel proyeksi rapi
        proj_display = proyeksi_df.copy()
        proj_display["Tanggal"] = pd.to_datetime(proj_display["Tanggal"]).dt.strftime("%Y-%m-%d")
        proj_display["Pred ΔYt"] = proj_display["Pred_Diff"].apply(lambda v: format_rupiah(v, 2))
        proj_display["Ramalan"] = proj_display["Ramalan"].apply(lambda v: format_rupiah(v, 2))
        proj_display["Batas Bawah 95%"] = proj_display["Lower_95"].apply(lambda v: format_rupiah(v, 2))
        proj_display["Batas Atas 95%"] = proj_display["Upper_95"].apply(lambda v: format_rupiah(v, 2))
        proj_display["SE(h)"] = proj_display["SE_h"].apply(lambda v: format_rupiah(v, 2))

        st.dataframe(
            proj_display[["Horizon", "Tanggal", "Pred ΔYt", "Ramalan", "Batas Bawah 95%", "Batas Atas 95%", "SE(h)"]],
            width="stretch",
            hide_index=True,
        )

        col_dl1, col_dl2 = st.columns([1, 2])
        with col_dl1:
            st.download_button(
                label="Unduh CSV hasil ramalan",
                data=proyeksi_df.to_csv(index=False).encode("utf-8"),
                file_name="proyeksi_bbca_arima.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_dl2:
            st.caption(
                "⚠️ Catatan: hasil analisis ini semata-mata untuk keperluan akademis dan edukasi, "
                "**bukan** saran atau rekomendasi investasi."
            )

    # =========================================================================
    # TAB 2: DATA & INPUT
    # =========================================================================
    with tab_data:
        st.markdown(
            f"**Dataset aktif:** `{file_label}` — **{format_angka_id(split['n_total'], 0)}** hari bursa "
            f"({split['tanggal_awal']} s.d. {split['tanggal_akhir']}). "
            "Untuk mengganti dataset, buka *Pengaturan lanjutan & unggah data* di sidebar."
        )

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Data latih", f"{format_angka_id(split['n_train'], 0)} hari")
        d2.metric("Data uji", f"{format_angka_id(split['n_test'], 0)} hari")
        d3.metric("Rata-rata latih", format_rupiah(float(split["train_df"]["close"].mean()), 0))
        d4.metric("Rata-rata uji", format_rupiah(float(split["test_df"]["close"].mean()), 0))

        st.plotly_chart(plot_harga_historis(split), width="stretch")

        st.subheader("Pratinjau Data Historis (Date & Close)")
        preview_df = df_active.copy()
        preview_df["Tanggal"] = preview_df["date"].dt.strftime("%Y-%m-%d")
        preview_df["Bagian"] = ["Data Latih" if i < split["n_train"] else "Data Uji" for i in range(len(preview_df))]
        preview_df = preview_df.rename(columns={"close": "Close (Rp)"})
        st.dataframe(
            preview_df[["Tanggal", "Close (Rp)", "Bagian"]],
            width="stretch",
            hide_index=True,
            height=340,
        )

    # =========================================================================
    # TAB 3: PROSES PERHITUNGAN (BOX-JENKINS)
    # =========================================================================
    with tab_proses:
        if not tampilkan_proses:
            st.info("Nyalakan **Tampilkan proses perhitungan** di sidebar untuk melihat langkah demi langkah Box-Jenkins.")
        else:
            # Langkah 1: Stasioneritas & Differencing
            st.subheader("1. Uji Stasioneritas ADF Manual & Differencing")
            adf_lvl = hasil["adf_level"]
            adf_dif = hasil["adf_diff"]
            adf_table = pd.DataFrame(
                [
                    {
                        "Seri": adf_lvl["label"],
                        "Persamaan": adf_lvl["persamaan"],
                        "n": adf_lvl["n_obs"],
                        "Koefisien γ": round(adf_lvl["gamma"], 6),
                        "SE(γ)": round(adf_lvl["se_gamma"], 6),
                        "t-Stat Manual": round(adf_lvl["t_stat"], 4),
                        "Kritis MacKinnon": round(adf_lvl["nilai_kritis"], 4),
                        "Keputusan": adf_lvl["keputusan"],
                        "p-val adfuller": round(adf_lvl["statsmodels_pvalue"], 4),
                    },
                    {
                        "Seri": adf_dif["label"],
                        "Persamaan": adf_dif["persamaan"],
                        "n": adf_dif["n_obs"],
                        "Koefisien γ": round(adf_dif["gamma"], 6),
                        "SE(γ)": round(adf_dif["se_gamma"], 6),
                        "t-Stat Manual": round(adf_dif["t_stat"], 4),
                        "Kritis MacKinnon": round(adf_dif["nilai_kritis"], 4),
                        "Keputusan": adf_dif["keputusan"],
                        "p-val adfuller": round(adf_dif["statsmodels_pvalue"], 4),
                    },
                ]
            )
            st.dataframe(adf_table, width="stretch", hide_index=True)
            st.plotly_chart(plot_seri_diff(split, hasil["orde_rekomendasi"]["d"]), width="stretch")

            # Langkah 2: ACF & PACF Durbin-Levinson
            st.subheader("2. Identifikasi ACF & PACF (Rekursi Durbin-Levinson)")
            acf_res = hasil["acf_pacf"]
            orde_rek = hasil["orde_rekomendasi"]
            st.caption(
                f"Orde otomatis: d = {orde_rek['d']}, p_max = {orde_rek['p_max']}, q_max = {orde_rek['q_max']} · "
                f"Batas signifikansi ±{format_angka_id(acf_res['batas'], 4)} · "
                f"Lag signifikan ACF: {acf_res['lag_signifikan_acf'] or 'tidak ada'} · "
                f"PACF: {acf_res['lag_signifikan_pacf'] or 'tidak ada'} · "
                f"Selisih maks PACF vs statsmodels: {acf_res['max_diff_pacf_vs_sm']:.2e}"
            )
            col_a, col_p = st.columns(2)
            with col_a:
                st.plotly_chart(plot_acf_pacf_bar(acf_res["tabel"], "ACF", acf_res["batas"]), width="stretch")
            with col_p:
                st.plotly_chart(plot_acf_pacf_bar(acf_res["tabel"], "PACF", acf_res["batas"]), width="stretch")
            st.dataframe(acf_res["tabel"], width="stretch", hide_index=True)

            # Langkah 3: Diagnostik Residual
            st.subheader(f"3. Diagnostik Residual Model Terpilih ({sel_name})")
            diag = sel_detail["diagnostik"]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric(f"Ljung-Box Q({diag['lags']})", format_angka_id(diag["q_stat"], 3), diag["status_white_noise"])
            r2.metric("p-Value Ljung-Box", format_angka_id(diag["lb_pvalue"], 4))
            r3.metric("Jarque-Bera", format_angka_id(diag["jb_stat"], 2), f"p = {diag['jb_pvalue']:.2e}")
            r4.metric("Excess Kurtosis", format_angka_id(diag["excess_kurtosis"], 3), f"Skew: {format_angka_id(diag['skewness'], 3)}")

            fig_ts, fig_hist, fig_acf = plot_diagnostik_residual(
                hasil["residual"][sel_name],
                diag["acf_residual"],
                cfg.z_interval,
            )
            st.plotly_chart(fig_ts, width="stretch")
            c_h, c_ac = st.columns(2)
            with c_h:
                st.plotly_chart(fig_hist, width="stretch")
            with c_ac:
                st.plotly_chart(fig_acf, width="stretch")

    # =========================================================================
    # TAB 4: KEANDALAN (EVALUASI OUT-OF-SAMPLE & KESIMPULAN)
    # =========================================================================
    with tab_keandalan:
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("MAPE (data uji)", f"{format_angka_id(float(row_model['MAPE_Persen']), 2)}%")
        u2.metric("RMSE", format_rupiah(float(row_model["RMSE"]), 2))
        u3.metric("MAE / MAD", format_rupiah(float(row_model["MAE"]), 2))
        u4.metric(
            "Theil's U2",
            format_angka_id(float(row_model["Theil_U2"]), 4),
            help=f"Cakupan interval kepercayaan 95%: {format_angka_id(float(row_model['Cakupan_CI_Persen']), 2)}%.",
        )

        # Kotak narasi interpretasi dinamis seperti referensi
        st.info(
            f"{row_model['Interpretasi']} Cakupan interval kepercayaan 95% pada {split['n_test']} hari data uji "
            f"mencapai **{format_angka_id(float(row_model['Cakupan_CI_Persen']), 2)}%**. "
            "Hasil ini untuk tujuan akademis dan edukasi, bukan saran investasi."
        )

        st.plotly_chart(plot_evaluasi_uji(hasil["evaluasi_uji"], sel_name), width="stretch")

        st.markdown(
            f"**Evaluasi out-of-sample ({split['n_test']} hari uji):** "
            "prediksi *one-step-ahead* dibandingkan terhadap benchmark Naive ($Y_{t-1}$) dan Random Walk + Drift."
        )
        metrik_display = metrik_df.copy()
        metrik_display["MAE / MAD (Rp)"] = metrik_display["MAE"].apply(lambda v: format_rupiah(v, 2))
        metrik_display["RMSE (Rp)"] = metrik_display["RMSE"].apply(lambda v: format_rupiah(v, 2))
        metrik_display["MAPE (%)"] = metrik_display["MAPE_Persen"].apply(lambda v: f"{format_angka_id(v, 2)}%")
        metrik_display["Theil's U2"] = metrik_display["Theil_U2"].apply(lambda v: format_angka_id(v, 4))
        metrik_display["Cakupan CI 95%"] = metrik_display["Cakupan_CI_Persen"].apply(
            lambda v: f"{format_angka_id(v, 2)}%" if pd.notna(v) else "-"
        )
        st.dataframe(
            metrik_display[["Model", "MAE / MAD (Rp)", "RMSE (Rp)", "MAPE (%)", "Theil's U2", "Cakupan CI 95%", "Interpretasi"]],
            width="stretch",
            hide_index=True,
        )

        with st.expander("Lihat ringkasan kesimpulan & peringatan metodologis", expanded=True):
            for idx, kalimat in enumerate(hasil["kesimpulan"], start=1):
                st.markdown(f"**{idx}.** {kalimat}")
            for warn_text in hasil["peringatan"]:
                st.warning(warn_text)

    # =========================================================================
    # TAB 5: PERBANDINGAN MODEL
    # =========================================================================
    with tab_banding:
        kandidat_df = hasil["kandidat"]
        st.caption(
            f"Seluruh kandidat diestimasi pada sampel bersama (n_eff = {int(kandidat_df['n_eff'].iloc[0])}) "
            f"agar AIC dan BIC sebanding. Best AIC: **{sel['best_aic_model']}** · Best BIC: **{sel['best_bic_model']}**."
        )

        st.dataframe(kandidat_df, width="stretch", hide_index=True)
        st.plotly_chart(plot_perbandingan_aic_bic(kandidat_df), width="stretch")

        excel_bytes = build_excel_export(kandidat_df, metrik_df)
        st.download_button(
            label="Unduh Excel perbandingan model & metrik (.xlsx)",
            data=excel_bytes,
            file_name="ringkasan_model_bbca_arima.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


if __name__ == "__main__":
    main()

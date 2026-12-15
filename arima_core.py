"""Modul inti analisis dan peramalan saham menggunakan metode Box-Jenkins ARIMA.

Modul ini murni berbasis Python (tanpa ketergantungan Streamlit atau google.colab)
sehingga dapat digunakan ulang di Google Colab maupun aplikasi Streamlit.
Seluruh statistik, parameter, uji diagnostik, metrik evaluasi, proyeksi, dan
interpretasi dihitung secara dinamis dari data masukan.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.tsa.adfvalues import mackinnoncrit
from statsmodels.tsa.arima.model import ARIMA as StatsmodelsARIMA
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import adfuller as sm_adfuller
from statsmodels.tsa.stattools import pacf as sm_pacf

# Konstanta bernama (tanpa angka ajaib)
MIN_OBSERVATIONS = 60
DEFAULT_SPLIT_RATIO = 0.8
DEFAULT_ALPHA = 0.05
DEFAULT_Z_INTERVAL = 1.96
DEFAULT_LJUNG_BOX_LAGS = 10
DEFAULT_ACF_PACF_LAGS = 15
DEFAULT_FORECAST_HORIZON = 10
DEFAULT_MAX_P = 2
DEFAULT_MAX_Q = 2
DEFAULT_MAX_D = 2
DEFAULT_ACF_METHOD = "box_jenkins"
CSS_JACOBIAN_STEP = 1e-5
CSS_TOLERANCE = 1e-8
CSS_MAX_ITER = 4000
STABILITY_PENALTY_BASE = 1e18
JB_DEGREES_OF_FREEDOM = 2
MIN_EFFECTIVE_SAMPLE = 30
REQUIRED_COLUMNS = ("date", "close")


@dataclass(frozen=True)
class Config:
    """Konfigurasi parameter analisis ARIMA Box-Jenkins."""

    split_ratio: float = DEFAULT_SPLIT_RATIO
    alpha: float = DEFAULT_ALPHA
    z_interval: float = DEFAULT_Z_INTERVAL
    ljung_box_lags: int = DEFAULT_LJUNG_BOX_LAGS
    acf_pacf_lags: int = DEFAULT_ACF_PACF_LAGS
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON
    max_p: int = DEFAULT_MAX_P
    max_q: int = DEFAULT_MAX_Q
    max_d: int = DEFAULT_MAX_D
    acf_method: str = DEFAULT_ACF_METHOD

    def validate(self) -> None:
        """Memvalidasi rentang seluruh parameter konfigurasi."""
        if not (0.5 <= self.split_ratio <= 0.95):
            raise ValueError("Rasio split harus berada di antara 0,50 dan 0,95.")
        if not (0.001 <= self.alpha <= 0.2):
            raise ValueError("Tingkat signifikansi alpha harus berada di antara 0,001 dan 0,20.")
        if self.z_interval <= 0:
            raise ValueError("Nilai z interval kepercayaan harus lebih besar dari 0.")
        if self.ljung_box_lags < 3:
            raise ValueError("Jumlah lag Ljung-Box minimal 3.")
        if self.acf_pacf_lags < 3:
            raise ValueError("Jumlah lag ACF/PACF minimal 3.")
        if self.forecast_horizon < 1:
            raise ValueError("Jumlah hari proyeksi minimal 1.")
        if self.max_p < 1 or self.max_q < 1:
            raise ValueError("Orde maksimum p dan q minimal 1.")
        if self.max_d < 0 or self.max_d > 2:
            raise ValueError("Orde differencing maksimum harus antara 0 dan 2.")
        if self.acf_method not in ("box_jenkins", "sample_correl"):
            raise ValueError("Metode ACF harus 'box_jenkins' atau 'sample_correl'.")


def load_data(source: Union[str, Path, BytesIO, BinaryIO]) -> pd.DataFrame:
    """Memuat data harga saham dari file Excel dan menormalisasi kolom.

    Parameter
    ---------
    source : str | Path | file-like
        Path file Excel atau objek file-like (mis. unggahan Streamlit/Colab).

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom ['date', 'close'] terurut kronologis tanpa duplikat.
    """
    try:
        raw = pd.read_excel(source, sheet_name=0)
    except Exception as exc:
        raise ValueError(
            f"Gagal membaca file Excel. Pastikan file berformat .xlsx yang valid ({exc})."
        ) from exc

    if raw is None or raw.empty:
        raise ValueError("File Excel kosong atau tidak memiliki data pada sheet pertama.")

    col_map = {str(col).strip().lower(): col for col in raw.columns}
    missing = [req for req in REQUIRED_COLUMNS if req not in col_map]
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {', '.join(missing)}. "
            "Pastikan file memiliki kolom 'Date' dan 'Close'."
        )

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[col_map["date"]], errors="coerce").dt.normalize(),
            "close": pd.to_numeric(raw[col_map["close"]], errors="coerce"),
        }
    )

    df = df.dropna(subset=["date", "close"]).copy()
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    if len(df) < MIN_OBSERVATIONS:
        raise ValueError(
            f"Jumlah observasi valid ({len(df)}) kurang dari batas minimum ({MIN_OBSERVATIONS} baris)."
        )
    if (df["close"] <= 0).any():
        raise ValueError("Harga penutupan (Close) harus bernilai positif.")

    return df


def _ols_manual(y: np.ndarray, x_matrix: np.ndarray) -> Dict[str, Any]:
    """Estimasi regresi OLS manual beserta standard error dan t-statistik."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x_matrix, dtype=float)
    n_obs, k_params = x_arr.shape

    if n_obs <= k_params:
        raise ValueError("Jumlah observasi tidak mencukupi untuk estimasi OLS.")

    xtx = x_arr.T @ x_arr
    xty = x_arr.T @ y_arr
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ xty
    fitted = x_arr @ beta
    residuals = y_arr - fitted
    sse = float(np.sum(residuals ** 2))
    s2 = sse / (n_obs - k_params)
    cov = s2 * xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.where(se > 0, beta / se, np.nan)
    p_values = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=n_obs - k_params))

    return {
        "beta": beta,
        "se": se,
        "t_stats": t_stats,
        "p_values": p_values,
        "fitted": fitted,
        "residuals": residuals,
        "sse": sse,
        "s2": float(s2),
        "n_obs": int(n_obs),
        "k_params": int(k_params),
    }


def _mackinnon_critical_value(nobs: int, alpha: float) -> Tuple[float, Dict[str, float]]:
    """Menghitung nilai kritis ADF MacKinnon secara dinamis."""
    crit_arr = mackinnoncrit(N=1, regression="c", nobs=int(nobs))
    crit_dict = {
        "1%": float(crit_arr[0]),
        "5%": float(crit_arr[1]),
        "10%": float(crit_arr[2]),
    }
    if np.isclose(alpha, 0.01):
        crit_selected = crit_dict["1%"]
    elif np.isclose(alpha, 0.10):
        crit_selected = crit_dict["10%"]
    else:
        crit_selected = crit_dict["5%"]
    return crit_selected, crit_dict


def adf_manual(
    series: Sequence[float],
    lags: int = 1,
    alpha: float = DEFAULT_ALPHA,
    label: str = "Level",
) -> Dict[str, Any]:
    """Menjalankan uji stasioneritas ADF manual (OLS) dan pembanding statsmodels.

    Model regresi:
    - lags = 1: ΔYt = α + γ·Yt-1 + δ·ΔYt-1 + εt
    - lags = 0: ΔYt = α + γ·Yt-1 + εt (uji DF pada seri hasil differencing)
    """
    y = np.asarray(series, dtype=float)
    y = y[~np.isnan(y)]
    dy = np.diff(y)

    if lags < 0:
        raise ValueError("Jumlah lag ADF tidak boleh negatif.")

    n_dy = len(dy)
    if n_dy <= lags + 5:
        raise ValueError(f"Observasi tidak cukup untuk uji ADF pada {label}.")

    target = dy[lags:]
    y_lag1 = y[lags : len(y) - 1]

    cols = [np.ones(len(target)), y_lag1]
    param_names = ["alpha", "gamma"]
    for lag_idx in range(1, lags + 1):
        cols.append(dy[lags - lag_idx : n_dy - lag_idx])
        param_names.append(f"delta_{lag_idx}")

    x_mat = np.column_stack(cols)
    ols_res = _ols_manual(target, x_mat)

    gamma = float(ols_res["beta"][1])
    se_gamma = float(ols_res["se"][1])
    t_stat = float(ols_res["t_stats"][1])
    n_reg = ols_res["n_obs"]

    crit_value, crit_levels = _mackinnon_critical_value(n_reg, alpha)
    stasioner = bool(t_stat < crit_value)

    # Pembanding statsmodels adfuller (aman untuk statsmodels 0.14 maupun 0.15+)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        sm_res = sm_adfuller(y, maxlag=lags, regression="c", autolag=None)

    params_map = {name: float(val) for name, val in zip(param_names, ols_res["beta"])}
    se_map = {name: float(val) for name, val in zip(param_names, ols_res["se"])}

    persamaan = (
        "ΔYt = α + γ·Yt-1 + δ·ΔYt-1 + εt"
        if lags == 1
        else ("ΔYt = α + γ·Yt-1 + εt" if lags == 0 else f"ΔYt = α + γ·Yt-1 + Σδi·ΔYt-i (p={lags}) + εt")
    )

    keputusan = (
        "STASIONER (Tolak H0: tidak ada akar unit)"
        if stasioner
        else "TIDAK STASIONER (Gagal Tolak H0: terdapat akar unit)"
    )

    return {
        "label": label,
        "persamaan": persamaan,
        "lags": int(lags),
        "n_obs": int(n_reg),
        "alpha": float(alpha),
        "alpha_intercept": params_map["alpha"],
        "gamma": gamma,
        "se_gamma": se_gamma,
        "delta_1": params_map.get("delta_1", np.nan),
        "params": params_map,
        "se_params": se_map,
        "t_stat": t_stat,
        "nilai_kritis": crit_value,
        "nilai_kritis_semua": crit_levels,
        "stasioner": stasioner,
        "keputusan": keputusan,
        "statsmodels_adf_stat": float(sm_res[0]),
        "statsmodels_pvalue": float(sm_res[1]),
        "statsmodels_crit": {k: float(v) for k, v in sm_res[4].items()},
    }


def _sample_correl_acf(series: np.ndarray, nlags: int) -> np.ndarray:
    """Menghitung aproksimasi ACF menggunakan korelasi sampel (seperti CORREL Excel)."""
    y = np.asarray(series, dtype=float)
    r = np.empty(nlags + 1, dtype=float)
    r[0] = 1.0
    for k in range(1, nlags + 1):
        x1 = y[k:]
        x2 = y[:-k]
        if np.std(x1) == 0 or np.std(x2) == 0:
            r[k] = 0.0
        else:
            r[k] = float(np.corrcoef(x1, x2)[0, 1])
    return r


def _durbin_levinson_pacf(acf_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung PACF menggunakan rekursi Durbin-Levinson murni dari vektor ACF.

    Parameter
    ---------
    acf_vals : np.ndarray
        Vektor ACF mulai dari lag 0 (r[0] = 1.0) sampai lag K.

    Returns
    -------
    pacf_vals : np.ndarray
        Vektor PACF dari lag 0 (1.0) sampai lag K.
    phi_matrix : np.ndarray
        Matriks segitiga bawah koefisien rekursif φ_(k, j).
    """
    r = np.asarray(acf_vals, dtype=float)
    max_lag = len(r) - 1
    pacf_vals = np.zeros(max_lag + 1, dtype=float)
    pacf_vals[0] = 1.0
    phi = np.zeros((max_lag + 1, max_lag + 1), dtype=float)

    if max_lag == 0:
        return pacf_vals, phi

    phi[1, 1] = r[1]
    pacf_vals[1] = r[1]

    for k in range(2, max_lag + 1):
        num = r[k] - np.sum(phi[k - 1, 1:k] * r[k - 1 : 0 : -1])
        den = 1.0 - np.sum(phi[k - 1, 1:k] * r[1:k])
        if np.isclose(den, 0.0):
            phi[k, k] = 0.0
        else:
            phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf_vals[k] = phi[k, k]

    return pacf_vals, phi


def hitung_acf_pacf(
    series: Sequence[float],
    nlags: int = DEFAULT_ACF_PACF_LAGS,
    z_interval: float = DEFAULT_Z_INTERVAL,
    method: str = DEFAULT_ACF_METHOD,
    max_p: int = DEFAULT_MAX_P,
    max_q: int = DEFAULT_MAX_Q,
) -> Dict[str, Any]:
    """Menghitung ACF, PACF (Durbin-Levinson), batas signifikansi, dan rekomendasi orde."""
    y = np.asarray(series, dtype=float)
    y = y[~np.isnan(y)]
    n_obs = len(y)
    effective_lags = min(int(nlags), max(1, n_obs // 4))

    acf_bj = sm_acf(y, nlags=effective_lags, fft=False)
    acf_correl = _sample_correl_acf(y, effective_lags)

    if method == "sample_correl":
        acf_used = acf_correl
    else:
        acf_used = acf_bj

    pacf_dl, phi_matrix = _durbin_levinson_pacf(acf_used)
    pacf_sm = sm_pacf(y, nlags=effective_lags, method="ywmle")
    pacf_dl_bj, _ = _durbin_levinson_pacf(acf_bj)

    batas = float(z_interval / np.sqrt(n_obs))
    lags_idx = np.arange(1, effective_lags + 1)
    acf_lags = acf_used[1:]
    pacf_lags = pacf_dl[1:]

    sig_acf = np.abs(acf_lags) > batas
    sig_pacf = np.abs(pacf_lags) > batas

    tabel = pd.DataFrame(
        {
            "Lag": lags_idx,
            "ACF": acf_lags,
            "ACF_Signifikan": sig_acf,
            "PACF": pacf_lags,
            "PACF_Signifikan": sig_pacf,
            "PACF_Statsmodels": pacf_sm[1:],
            "Selisih_PACF_vs_SM": np.abs(pacf_dl_bj[1:] - pacf_sm[1:]),
            "Batas_Atas": batas,
            "Batas_Bawah": -batas,
        }
    )

    sig_acf_lags = [int(lag) for lag, flag in zip(lags_idx, sig_acf) if flag]
    sig_pacf_lags = [int(lag) for lag, flag in zip(lags_idx, sig_pacf) if flag]

    # Tentukan p_max dan q_max otomatis dari lag signifikan terakhir (dibatasi max_p / max_q)
    sig_pacf_in_cap = [lag for lag in sig_pacf_lags if lag <= max_p]
    sig_acf_in_cap = [lag for lag in sig_acf_lags if lag <= max_q]

    p_rek = max(sig_pacf_in_cap) if sig_pacf_in_cap else (min(max(sig_pacf_lags), max_p) if sig_pacf_lags else 1)
    q_rek = max(sig_acf_in_cap) if sig_acf_in_cap else (min(max(sig_acf_lags), max_q) if sig_acf_lags else 1)

    return {
        "n_obs": int(n_obs),
        "method": method,
        "batas": batas,
        "tabel": tabel,
        "lag_signifikan_acf": sig_acf_lags,
        "lag_signifikan_pacf": sig_pacf_lags,
        "p_rekomendasi": int(p_rek),
        "q_rekomendasi": int(q_rek),
        "max_diff_pacf_vs_sm": float(np.max(np.abs(pacf_dl_bj[1:] - pacf_sm[1:]))),
        "max_diff_acf_bj_vs_correl": float(np.max(np.abs(acf_bj[1:] - acf_correl[1:]))),
        "durbin_levinson_matrix": phi_matrix,
    }


def bangkitkan_kandidat(
    acf_pacf_result: Dict[str, Any],
    d: int,
    max_p: int = DEFAULT_MAX_P,
    max_q: int = DEFAULT_MAX_Q,
) -> List[Tuple[int, int, int]]:
    """Membangkitkan daftar kandidat ARIMA(p, d, q) secara otomatis dari ACF/PACF.

    Aturan:
    - p_max = lag signifikan terakhir PACF (dibatasi max_p)
    - q_max = lag signifikan terakhir ACF (dibatasi max_q)
    - Kandidat = AR murni (1..p_max), MA murni (1..q_max), dan ARMA(1,1).
    """
    p_max = min(max(1, int(acf_pacf_result["p_rekomendasi"])), int(max_p))
    q_max = min(max(1, int(acf_pacf_result["q_rekomendasi"])), int(max_q))

    kandidat: List[Tuple[int, int, int]] = []
    # AR murni
    for p in range(1, p_max + 1):
        order = (p, int(d), 0)
        if order not in kandidat:
            kandidat.append(order)
    # MA murni
    for q in range(1, q_max + 1):
        order = (0, int(d), q)
        if order not in kandidat:
            kandidat.append(order)
    # ARMA(1,1)
    arma11 = (1, int(d), 1)
    if arma11 not in kandidat:
        kandidat.append(arma11)

    return kandidat


def _is_stationary_ar(ar_params: np.ndarray) -> bool:
    """Memeriksa syarat stasioneritas polinomial AR (akar di luar lingkaran satuan)."""
    if len(ar_params) == 0:
        return True
    # Polinomial: 1 - phi_1*z - phi_2*z^2 ... = 0
    coeffs = np.concatenate(([1.0], -ar_params))
    roots = np.roots(coeffs[::-1])
    return bool(np.all(np.abs(roots) > 1.0001))


def _is_invertible_ma(ma_params: np.ndarray) -> bool:
    """Memeriksa syarat invertibilitas polinomial MA (akar di luar lingkaran satuan)."""
    if len(ma_params) == 0:
        return True
    # Polinomial: 1 + theta_1*z + theta_2*z^2 ... = 0
    coeffs = np.concatenate(([1.0], ma_params))
    roots = np.roots(coeffs[::-1])
    return bool(np.all(np.abs(roots) > 1.0001))


def _css_residuals(
    w: np.ndarray,
    params: np.ndarray,
    p: int,
    q: int,
    start_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung prediksi dan residual CSS pada sampel bersama mulai dari start_idx.

    Konvensi:
    - Residual awal sebelum start_idx diset 0.
    - W_hat[t] = c + sum(phi_i * W[t-i]) + sum(theta_j * e[t-j])
    - e[t] = W[t] - W_hat[t]
    """
    n_total = len(w)
    c = float(params[0])
    phi = params[1 : 1 + p]
    theta = params[1 + p : 1 + p + q]

    e = np.zeros(n_total, dtype=float)
    pred = np.full(n_total, np.nan, dtype=float)

    for t in range(start_idx, n_total):
        val = c
        for i in range(p):
            val += phi[i] * w[t - 1 - i]
        for j in range(q):
            val += theta[j] * e[t - 1 - j]
        pred[t] = val
        e[t] = w[t] - val

    return pred[start_idx:], e[start_idx:]


def _format_model_name(order: Tuple[int, int, int]) -> str:
    return f"ARIMA({order[0]},{order[1]},{order[2]})"


def _fit_statsmodels_mle(w: np.ndarray, p: int, q: int) -> Dict[str, Any]:
    """Menjalankan estimasi pembanding MLE menggunakan statsmodels ARIMA."""
    try:
        sm_mod = StatsmodelsARIMA(w, order=(p, 0, q), trend="c")
        sm_fit = sm_mod.fit()
        param_names = list(sm_fit.param_names)
        param_dict = {name: float(val) for name, val in zip(param_names, sm_fit.params)}

        # Konversi mean (mu) statsmodels ke konstanta c = mu * (1 - sum(phi))
        ar_vals = [param_dict.get(f"ar.L{i}", 0.0) for i in range(1, p + 1)]
        ma_vals = [param_dict.get(f"ma.L{j}", 0.0) for j in range(1, q + 1)]
        mu = param_dict.get("const", 0.0)
        c_equiv = float(mu * (1.0 - sum(ar_vals)))

        return {
            "converged": True,
            "c": c_equiv,
            "ar": ar_vals,
            "ma": ma_vals,
            "params_vector": np.array([c_equiv] + ar_vals + ma_vals, dtype=float),
            "aic_sm": float(sm_fit.aic),
            "bic_sm": float(sm_fit.bic),
        }
    except Exception:
        return {
            "converged": False,
            "c": np.nan,
            "ar": [np.nan] * p,
            "ma": [np.nan] * q,
            "params_vector": None,
            "aic_sm": np.nan,
            "bic_sm": np.nan,
        }


def fit_model(
    diff_series: Sequence[float],
    order: Tuple[int, int, int],
    max_order_align: int = 2,
    ljung_box_lags: int = DEFAULT_LJUNG_BOX_LAGS,
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    """Mengestimasi satu model ARIMA(p, d, q) pada seri stasioner dengan sampel bersama.

    Konvensi hitung:
    - Sampel bersama dimulai dari indeks `max_order_align` (observasi diff ke-3 jika max_order_align=2).
    - Semua model memakai konstanta c.
    - AR murni (q=0): OLS.
    - Model dengan MA (q>0): CSS (residual awal = 0) dengan Nelder-Mead.
    - t-stat CSS dihitung via Jacobian numerik dengan s² = SSE / (n - k).
    """
    p, d, q = order
    w = np.asarray(diff_series, dtype=float)
    w = w[~np.isnan(w)]
    start_idx = max(int(max_order_align), p)
    n_eff = len(w) - start_idx
    if n_eff < MIN_EFFECTIVE_SAMPLE:
        raise ValueError(
            f"Sampel efektif ({n_eff}) terlalu kecil untuk estimasi {_format_model_name(order)}."
        )

    k_params = 1 + p + q
    model_name = _format_model_name(order)
    mle_info = _fit_statsmodels_mle(w, p, q)

    if q == 0:
        # AR murni -> OLS
        y_target = w[start_idx:]
        cols = [np.ones(n_eff)]
        for lag_i in range(1, p + 1):
            cols.append(w[start_idx - lag_i : len(w) - lag_i])
        x_mat = np.column_stack(cols)
        ols_res = _ols_manual(y_target, x_mat)

        beta = ols_res["beta"]
        se = ols_res["se"]
        t_stats = ols_res["t_stats"]
        p_values = ols_res["p_values"]
        fitted = ols_res["fitted"]
        residuals = ols_res["residuals"]
        sse = ols_res["sse"]
        method_label = "OLS"
        converged = True
    else:
        # Model dengan MA -> CSS (Nelder-Mead)
        def objective(params_vec: np.ndarray) -> float:
            ar_v = params_vec[1 : 1 + p]
            ma_v = params_vec[1 + p : 1 + p + q]
            if not _is_stationary_ar(ar_v) or not _is_invertible_ma(ma_v):
                return STABILITY_PENALTY_BASE + float(np.sum(params_vec ** 2)) * 1e6
            _, res = _css_residuals(w, params_vec, p, q, start_idx)
            val = float(np.sum(res ** 2))
            if not np.isfinite(val):
                return STABILITY_PENALTY_BASE
            return val

        # Bangun beberapa titik awal yang wajar (tanpa hardcode angka hasil)
        mean_w = float(np.mean(w[start_idx:]))
        starts: List[np.ndarray] = [
            np.array([mean_w] + [0.0] * (p + q), dtype=float),
            np.array([mean_w] + [-0.1] * p + [-0.1] * q, dtype=float),
        ]
        if mle_info["converged"] and mle_info["params_vector"] is not None:
            mle_vec = mle_info["params_vector"]
            if np.all(np.isfinite(mle_vec)):
                starts.append(mle_vec.copy())

        best_res = None
        best_val = np.inf
        for x0 in starts:
            opt = optimize.minimize(
                objective,
                x0=x0,
                method="Nelder-Mead",
                options={
                    "xatol": CSS_TOLERANCE,
                    "fatol": CSS_TOLERANCE,
                    "maxiter": CSS_MAX_ITER,
                    "maxfev": CSS_MAX_ITER * 2,
                },
            )
            if opt.fun < best_val:
                best_val = float(opt.fun)
                best_res = opt

        if best_res is None or not np.isfinite(best_val) or best_val >= STABILITY_PENALTY_BASE:
            raise RuntimeError(f"Optimasi CSS gagal konvergen untuk model {model_name}.")

        beta = np.asarray(best_res.x, dtype=float)
        fitted, residuals = _css_residuals(w, beta, p, q, start_idx)
        sse = float(np.sum(residuals ** 2))
        converged = bool(best_res.success or np.isfinite(sse))
        method_label = "CSS (Nelder-Mead)"

        # Jacobian numerik (central difference) untuk standard error & uji t asimtotik
        jac = np.zeros((n_eff, k_params), dtype=float)
        for j in range(k_params):
            step = np.zeros(k_params, dtype=float)
            step[j] = CSS_JACOBIAN_STEP
            _, e_plus = _css_residuals(w, beta + step, p, q, start_idx)
            _, e_minus = _css_residuals(w, beta - step, p, q, start_idx)
            jac[:, j] = (e_plus - e_minus) / (2.0 * CSS_JACOBIAN_STEP)

        s2 = sse / (n_eff - k_params)
        jtj_inv = np.linalg.pinv(jac.T @ jac)
        cov = s2 * jtj_inv
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stats = np.where(se > 0, beta / se, np.nan)
        p_values = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=n_eff - k_params))

    sigma = float(np.sqrt(sse / n_eff))
    aic = float(n_eff * np.log(sse / n_eff) + 2.0 * k_params)
    bic = float(n_eff * np.log(sse / n_eff) + k_params * np.log(n_eff))

    diag = diagnostik_residual(residuals, p=p, q=q, lags=ljung_box_lags, alpha=alpha)

    c_val = float(beta[0])
    ar_params = [float(v) for v in beta[1 : 1 + p]]
    ma_params = [float(v) for v in beta[1 + p : 1 + p + q]]

    t_c = float(t_stats[0])
    t_ar = [float(v) for v in t_stats[1 : 1 + p]]
    t_ma = [float(v) for v in t_stats[1 + p : 1 + p + q]]

    p_c = float(p_values[0])
    p_ar = [float(v) for v in p_values[1 : 1 + p]]
    p_ma = [float(v) for v in p_values[1 + p : 1 + p + q]]

    return {
        "model_name": model_name,
        "order": order,
        "p": int(p),
        "d": int(d),
        "q": int(q),
        "metode": method_label,
        "converged": converged,
        "n_eff": int(n_eff),
        "start_idx": int(start_idx),
        "k_params": int(k_params),
        "c": c_val,
        "ar_params": ar_params,
        "ma_params": ma_params,
        "beta": beta,
        "se": se,
        "t_stats": t_stats,
        "p_values": p_values,
        "t_c": t_c,
        "t_ar": t_ar,
        "t_ma": t_ma,
        "p_c": p_c,
        "p_ar": p_ar,
        "p_ma": p_ma,
        "sse": sse,
        "sigma": sigma,
        "aic": aic,
        "bic": bic,
        "fitted": fitted,
        "residuals": residuals,
        "diagnostik": diag,
        "mle_pembanding": mle_info,
    }


def diagnostik_residual(
    residuals: Sequence[float],
    p: int,
    q: int,
    lags: int = DEFAULT_LJUNG_BOX_LAGS,
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    """Menjalankan diagnostik residual: Ljung-Box Q(m), skewness, excess kurtosis, dan Jarque-Bera."""
    e = np.asarray(residuals, dtype=float)
    e = e[~np.isnan(e)]
    n = len(e)
    m = min(int(lags), max(1, n // 4))

    acf_res = sm_acf(e, nlags=m, fft=False)
    rk = acf_res[1 : m + 1]
    k_idx = np.arange(1, m + 1)

    q_stat = float(n * (n + 2.0) * np.sum((rk ** 2) / (n - k_idx)))
    df_lb = max(1, m - int(p) - int(q))
    lb_pvalue = float(1.0 - stats.chi2.cdf(q_stat, df=df_lb))
    white_noise = bool(lb_pvalue > alpha)

    skewness = float(stats.skew(e, bias=True))
    excess_kurtosis = float(stats.kurtosis(e, fisher=True, bias=True))
    jb_stat = float((n / 6.0) * (skewness ** 2 + (excess_kurtosis ** 2) / 4.0))
    jb_pvalue = float(1.0 - stats.chi2.cdf(jb_stat, df=JB_DEGREES_OF_FREEDOM))
    normal_residual = bool(jb_pvalue > alpha)

    return {
        "lags": int(m),
        "df_ljung_box": int(df_lb),
        "q_stat": q_stat,
        "lb_pvalue": lb_pvalue,
        "white_noise": white_noise,
        "status_white_noise": "LOLOS" if white_noise else "TIDAK LOLOS",
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "jb_stat": jb_stat,
        "jb_pvalue": jb_pvalue,
        "normal_residual": normal_residual,
        "acf_residual": rk,
    }


def pilih_model(
    kandidat_df: pd.DataFrame,
    model_results: Dict[str, Dict[str, Any]],
    alpha: float = DEFAULT_ALPHA,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Memilih model terbaik berdasarkan ranking AIC/BIC dan status white noise."""
    df_rank = kandidat_df.copy()
    df_rank["Rank_AIC"] = df_rank["AIC"].rank(method="min").astype(int)
    df_rank["Rank_BIC"] = df_rank["BIC"].rank(method="min").astype(int)

    lolos_wn = df_rank[df_rank["White_Noise"] == True]  # noqa: E712
    pool = lolos_wn if not lolos_wn.empty else df_rank

    best_aic_name = str(pool.sort_values("AIC").iloc[0]["Model"])
    best_bic_name = str(pool.sort_values("BIC").iloc[0]["Model"])

    if model_name is not None and model_name in model_results:
        selected_name = model_name
        selection_mode = "manual"
    else:
        selected_name = best_aic_name
        selection_mode = "otomatis_aic"

    selected_model = model_results[selected_name]
    peringatan: List[str] = []

    if lolos_wn.empty:
        peringatan.append(
            "Tidak ada model kandidat yang lolos uji Ljung-Box white noise pada tingkat alpha "
            f"{alpha:.2%}; model dengan AIC terendah dipilih sebagai alternatif terbaik."
        )

    if best_aic_name != best_bic_name:
        peringatan.append(
            f"AIC dan BIC tidak sepakat: AIC terendah adalah {best_aic_name}, sedangkan BIC terendah "
            f"adalah {best_bic_name} (BIC memberi penalti lebih ketat terhadap jumlah parameter)."
        )

    # Cek signifikansi parameter pada model terpilih
    insig_params: List[str] = []
    if selected_model["p_c"] >= alpha:
        insig_params.append(f"konstanta c (p={selected_model['p_c']:.4f})")
    for idx, pval in enumerate(selected_model["p_ar"], start=1):
        if pval >= alpha:
            insig_params.append(f"AR{idx} (p={pval:.4f})")
    for idx, pval in enumerate(selected_model["p_ma"], start=1):
        if pval >= alpha:
            insig_params.append(f"MA{idx} (p={pval:.4f})")

    if insig_params:
        peringatan.append(
            f"Pada {selected_name}, terdapat parameter tidak signifikan pada α={alpha:.2f}: "
            + ", ".join(insig_params)
            + "."
        )

    if not selected_model["diagnostik"]["normal_residual"]:
        peringatan.append(
            f"Residual {selected_name} tidak berdistribusi normal berdasarkan Jarque-Bera "
            f"(JB={selected_model['diagnostik']['jb_stat']:.2f}, "
            f"p={selected_model['diagnostik']['jb_pvalue']:.2e}, "
            f"excess kurtosis={selected_model['diagnostik']['excess_kurtosis']:.2f}). "
            "Interval kepercayaan 95% berbasis normalitas dapat mengalami under-coverage."
        )

    return {
        "model_name": selected_name,
        "selection_mode": selection_mode,
        "best_aic_model": best_aic_name,
        "best_bic_model": best_bic_name,
        "aic_bic_sepakat": best_aic_name == best_bic_name,
        "detail": selected_model,
        "kandidat_ranked": df_rank,
        "peringatan": peringatan,
    }


def _recompute_residuals_on_full_series(
    full_close: np.ndarray,
    model_result: Dict[str, Any],
    d: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung ulang deret stasioner dan residual CSS/OLS sepanjang seluruh data."""
    w_full = np.diff(full_close, n=d) if d > 0 else full_close.copy()
    p = model_result["p"]
    q = model_result["q"]
    start_idx = model_result["start_idx"]
    beta = model_result["beta"]

    n_total = len(w_full)
    c = float(beta[0])
    phi = beta[1 : 1 + p]
    theta = beta[1 + p : 1 + p + q]

    e = np.zeros(n_total, dtype=float)
    pred_w = np.full(n_total, np.nan, dtype=float)

    for t in range(start_idx, n_total):
        val = c
        for i in range(p):
            val += phi[i] * w_full[t - 1 - i]
        for j in range(q):
            val += theta[j] * e[t - 1 - j]
        pred_w[t] = val
        e[t] = w_full[t] - val

    return pred_w, e


def evaluasi_uji(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_result: Dict[str, Any],
    d: int,
    z_interval: float = DEFAULT_Z_INTERVAL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluasi out-of-sample one-step-ahead pada data uji vs Naive dan Random Walk + Drift."""
    full_close = np.concatenate([train_df["close"].to_numpy(dtype=float), test_df["close"].to_numpy(dtype=float)])
    n_train = len(train_df)
    n_test = len(test_df)

    pred_w_all, e_all = _recompute_residuals_on_full_series(full_close, model_result, d)
    sigma = float(model_result["sigma"])
    half_width = float(z_interval * sigma)

    # Drift = rata-rata diff pertama pada data latih
    train_diff1 = np.diff(train_df["close"].to_numpy(dtype=float))
    drift_train = float(np.mean(train_diff1))

    y_actual = test_df["close"].to_numpy(dtype=float)
    y_prev = np.concatenate([[train_df["close"].iloc[-1]], y_actual[:-1]])
    diff_actual = y_actual - y_prev

    # Indeks w_full untuk observasi uji ke-k (indeks full_close = n_train + k):
    # w_full[t] = diff_d(full_close)[t] -> berkorelasi dengan full_close[t + d]
    # Jadi untuk full_close[n_train + k], indeks di w_full adalah (n_train + k - d)
    pred_w_test = np.array([pred_w_all[n_train + k - d] for k in range(n_test)], dtype=float)
    res_test = np.array([e_all[n_train + k - d] for k in range(n_test)], dtype=float)

    if d == 0:
        ramalan = pred_w_test.copy()
        pred_dy = ramalan - y_prev
    elif d == 1:
        pred_dy = pred_w_test.copy()
        ramalan = y_prev + pred_dy
    else:
        # d == 2: ΔYt = ΔYt-1 + Δ²Yt
        y_prev2 = np.concatenate(
            [[train_df["close"].iloc[-2], train_df["close"].iloc[-1]], y_actual[:-2]]
        )
        prev_dy = y_prev - y_prev2
        pred_dy = prev_dy + pred_w_test
        ramalan = y_prev + pred_dy

    lower_ci = ramalan - half_width
    upper_ci = ramalan + half_width
    in_ci = (y_actual >= lower_ci) & (y_actual <= upper_ci)

    naive_pred = y_prev.copy()
    rw_drift_pred = y_prev + drift_train

    eval_df = pd.DataFrame(
        {
            "Date": test_df["date"].to_numpy(),
            "Aktual": y_actual,
            "Diff_Aktual": diff_actual,
            "Pred_Diff": pred_dy,
            "Residual": res_test,
            "Ramalan": ramalan,
            "Lower_95": lower_ci,
            "Upper_95": upper_ci,
            "Dalam_CI": in_ci,
            "Naive": naive_pred,
            "RW_Drift": rw_drift_pred,
            "Abs_Err_Model": np.abs(y_actual - ramalan),
            "Sq_Err_Model": (y_actual - ramalan) ** 2,
            "APE_Model": np.abs(y_actual - ramalan) / y_actual * 100.0,
        }
    )

    def _calc_metrics(pred: np.ndarray) -> Tuple[float, float, float]:
        err = y_actual - pred
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mape = float(np.mean(np.abs(err) / y_actual) * 100.0)
        return mae, rmse, mape

    mae_m, rmse_m, mape_m = _calc_metrics(ramalan)
    mae_n, rmse_n, mape_n = _calc_metrics(naive_pred)
    mae_d, rmse_d, mape_d = _calc_metrics(rw_drift_pred)

    theil_u2_m = float(rmse_m / rmse_n) if rmse_n > 0 else np.nan
    theil_u2_d = float(rmse_d / rmse_n) if rmse_n > 0 else np.nan
    ci_coverage = float(np.mean(in_ci) * 100.0)

    if theil_u2_m < 1.0:
        interp_m = (
            f"Theil's U2 = {theil_u2_m:.4f} (< 1): model mengungguli benchmark Naive pada data uji."
        )
    elif np.isclose(theil_u2_m, 1.0, atol=1e-4):
        interp_m = f"Theil's U2 = {theil_u2_m:.4f} (≈ 1): performa model setara benchmark Naive."
    else:
        interp_m = (
            f"Theil's U2 = {theil_u2_m:.4f} (> 1): model belum mengalahkan Naive, "
            "konsisten dengan karakter harga saham yang mendekati random walk."
        )

    metrik_df = pd.DataFrame(
        [
            {
                "Model": model_result["model_name"],
                "MAE": mae_m,
                "RMSE": rmse_m,
                "MAPE_Persen": mape_m,
                "Theil_U2": theil_u2_m,
                "Cakupan_CI_Persen": ci_coverage,
                "Interpretasi": interp_m,
            },
            {
                "Model": "Naive (Yt-1)",
                "MAE": mae_n,
                "RMSE": rmse_n,
                "MAPE_Persen": mape_n,
                "Theil_U2": 1.0,
                "Cakupan_CI_Persen": np.nan,
                "Interpretasi": "Benchmark acuan random walk tanpa drift.",
            },
            {
                "Model": f"Random Walk + Drift (drift={drift_train:.2f})",
                "MAE": mae_d,
                "RMSE": rmse_d,
                "MAPE_Persen": mape_d,
                "Theil_U2": theil_u2_d,
                "Cakupan_CI_Persen": np.nan,
                "Interpretasi": (
                    "Lebih baik dari Naive" if theil_u2_d < 1.0 else "Setara atau di bawah Naive"
                ),
            },
        ]
    )

    return eval_df, metrik_df


def _integrated_psi_weights(
    ar_params: Sequence[float],
    ma_params: Sequence[float],
    d: int,
    horizon: int,
) -> np.ndarray:
    """Menghitung bobot MA(∞) terintegrasi ψ_0, ψ_1, ..., ψ_{horizon-1} untuk ARIMA(p, d, q).

    Polinomial AR terintegrasi: Φ*(B) = (1 - φ1 B - ... - φp B^p) * (1 - B)^d
    Polinomial MA: Θ(B) = 1 + θ1 B + ... + θq B^q
    Bobot ψ memenuhi Φ*(B) * Ψ(B) = Θ(B), dengan ψ_0 = 1.
    """
    ar_poly = np.concatenate(([1.0], -np.asarray(ar_params, dtype=float)))
    diff_poly = np.array([1.0], dtype=float)
    for _ in range(int(d)):
        diff_poly = np.convolve(diff_poly, np.array([1.0, -1.0]))
    phi_star = np.convolve(ar_poly, diff_poly)  # koefisien B^0, B^1, ..., B^(p+d)

    theta = np.concatenate(([1.0], np.asarray(ma_params, dtype=float)))

    psi = np.zeros(int(horizon), dtype=float)
    psi[0] = 1.0
    for j in range(1, int(horizon)):
        th_j = theta[j] if j < len(theta) else 0.0
        ar_sum = 0.0
        for k in range(1, min(j + 1, len(phi_star))):
            ar_sum += phi_star[k] * psi[j - k]
        psi[j] = th_j - ar_sum
    return psi


def proyeksi(
    full_df: pd.DataFrame,
    model_result: Dict[str, Any],
    d: int,
    horizon: int = DEFAULT_FORECAST_HORIZON,
    z_interval: float = DEFAULT_Z_INTERVAL,
) -> pd.DataFrame:
    """Memproyeksikan harga saham untuk N hari kerja ke depan dengan interval berbasis bobot psi."""
    full_close = full_df["close"].to_numpy(dtype=float)
    last_date = pd.Timestamp(full_df["date"].iloc[-1])
    _, e_all = _recompute_residuals_on_full_series(full_close, model_result, d)

    w_hist = list(np.diff(full_close, n=d) if d > 0 else full_close.copy())
    e_hist = list(e_all)

    p = model_result["p"]
    q = model_result["q"]
    c = float(model_result["c"])
    phi = model_result["ar_params"]
    theta = model_result["ma_params"]
    sigma = float(model_result["sigma"])

    psi = _integrated_psi_weights(phi, theta, d=d, horizon=horizon)
    cum_psi_sq = np.cumsum(psi ** 2)
    se_h = sigma * np.sqrt(cum_psi_sq)

    future_dates = pd.bdate_range(start=last_date + pd.offsets.BDay(1), periods=int(horizon))

    y_hist = list(full_close)
    rows: List[Dict[str, Any]] = []

    for h in range(1, int(horizon) + 1):
        w_hat = c
        for i in range(1, p + 1):
            w_hat += phi[i - 1] * w_hist[-i]
        for j in range(1, q + 1):
            w_hat += theta[j - 1] * e_hist[-j]

        w_hist.append(w_hat)
        e_hist.append(0.0)  # Ekspektasi residual masa depan = 0

        if d == 0:
            y_hat = w_hat
            pred_dy = y_hat - y_hist[-1]
        elif d == 1:
            pred_dy = w_hat
            y_hat = y_hist[-1] + pred_dy
        else:
            prev_dy = y_hist[-1] - y_hist[-2]
            pred_dy = prev_dy + w_hat
            y_hat = y_hist[-1] + pred_dy

        y_hist.append(y_hat)
        se_val = float(se_h[h - 1])
        rows.append(
            {
                "Horizon": h,
                "Tanggal": future_dates[h - 1],
                "Pred_Diff": float(pred_dy),
                "Ramalan": float(y_hat),
                "Lower_95": float(y_hat - z_interval * se_val),
                "Upper_95": float(y_hat + z_interval * se_val),
                "SE_h": se_val,
                "Psi_h_minus_1": float(psi[h - 1]),
            }
        )

    return pd.DataFrame(rows)


def _build_kandidat_table(model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Menyusun tabel perbandingan seluruh model kandidat."""
    records: List[Dict[str, Any]] = []
    for name, res in model_results.items():
        diag = res["diagnostik"]
        mle = res["mle_pembanding"]
        records.append(
            {
                "Model": name,
                "Metode": res["metode"],
                "k": res["k_params"],
                "n_eff": res["n_eff"],
                "c": res["c"],
                "t_c": res["t_c"],
                "AR1": res["ar_params"][0] if len(res["ar_params"]) >= 1 else np.nan,
                "t_AR1": res["t_ar"][0] if len(res["t_ar"]) >= 1 else np.nan,
                "AR2": res["ar_params"][1] if len(res["ar_params"]) >= 2 else np.nan,
                "t_AR2": res["t_ar"][1] if len(res["t_ar"]) >= 2 else np.nan,
                "MA1": res["ma_params"][0] if len(res["ma_params"]) >= 1 else np.nan,
                "t_MA1": res["t_ma"][0] if len(res["t_ma"]) >= 1 else np.nan,
                "MA2": res["ma_params"][1] if len(res["ma_params"]) >= 2 else np.nan,
                "t_MA2": res["t_ma"][1] if len(res["t_ma"]) >= 2 else np.nan,
                "SSE": res["sse"],
                "Sigma": res["sigma"],
                "AIC": res["aic"],
                "BIC": res["bic"],
                "Ljung_Box_Q": diag["q_stat"],
                "Ljung_Box_p": diag["lb_pvalue"],
                "White_Noise": diag["white_noise"],
                "Status_WN": diag["status_white_noise"],
                "Skewness": diag["skewness"],
                "Excess_Kurtosis": diag["excess_kurtosis"],
                "Jarque_Bera": diag["jb_stat"],
                "JB_p": diag["jb_pvalue"],
                "MLE_AIC_Pembanding": mle["aic_sm"],
            }
        )
    return pd.DataFrame(records)


def _generate_conclusions(
    split_info: Dict[str, Any],
    adf_level: Dict[str, Any],
    adf_diff: Dict[str, Any],
    orde_rek: Dict[str, int],
    selection: Dict[str, Any],
    metrik_df: pd.DataFrame,
    proyeksi_df: pd.DataFrame,
) -> List[str]:
    """Merakit kesimpulan analisis secara dinamis dari seluruh hasil perhitungan."""
    sel_name = selection["model_name"]
    sel_detail = selection["detail"]
    diag = sel_detail["diagnostik"]
    row_model = metrik_df.iloc[0]
    row_naive = metrik_df.iloc[1]
    last_proj = proyeksi_df.iloc[-1]
    first_proj = proyeksi_df.iloc[0]

    kesimpulan = [
        (
            f"Data historis terdiri dari {split_info['n_total']:,} observasi harian "
            f"({split_info['tanggal_awal']} s.d. {split_info['tanggal_akhir']}), "
            f"dibagi kronologis menjadi {split_info['n_train']:,} data latih "
            f"({split_info['rasio_latih']:.0%}) dan {split_info['n_test']:,} data uji "
            f"({1.0 - split_info['rasio_latih']:.0%})."
        ),
        (
            f"Uji ADF manual pada level menghasilkan t = {adf_level['t_stat']:.4f} "
            f"(nilai kritis {adf_level['nilai_kritis']:.4f}) sehingga seri level "
            f"{'stasioner' if adf_level['stasioner'] else 'tidak stasioner'}. "
            f"Setelah differencing orde d = {orde_rek['d']}, uji ADF menghasilkan "
            f"t = {adf_diff['t_stat']:.4f} (nilai kritis {adf_diff['nilai_kritis']:.4f}) "
            f"sehingga seri stasioner dan orde differencing d = {orde_rek['d']} valid."
        ),
        (
            f"Identifikasi ACF/PACF pada data latih merekomendasikan p_max = {orde_rek['p_max']} "
            f"dan q_max = {orde_rek['q_max']}. Model terpilih adalah {sel_name} "
            f"(metode {sel_detail['metode']}) dengan AIC = {sel_detail['aic']:.2f}, "
            f"BIC = {sel_detail['bic']:.2f}, sigma = {sel_detail['sigma']:.2f}, dan "
            f"Ljung-Box Q({diag['lags']}) = {diag['q_stat']:.2f} (p = {diag['lb_pvalue']:.4f}, "
            f"status: {diag['status_white_noise']})."
        ),
        (
            f"Evaluasi out-of-sample one-step-ahead pada data uji menghasilkan "
            f"MAE = {row_model['MAE']:.2f}, RMSE = {row_model['RMSE']:.2f}, "
            f"MAPE = {row_model['MAPE_Persen']:.2f}%, cakupan interval 95% = "
            f"{row_model['Cakupan_CI_Persen']:.2f}%, dan Theil's U2 = {row_model['Theil_U2']:.4f} "
            f"dibandingkan Naive (RMSE = {row_naive['RMSE']:.2f})."
        ),
        (
            f"Proyeksi {len(proyeksi_df)} hari kerja ke depan menunjukkan ramalan mulai dari "
            f"Rp {first_proj['Ramalan']:,.2f} ({pd.Timestamp(first_proj['Tanggal']).strftime('%Y-%m-%d')}) "
            f"hingga Rp {last_proj['Ramalan']:,.2f} ({pd.Timestamp(last_proj['Tanggal']).strftime('%Y-%m-%d')}), "
            f"dengan rentang interval kepercayaan 95% akhir Rp {last_proj['Lower_95']:,.2f} – "
            f"Rp {last_proj['Upper_95']:,.2f}."
        ),
    ]
    return kesimpulan


def run_pipeline(
    df: pd.DataFrame,
    config: Optional[Config] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Menjalankan seluruh alur Box-Jenkins ARIMA secara deterministik.

    Tidak menulis file, tidak mencetak ke stdout, dan tidak memakai variabel global.
    """
    cfg = config if config is not None else Config()
    cfg.validate()

    data = df[["date", "close"]].copy()
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna().sort_values("date").reset_index(drop=True)

    if len(data) < MIN_OBSERVATIONS:
        raise ValueError(
            f"Jumlah observasi ({len(data)}) kurang dari batas minimum ({MIN_OBSERVATIONS})."
        )

    # 1. Split kronologis
    n_total = len(data)
    n_train = int(round(n_total * cfg.split_ratio))
    n_train = max(MIN_EFFECTIVE_SAMPLE + 10, min(n_train, n_total - 5))
    train_df = data.iloc[:n_train].reset_index(drop=True)
    test_df = data.iloc[n_train:].reset_index(drop=True)

    split_info = {
        "n_total": int(n_total),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "rasio_latih": float(len(train_df) / n_total),
        "tanggal_awal": train_df["date"].iloc[0].strftime("%Y-%m-%d"),
        "tanggal_akhir_latih": train_df["date"].iloc[-1].strftime("%Y-%m-%d"),
        "tanggal_awal_uji": test_df["date"].iloc[0].strftime("%Y-%m-%d"),
        "tanggal_akhir": test_df["date"].iloc[-1].strftime("%Y-%m-%d"),
        "train_df": train_df,
        "test_df": test_df,
    }

    # 2. Uji ADF manual (Level & Differencing otomatis)
    train_close = train_df["close"].to_numpy(dtype=float)
    adf_level = adf_manual(train_close, lags=1, alpha=cfg.alpha, label="Level (Yt)")

    d_auto = 0
    stationary_series = train_close.copy()
    adf_diff = adf_level

    if not adf_level["stasioner"]:
        for cand_d in range(1, cfg.max_d + 1):
            diff_cand = np.diff(train_close, n=cand_d)
            adf_cand = adf_manual(
                diff_cand,
                lags=0,
                alpha=cfg.alpha,
                label=f"Diff_{cand_d} (Δ^{cand_d}Yt)" if cand_d > 1 else "Diff_1 (ΔYt)",
            )
            d_auto = cand_d
            stationary_series = diff_cand
            adf_diff = adf_cand
            if adf_cand["stasioner"]:
                break

    # 3. ACF & PACF pada seri stasioner data latih
    acf_pacf_res = hitung_acf_pacf(
        stationary_series,
        nlags=cfg.acf_pacf_lags,
        z_interval=cfg.z_interval,
        method=cfg.acf_method,
        max_p=cfg.max_p,
        max_q=cfg.max_q,
    )

    orde_rekomendasi = {
        "d": int(d_auto),
        "p_max": int(acf_pacf_res["p_rekomendasi"]),
        "q_max": int(acf_pacf_res["q_rekomendasi"]),
    }

    # 4 & 5 & 6. Bangkitkan kandidat, estimasi pada sampel bersama, dan diagnostik
    kandidat_orders = bangkitkan_kandidat(
        acf_pacf_res, d=d_auto, max_p=cfg.max_p, max_q=cfg.max_q
    )
    max_order_align = max(cfg.max_p, cfg.max_q, 2)

    model_results: Dict[str, Dict[str, Any]] = {}
    for order in kandidat_orders:
        res = fit_model(
            stationary_series,
            order=order,
            max_order_align=max_order_align,
            ljung_box_lags=cfg.ljung_box_lags,
            alpha=cfg.alpha,
        )
        model_results[res["model_name"]] = res

    kandidat_df = _build_kandidat_table(model_results)

    # 7. Pemilihan model
    selection = pilih_model(
        kandidat_df,
        model_results=model_results,
        alpha=cfg.alpha,
        model_name=model_name,
    )
    kandidat_ranked_df = selection["kandidat_ranked"]
    selected_detail = selection["detail"]

    # 8 & 9. Evaluasi out-of-sample & benchmark
    evaluasi_df, metrik_df = evaluasi_uji(
        train_df=train_df,
        test_df=test_df,
        model_result=selected_detail,
        d=d_auto,
        z_interval=cfg.z_interval,
    )

    # 10. Proyeksi N hari kerja ke depan
    proyeksi_df = proyeksi(
        full_df=data,
        model_result=selected_detail,
        d=d_auto,
        horizon=cfg.forecast_horizon,
        z_interval=cfg.z_interval,
    )

    # Kumpulkan peringatan & kesimpulan dinamis
    peringatan = list(selection["peringatan"])
    theil_u2 = float(metrik_df.iloc[0]["Theil_U2"])
    if theil_u2 >= 1.0:
        peringatan.append(
            f"Nilai Theil's U2 = {theil_u2:.4f} (≥ 1): akurasi out-of-sample belum mengalahkan "
            "model Naive. Harga saham secara empiris mendekati proses random walk."
        )
    else:
        peringatan.append(
            "Harga saham pada umumnya mendekati proses random walk dan sangat dipengaruhi "
            "sentimen pasar serta informasi baru yang tidak tertangkap pola historis."
        )
    peringatan.append(
        "Catatan penting: hasil analisis statistik ini semata-mata untuk tujuan akademis "
        "dan edukasi, BUKAN merupakan rekomendasi atau saran investasi."
    )

    kesimpulan = _generate_conclusions(
        split_info=split_info,
        adf_level=adf_level,
        adf_diff=adf_diff,
        orde_rek=orde_rekomendasi,
        selection=selection,
        metrik_df=metrik_df,
        proyeksi_df=proyeksi_df,
    )

    residual_map = {name: res["residuals"] for name, res in model_results.items()}

    return {
        "config": asdict(cfg),
        "split": split_info,
        "adf_level": adf_level,
        "adf_diff": adf_diff,
        "acf_pacf": acf_pacf_res,
        "orde_rekomendasi": orde_rekomendasi,
        "kandidat": kandidat_ranked_df,
        "model_terpilih": selection,
        "model_detail": model_results,
        "residual": residual_map,
        "evaluasi_uji": evaluasi_df,
        "metrik": metrik_df,
        "proyeksi": proyeksi_df,
        "peringatan": peringatan,
        "kesimpulan": kesimpulan,
    }

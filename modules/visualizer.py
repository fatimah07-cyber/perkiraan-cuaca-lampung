import matplotlib.dates as mdates
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class WeatherVisualizer:
    """
    Class OOP untuk menghasilkan seluruh visualisasi grafik berbasis Matplotlib
    yang terpisah dari logika antarmuka Streamlit.
    """

    def __init__(self, style: str = "seaborn-v0_8-whitegrid"):
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("default")

    def plot_thermal_spline(
        self,
        label: str,
        raw_dt: list,
        raw_temp: np.ndarray,
        dew_point: np.ndarray,
        apparent_temp: np.ndarray,
        dense_dt: list,
        dense_temp: np.ndarray,
        peak_info: dict,
        base_temp_c: float = 26.0,
    ) -> plt.Figure:
        """Membandingkan data diskret BMKG vs kurva Cubic Spline, Dew Point, dan Heat Index."""
        fig, ax = plt.subplots(figsize=(10, 4.8))

        ax.plot(
            dense_dt,
            dense_temp,
            color="#D62728",
            linewidth=2.2,
            label="Suhu Interpolasi (Cubic Spline)",
        )
        ax.scatter(
            raw_dt,
            raw_temp,
            color="#8C1515",
            s=38,
            zorder=5,
            label="Data Asli BMKG (per 3 jam)",
        )

        ax.plot(
            raw_dt,
            apparent_temp,
            color="#FF7F0E",
            linestyle="--",
            marker="s",
            markersize=4,
            linewidth=1.5,
            label="Suhu Terasa / Heat Index (Steadman)",
        )
        ax.plot(
            raw_dt,
            dew_point,
            color="#1F77B4",
            linestyle=":",
            marker="^",
            markersize=4,
            linewidth=1.6,
            label="Titik Embun / Dew Point (Magnus)",
        )

        ax.axhline(
            base_temp_c,
            color="#2CA02C",
            linestyle="-.",
            linewidth=1.2,
            alpha=0.8,
            label=f"Ambang Nyaman ({base_temp_c:.1f}°C)",
        )
        ax.fill_between(
            dense_dt,
            base_temp_c,
            dense_temp,
            where=(dense_temp > base_temp_c),
            color="#FF9896",
            alpha=0.28,
            label="Area Beban Panas (CDH)",
        )

        ax.scatter(
            [peak_info["peak_datetime"]],
            [peak_info["peak_value"]],
            color="#FFD700",
            edgecolor="black",
            s=110,
            marker="*",
            zorder=6,
            label=f"Puncak Spline: {peak_info['peak_value']:.2f}°C",
        )

        ax.set_title(f"Profil Termal & Interpolasi Cubic Spline — {label}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Waktu Lokal (WIB)")
        ax.set_ylabel("Temperatur (°C)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
        ax.legend(loc="best", fontsize=8.5, ncol=2)
        fig.tight_layout()
        return fig

    def plot_uv_and_clouds(
        self,
        label: str,
        raw_dt: list,
        uv_clear: np.ndarray,
        uv_est: np.ndarray,
        cloud_pct: np.ndarray,
    ) -> plt.Figure:
        """Menampilkan perbandingan UV langit cerah vs UV tereduksi awan dan persentase tutupan awan."""
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
        )

        ax1.axhspan(0, 3, color="#2ECC71", alpha=0.08)
        ax1.axhspan(3, 6, color="#F1C40F", alpha=0.10)
        ax1.axhspan(6, 8, color="#E67E22", alpha=0.12)
        ax1.axhspan(8, 11, color="#E74C3C", alpha=0.12)
        ax1.axhspan(11, 15, color="#8E44AD", alpha=0.12)

        ax1.plot(
            raw_dt,
            uv_clear,
            color="#95A5A6",
            linestyle="--",
            linewidth=1.5,
            label="Estimasi UV Langit Cerah (Clear-Sky)",
        )
        ax1.plot(
            raw_dt,
            uv_est,
            color="#8E44AD",
            marker="o",
            markersize=4.5,
            linewidth=2.2,
            label="Estimasi UV Aktual (Kasten-Czeplak)",
        )
        ax1.fill_between(raw_dt, 0, uv_est, color="#9B59B6", alpha=0.22)
        ax1.set_ylim(0, max(12.5, float(np.max(uv_clear)) + 1.5))
        ax1.set_ylabel("Indeks UV")
        ax1.set_title(f"Estimasi Indeks UV & Atenuasi Tutupan Awan — {label}", fontsize=12, fontweight="bold")
        ax1.legend(loc="upper right", fontsize=8.5)

        ax2.bar(raw_dt, cloud_pct, width=0.08, color="#5DADE2", alpha=0.85, label="Tutupan Awan (%)")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Awan (%)")
        ax2.set_xlabel("Waktu Lokal (WIB)")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
        ax2.legend(loc="upper right", fontsize=8.5)

        fig.tight_layout()
        return fig

    def plot_wind_rose(
        self, label: str, directions_deg: np.ndarray, speeds_kmh: np.ndarray
    ) -> plt.Figure:
        """Membuat diagram Wind Rose (polar plot) 8 sektor mata angin."""
        fig = plt.figure(figsize=(5.5, 5.0))
        ax = fig.add_subplot(111, projection="polar")

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        shifted = (directions_deg + 22.5) % 360.0
        sector_idx = (shifted // 45.0).astype(int)

        counts = np.zeros(8, dtype=float)
        mean_speeds = np.zeros(8, dtype=float)
        for i in range(8):
            mask = sector_idx == i
            counts[i] = float(np.sum(mask))
            mean_speeds[i] = float(np.mean(speeds_kmh[mask])) if np.any(mask) else 0.0

        angles = np.deg2rad(np.arange(0, 360, 45))
        width = np.deg2rad(38)

        norm = plt.Normalize(vmin=0, vmax=max(20.0, float(np.max(speeds_kmh))))
        colors = plt.cm.YlOrRd(norm(mean_speeds))

        ax.bar(
            angles,
            counts,
            width=width,
            color=colors,
            edgecolor="#333333",
            linewidth=0.8,
            alpha=0.88,
        )

        ax.set_xticks(angles)
        ax.set_xticklabels(["U (N)", "TL (NE)", "T (E)", "TG (SE)", "S (S)", "BD (SW)", "B (W)", "BL (NW)"])
        ax.set_title(f"Wind Rose (Frekuensi & Kecepatan)\n{label}", fontsize=11, fontweight="bold", pad=16)

        sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.12, shrink=0.8)
        cbar.set_label("Kecepatan Rata-rata (km/jam)", fontsize=8.5)

        fig.tight_layout()
        return fig

    def plot_temp_humidity_regression(
        self,
        label: str,
        suhu_c: np.ndarray,
        kelembapan_pct: np.ndarray,
        corr_stats: dict,
    ) -> plt.Figure:
        """Menampilkan scatter plot dan garis regresi linear Suhu vs Kelembapan (scipy.stats)."""
        fig, ax = plt.subplots(figsize=(5.8, 4.8))

        ax.scatter(
            suhu_c,
            kelembapan_pct,
            color="#2980B9",
            alpha=0.8,
            s=55,
            edgecolor="white",
            label="Observasi Prakiraan",
        )

        x_line = np.linspace(float(np.min(suhu_c)), float(np.max(suhu_c)), 100)
        y_line = corr_stats["slope"] * x_line + corr_stats["intercept"]
        ax.plot(
            x_line,
            y_line,
            color="#C0392B",
            linewidth=2.0,
            label=(
                f"Regresi: RH = {corr_stats['slope']:.2f}T + {corr_stats['intercept']:.1f}\n"
                f"r = {corr_stats['pearson_r']:.3f} | R² = {corr_stats['r_squared']:.3f}"
            ),
        )

        ax.set_title(f"Korelasi Suhu vs Kelembapan\n{label}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Suhu Udara (°C)")
        ax.set_ylabel("Kelembapan Relatif (%)")
        ax.legend(loc="best", fontsize=8.5)
        fig.tight_layout()
        return fig

    def plot_regional_comparison(self, summary_df: pd.DataFrame, metric_col: str) -> plt.Figure:
        """Membandingkan 1 metrik hasil komputasi di seluruh 8 titik Lampung."""
        df_sorted = summary_df.sort_values(by=metric_col, ascending=True)

        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        colors = [
            "#1F77B4" if w == "Bandar Lampung" else "#E67E22"
            for w in df_sorted["Wilayah"]
        ]

        bars = ax.barh(
            df_sorted["Lokasi"],
            df_sorted[metric_col],
            color=colors,
            edgecolor="#333333",
            alpha=0.9,
        )

        for bar in bars:
            val = bar.get_width()
            ax.text(
                val + (0.015 * max(df_sorted[metric_col].max(), 1.0)),
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.2f}",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

        legend_handles = [
            Patch(facecolor="#1F77B4", label="Bandar Lampung (Sekitar ITERA)"),
            Patch(facecolor="#E67E22", label="Lampung Selatan"),
        ]
        ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5)
        ax.set_xlabel(metric_col)
        ax.set_title(f"Komparasi 8 Titik Lampung — {metric_col}", fontsize=12, fontweight="bold")
        ax.set_xlim(0, df_sorted[metric_col].max() * 1.15 if df_sorted[metric_col].max() > 0 else 10)
        fig.tight_layout()
        return fig

    def plot_hourly_rainfall(self, label: str, hourly_df: pd.DataFrame) -> plt.Figure:
        """Menampilkan grafik curah hujan per jam (mm/jam) dan probabilitas hujan (%)."""
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
        )

        dt_vals = hourly_df["datetime"]
        rain_mmh = hourly_df["Curah Hujan (mm/j)"]
        prob_pct = hourly_df["Peluang Hujan (%)"]

        ax1.bar(
            dt_vals,
            rain_mmh,
            width=0.032,
            color="#2E86C1",
            edgecolor="#1B4F72",
            alpha=0.88,
            label="Laju Curah Hujan (mm/jam)",
        )
        ax1.axhline(1.67, color="#F39C12", linestyle="--", linewidth=1.1, label="Batas Hujan Sedang (>5 mm/3j)")
        ax1.axhline(3.33, color="#E74C3C", linestyle="--", linewidth=1.1, label="Batas Hujan Lebat (>10 mm/3j)")
        ax1.set_ylim(0, max(3.8, float(rain_mmh.max()) * 1.25))
        ax1.set_ylabel("Curah Hujan (mm/j)")
        ax1.set_title(f"Intensitas Curah Hujan & Probabilitas Per Jam — {label}", fontsize=12, fontweight="bold")
        ax1.legend(loc="upper right", fontsize=8.5)

        ax2.plot(dt_vals, prob_pct, color="#16A085", linewidth=2.0, label="Probabilitas Hujan (%)")
        ax2.fill_between(dt_vals, 0, prob_pct, color="#1ABC9C", alpha=0.2)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Peluang (%)")
        ax2.set_xlabel("Waktu Lokal (WIB)")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
        ax2.legend(loc="upper right", fontsize=8.5)

        fig.tight_layout()
        return fig
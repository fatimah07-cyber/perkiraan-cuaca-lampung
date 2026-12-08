import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.analyzer import (
    ForecastInterpolator,
    PrecipitationAnalyzer,
    SolarUVAnalyzer,
    ThermalAnalyzer,
    WeatherAdvisor,
)
from modules.api_client import BMKGClient
from modules.visualizer import WeatherVisualizer

st.set_page_config(
    page_title="Perkiraan Cuaca Lampung Selatan dan Bandar Lampung",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS responsif agar nyaman di layar HP maupun Desktop
st.markdown(
    """
    <style>
    .hourly-scroll-wrapper {
        display: flex;
        flex-direction: row;
        overflow-x: auto;
        gap: 10px;
        padding: 8px 4px 14px 4px;
        -webkit-overflow-scrolling: touch;
    }
    .hourly-card {
        min-width: 118px;
        max-width: 128px;
        flex: 0 0 auto;
        border-radius: 14px;
        padding: 10px 8px;
        text-align: center;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

WEATHER_SVG_ICONS = {
    "clear_day": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <circle cx="32" cy="32" r="14" fill="#FDB813"/>
            <g stroke="#FDB813" stroke-width="4" stroke-linecap="round">
                <line x1="32" y1="6" x2="32" y2="12"/><line x1="32" y1="52" x2="32" y2="58"/>
                <line x1="6" y1="32" x2="12" y2="32"/><line x1="52" y1="32" x2="58" y2="32"/>
                <line x1="13.6" y1="13.6" x2="17.9" y2="17.9"/><line x1="46.1" y1="46.1" x2="50.4" y2="50.4"/>
                <line x1="13.6" y1="50.4" x2="17.9" y2="46.1"/><line x1="46.1" y1="17.9" x2="50.4" y2="13.6"/>
            </g>
        </svg>""",
    "clear_night": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <path d="M40 12A20 20 0 1 0 52 44A16 16 0 1 1 40 12Z" fill="#F4D03F"/>
        </svg>""",
    "partly_cloudy": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <circle cx="24" cy="24" r="11" fill="#FDB813"/>
            <path d="M22 46h24a10 10 0 0 0 1-19.9A13 13 0 0 0 22 23a11 11 0 0 0 0 23z" fill="#D6EAF8" stroke="#85C1E9" stroke-width="2"/>
        </svg>""",
    "partly_cloudy_night": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <path d="M26 12A12 12 0 1 0 34 30A10 10 0 1 1 26 12Z" fill="#F4D03F"/>
            <path d="M22 48h24a10 10 0 0 0 1-19.9A13 13 0 0 0 22 25a11 11 0 0 0 0 23z" fill="#AEB6BF"/>
        </svg>""",
    "cloudy": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <path d="M18 46h28a11 11 0 0 0 1-21.9A15 15 0 0 0 18 21a12 12 0 0 0 0 25z" fill="#AEB6BF" stroke="#808B96" stroke-width="2"/>
        </svg>""",
    "light_rain": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <path d="M18 40h28a10 10 0 0 0 1-19.9A14 14 0 0 0 18 17a11 11 0 0 0 0 23z" fill="#85929E"/>
            <g stroke="#3498DB" stroke-width="3" stroke-linecap="round">
                <line x1="23" y1="45" x2="20" y2="54"/>
                <line x1="33" y1="45" x2="30" y2="54"/>
                <line x1="43" y1="45" x2="40" y2="54"/>
            </g>
        </svg>""",
    "heavy_rain": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <path d="M18 38h28a10 10 0 0 0 1-19.9A14 14 0 0 0 18 15a11 11 0 0 0 0 23z" fill="#5D6D7E"/>
            <g stroke="#1F618D" stroke-width="3.2" stroke-linecap="round">
                <line x1="20" y1="43" x2="16" y2="55"/><line x1="28" y1="43" x2="24" y2="55"/>
                <line x1="36" y1="43" x2="32" y2="55"/><line x1="44" y1="43" x2="40" y2="55"/>
            </g>
        </svg>""",
    "thunder": """
        <svg width="42" height="42" viewBox="0 0 64 64">
            <path d="M18 38h28a10 10 0 0 0 1-19.9A14 14 0 0 0 18 15a11 11 0 0 0 0 23z" fill="#34495E"/>
            <polygon points="33,38 24,51 31,51 28,61 41,46 33,46" fill="#F1C40F"/>
            <line x1="20" y1="43" x2="17" y2="53" stroke="#3498DB" stroke-width="3" stroke-linecap="round"/>
            <line x1="45" y1="43" x2="42" y2="53" stroke="#3498DB" stroke-width="3" stroke-linecap="round"/>
        </svg>""",
}


@st.cache_data(ttl=1800, show_spinner="Mengambil data prakiraan cuaca dari API BMKG...")
def load_all_weather_data() -> dict:
    client = BMKGClient(cache_path="data/sample_bmkg.json")
    return client.fetch_all_locations(save_backup=True)


def render_hourly_cards(hourly_df: pd.DataFrame, selected_day: str):
    """Merender kartu prakiraan cuaca per jam yang bisa digeser horizontal di HP."""
    df_view = hourly_df if selected_day == "Semua Hari" else hourly_df[hourly_df["Hari"] == selected_day]
    if df_view.empty:
        st.info("Data untuk hari yang dipilih belum tersedia.")
        return

    cards_html = ['<div class="hourly-scroll-wrapper">']
    for _, item in df_view.iterrows():
        svg_icon = WEATHER_SVG_ICONS.get(item["icon_key"], WEATHER_SVG_ICONS["cloudy"])
        is_raining = item["Curah Hujan (mm/j)"] > 0 or item["Intensitas Hujan"] != "Tidak Hujan"
        border_color = "#3498DB" if is_raining else "#D5D8DC"
        bg_color = "rgba(52, 152, 219, 0.09)" if is_raining else "rgba(128, 139, 150, 0.06)"

        rain_badge = (
            f"<div style='color:#2874A6; font-weight:700; font-size:11.5px;'>💧 {item['Curah Hujan (mm/j)']:.1f} mm/j ({item['Peluang Hujan (%)']:.0f}%)</div>"
            if is_raining
            else f"<div style='color:#7F8C8D; font-size:11px;'>💧 {item['Peluang Hujan (%)']:.0f}% hujan</div>"
        )

        cards_html.append(
            f'<div class="hourly-card" style="border:1.5px solid {border_color}; background:{bg_color};">'
            f'<div style="font-size:11px; color:#7F8C8D; font-weight:600;">{item["Hari"]}</div>'
            f'<div style="font-size:15px; font-weight:800; margin-bottom:2px;">{item["Jam"]}</div>'
            f'<div style="margin:4px 0;">{svg_icon}</div>'
            f'<div style="font-size:18px; font-weight:800; color:#E74C3C;">{item["Suhu (°C)"]:.1f}°C</div>'
            f'<div style="font-size:11px; color:#D35400; margin-bottom:4px;">Terasa {item["Terasa (°C)"]:.1f}°C</div>'
            f'<div style="font-size:11px; font-weight:600; min-height:28px;">{item["Cuaca"]}</div>'
            f"{rain_badge}"
            f"</div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)


def build_regional_summary(all_data: dict, base_temp_c: float) -> pd.DataFrame:
    rows = []
    for nama_lokasi, loc_data in all_data.items():
        th = ThermalAnalyzer(loc_data)
        sol = SolarUVAnalyzer(loc_data)
        precip = PrecipitationAnalyzer(loc_data)
        itp = ForecastInterpolator(loc_data)

        dp = th.compute_dew_point()
        at = th.compute_apparent_temperature()
        uv = sol.compute_uv_index()
        rain_res = precip.analyze_precipitation()
        peak = itp.find_exact_peak(th.suhu_c)
        cdh = itp.compute_cooling_degree_hours(base_temp_c=base_temp_c)

        rows.append({
            "Lokasi": nama_lokasi,
            "Wilayah": loc_data["wilayah"],
            "Suhu Puncak Spline (°C)": peak["peak_value"],
            "Suhu Terasa Maks (°C)": float(np.max(at)),
            "Total Curah Hujan (mm)": rain_res["total_akumulasi_mm"],
            "Indeks UV Maks": float(np.max(uv["uv_estimated"])),
            "Beban Panas CDH (°C·jam)": cdh,
            "Rata-rata Titik Embun (°C)": round(float(np.mean(dp)), 2),
        })
    return pd.DataFrame(rows)


def main():
    st.title("🌤️ Perkiraan Cuaca Lampung Selatan dan Bandar Lampung")
    st.caption(
        "Analisis Meteorologi Komputasional berbasis API Terbuka BMKG — "
        "Prakiraan Per Jam, Intensitas Musim Hujan, Titik Embun, Heat Index, Estimasi UV, & Cubic Spline."
    )

    try:
        all_data = load_all_weather_data()
    except Exception as exc:
        st.error(f"Gagal memuat data BMKG maupun data cadangan lokal: {exc}")
        st.stop()

    # --- Kontrol Lokasi Langsung di Halaman Utama (Ramah Layar HP) ---
    daftar_lokasi = list(all_data.keys())
    top_col1, top_col2 = st.columns([2, 1])
    with top_col1:
        selected_location = st.selectbox(
            "📍 Pilih Lokasi (Lampung Selatan & Bandar Lampung):",
            daftar_lokasi,
            index=0,
        )
    with top_col2:
        chosen_day = st.selectbox(
            "📅 Filter Hari Kartu Per Jam:",
            options=["Hari Ini", "Besok", "Lusa", "Semua Hari"],
            index=0,
        )

    # --- Sidebar Pengaturan Lanjutan ---
    st.sidebar.header("⚙️ Pengaturan Komputasi")
    base_temp_c = st.sidebar.slider(
        "Ambang Suhu Nyaman untuk CDH (°C):",
        min_value=22.0,
        max_value=30.0,
        value=26.0,
        step=0.5,
    )

    step_label = st.sidebar.radio(
        "Resolusi Kurva Cubic Spline:",
        options=["15 Menit (0.25 jam)", "30 Menit (0.5 jam)", "60 Menit (1.0 jam)"],
        index=0,
    )
    step_hours = {"15 Menit (0.25 jam)": 0.25, "30 Menit (0.5 jam)": 0.5, "60 Menit (1.0 jam)": 1.0}[step_label]

    if st.sidebar.button("🔄 Perbarui Data Live BMKG"):
        st.cache_data.clear()
        st.rerun()

    loc_data = all_data[selected_location]
    st.sidebar.info(
        f"**Detail Titik BMKG**\n\n"
        f"- Desa/Kel: {loc_data['desa']}\n"
        f"- Kecamatan: {loc_data['kecamatan']}\n"
        f"- Kab/Kota: {loc_data['kotkab']}\n"
        f"- Kode ADM4: `{loc_data['adm4']}`\n"
        f"- Koordinat: `{loc_data['lat']:.4f}, {loc_data['lon']:.4f}`"
    )

    # --- Eksekusi Komputasi OOP ---
    thermal = ThermalAnalyzer(loc_data)
    solar = SolarUVAnalyzer(loc_data)
    precip = PrecipitationAnalyzer(loc_data)
    interpolator = ForecastInterpolator(loc_data)
    visualizer = WeatherVisualizer()

    dew_point = thermal.compute_dew_point()
    apparent_temp = thermal.compute_apparent_temperature()
    comfort = thermal.classify_comfort(apparent_temp)
    corr_stats = thermal.analyze_temp_humidity_correlation()
    uv_res = solar.compute_uv_index()
    rain_res = precip.analyze_precipitation()

    spline_res = interpolator.interpolate_series(thermal.suhu_c, step_hours=step_hours)
    peak_temp = interpolator.find_exact_peak(thermal.suhu_c)
    cdh_val = interpolator.compute_cooling_degree_hours(base_temp_c=base_temp_c)

    hourly_df = interpolator.build_hourly_forecast_df()
    advisor = WeatherAdvisor(selected_location, hourly_df)
    smart_notes = advisor.generate_notes()

    # --- 1. Smart Weather Notes ---
    st.subheader(f"🔔 Catatan & Peringatan Cuaca: {selected_location}")
    note_cols = st.columns(2)
    for idx, note in enumerate(smart_notes):
        target_col = note_cols[idx % 2]
        text_box = f"{note['icon']} **{note['title']}** — {note['message']}"
        if note["level"] == "warning":
            target_col.warning(text_box)
        elif note["level"] == "success":
            target_col.success(text_box)
        else:
            target_col.info(text_box)

    # --- 2. Strip Prakiraan Cuaca Per Jam (Swipe Horizontal) ---
    st.subheader(f"🕒 Prakiraan Per Jam — {chosen_day} (Geser ke samping →)")
    render_hourly_cards(hourly_df, chosen_day)

    # --- 3. Kartu Metrik Utama ---
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Suhu Terkini / Terasa",
        f"{thermal.suhu_c[0]:.1f} °C",
        delta=f"Terasa {apparent_temp[0]:.1f} °C ({comfort[0]})",
        delta_color="off",
    )
    col2.metric(
        "Akumulasi Hujan (3 Hari)",
        f"{rain_res['total_akumulasi_mm']:.1f} mm",
        delta=f"Peluang maks {np.max(rain_res['probabilitas_hujan_pct']):.0f}%",
        delta_color="off",
    )
    col3.metric(
        "Titik Embun Awal",
        f"{dew_point[0]:.1f} °C",
        delta=f"RH {thermal.kelembapan_pct[0]:.0f}%",
        delta_color="off",
    )
    col4.metric(
        "Puncak Suhu (Spline)",
        f"{peak_temp['peak_value']:.2f} °C",
        delta=peak_temp["peak_datetime"].strftime("%d %b %H:%M WIB"),
        delta_color="off",
    )
    col5.metric(
        "Estimasi UV Maks",
        f"{np.max(uv_res['uv_estimated']):.2f}",
        delta=f"Dosis {uv_res['uv_exposure_dose']} UV·jam",
        delta_color="off",
    )

    st.divider()

    # --- 4. Tab Analisis Ilmiah & Grafik Matplotlib ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌧️ Curah Hujan",
        "🌡️ Termal & Spline",
        "☀️ Estimasi UV",
        "💨 Angin & Statistik",
        "🗺️ Komparasi 8 Titik",
    ])

    with tab1:
        fig_rain = visualizer.plot_hourly_rainfall(selected_location, hourly_df)
        st.pyplot(fig_rain)
        plt.close(fig_rain)

        rainy_hours = hourly_df[hourly_df["Curah Hujan (mm/j)"] > 0]
        if not rainy_hours.empty:
            jam_hujan_str = ", ".join(
                f"{r['Hari']} {r['Jam']} ({r['Curah Hujan (mm/j)']:.1f} mm/j)"
                for _, r in rainy_hours.head(8).iterrows()
            )
            st.markdown(
                f"**Detail Jam Hujan Terdeteksi:** {jam_hujan_str}. "
                f"Total integrasi curah hujan selama periode prakiraan mencapai **{rain_res['total_akumulasi_mm']:.2f} mm**."
            )
        else:
            st.markdown(
                "**Detail Curah Hujan:** Belum terdeteksi hujan terukur (>0 mm) pada periode prakiraan ini, "
                "namun tutupan awan dan kelembapan tetap dipantau secara kontinu."
            )

    with tab2:
        fig_spline = visualizer.plot_thermal_spline(
            label=selected_location,
            raw_dt=thermal.datetimes,
            raw_temp=thermal.suhu_c,
            dew_point=dew_point,
            apparent_temp=apparent_temp,
            dense_dt=spline_res["datetimes_dense"],
            dense_temp=spline_res["values_dense"],
            peak_info=peak_temp,
            base_temp_c=base_temp_c,
        )
        st.pyplot(fig_spline)
        plt.close(fig_spline)

        st.markdown(
            f"**Interpretasi Numerik:** Interpolasi *Cubic Spline* ({step_label}) memprediksi puncak suhu "
            f"**{peak_temp['peak_value']:.2f}°C** pada **{peak_temp['peak_datetime'].strftime('%d %B %Y pukul %H:%M WIB')}**, "
            f"dengan akumulasi beban panas (*Cooling Degree Hours*) sebesar **{cdh_val:.2f} °C·jam**."
        )

    with tab3:
        fig_uv = visualizer.plot_uv_and_clouds(
            label=selected_location,
            raw_dt=thermal.datetimes,
            uv_clear=uv_res["uv_clear_sky"],
            uv_est=uv_res["uv_estimated"],
            cloud_pct=thermal.tutupan_awan_pct,
        )
        st.pyplot(fig_uv)
        plt.close(fig_uv)

    with tab4:
        c_left, c_right = st.columns(2)
        with c_left:
            fig_wind = visualizer.plot_wind_rose(
                label=selected_location,
                directions_deg=thermal.arah_angin_deg,
                speeds_kmh=thermal.angin_kmh,
            )
            st.pyplot(fig_wind)
            plt.close(fig_wind)

        with c_right:
            fig_reg = visualizer.plot_temp_humidity_regression(
                label=selected_location,
                suhu_c=thermal.suhu_c,
                kelembapan_pct=thermal.kelembapan_pct,
                corr_stats=corr_stats,
            )
            st.pyplot(fig_reg)
            plt.close(fig_reg)

        st.info(
            f"**Hasil Uji Statistik (`scipy.stats`):** Pearson $r = {corr_stats['pearson_r']}$, "
            f"$p$-value $= {corr_stats['p_value']}$, $R^2 = {corr_stats['r_squared']}$ — **{corr_stats['interpretasi']}**."
        )

    with tab5:
        summary_df = build_regional_summary(all_data, base_temp_c=base_temp_c)
        metric_options = [
            "Total Curah Hujan (mm)",
            "Suhu Puncak Spline (°C)",
            "Suhu Terasa Maks (°C)",
            "Indeks UV Maks",
            "Beban Panas CDH (°C·jam)",
            "Rata-rata Titik Embun (°C)",
        ]
        chosen_metric = st.selectbox("Pilih Parameter Komparasi Antar Lokasi:", metric_options)
        fig_comp = visualizer.plot_regional_comparison(summary_df, chosen_metric)
        st.pyplot(fig_comp)
        plt.close(fig_comp)

        st.dataframe(summary_df, width="stretch", hide_index=True)

    # --- 5. Tabel Lengkap Per Jam & Unduh CSV ---
    with st.expander("📋 Lihat Tabel Prakiraan Lengkap Per Jam & Unduh CSV"):
        tabel_tampil = hourly_df.drop(columns=["datetime", "icon_key"])
        st.dataframe(tabel_tampil, width="stretch", hide_index=True)

        csv_bytes = tabel_tampil.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇️ Unduh Prakiraan Per Jam {selected_location} (.csv)",
            data=csv_bytes,
            file_name=f"prakiraan_per_jam_{loc_data['adm4']}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
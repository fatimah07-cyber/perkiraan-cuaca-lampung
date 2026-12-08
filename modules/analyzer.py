from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.stats import linregress, pearsonr


class BaseWeatherModel:
    """
    Parent Class untuk menyimpan state data cuaca suatu titik lokasi
    serta memvalidasi input dan menangani edge cases sebelum komputasi.
    """

    def __init__(self, location_data: dict):
        records = location_data.get("records", [])
        if not records:
            raise ValueError("Data 'records' kosong, tidak dapat dilakukan analisis.")

        self.label: str = location_data.get("label", "Lokasi Lampung")
        self.wilayah: str = location_data.get("wilayah", "-")
        self.desa: str = location_data.get("desa", "-")
        self.kotkab: str = location_data.get("kotkab", "-")
        self.lat: float = float(location_data.get("lat", -5.358))
        self.lon: float = float(location_data.get("lon", 105.314))

        parsed_rows = []
        seen_dt = set()
        for row in records:
            dt = datetime.fromisoformat(row["local_datetime"])
            if dt not in seen_dt:
                seen_dt.add(dt)
                parsed_rows.append((dt, row))

        parsed_rows.sort(key=lambda item: item[0])

        self.datetimes: list[datetime] = [item[0] for item in parsed_rows]
        self.start_time: datetime = self.datetimes[0]

        self.hours: np.ndarray = np.array(
            [(dt - self.start_time).total_seconds() / 3600.0 for dt in self.datetimes],
            dtype=float,
        )

        raw_rows = [item[1] for item in parsed_rows]
        self.suhu_c: np.ndarray = np.array(
            [float(r.get("suhu_c", 0.0)) for r in raw_rows], dtype=float
        )
        self.kelembapan_pct: np.ndarray = np.clip(
            np.array([float(r.get("kelembapan_pct", 50.0)) for r in raw_rows], dtype=float),
            1.0,
            100.0,
        )
        self.angin_kmh: np.ndarray = np.clip(
            np.array([float(r.get("kecepatan_angin_kmh", 0.0)) for r in raw_rows], dtype=float),
            0.0,
            None,
        )
        self.arah_angin_deg: np.ndarray = np.array(
            [float(r.get("arah_angin_deg", 0.0)) for r in raw_rows], dtype=float
        )
        self.tutupan_awan_pct: np.ndarray = np.clip(
            np.array([float(r.get("tutupan_awan_pct", 0.0)) for r in raw_rows], dtype=float),
            0.0,
            100.0,
        )
        self.curah_hujan_mm: np.ndarray = np.clip(
            np.array([float(r.get("curah_hujan_mm", 0.0)) for r in raw_rows], dtype=float),
            0.0,
            None,
        )
        self.weather_code: np.ndarray = np.array(
            [int(r.get("weather_code", 3)) for r in raw_rows], dtype=int
        )
        self.deskripsi_cuaca: list[str] = [
            str(r.get("deskripsi_cuaca", "-")) for r in raw_rows
        ]


class ThermalAnalyzer(BaseWeatherModel):
    """Child Class untuk analisis Titik Embun (Magnus-Tetens), Suhu Terasa, dan korelasi."""

    MAGNUS_A = 17.625
    MAGNUS_B = 243.04

    @classmethod
    def calc_dew_point_array(cls, temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
        rh_safe = np.clip(rh_pct, 1.0, 100.0)
        gamma = np.log(rh_safe / 100.0) + ((cls.MAGNUS_A * temp_c) / (cls.MAGNUS_B + temp_c))
        return np.round((cls.MAGNUS_B * gamma) / (cls.MAGNUS_A - gamma), 2)

    @staticmethod
    def calc_apparent_temp_array(
        temp_c: np.ndarray, rh_pct: np.ndarray, wind_kmh: np.ndarray
    ) -> np.ndarray:
        vapor_pressure = (
            (rh_pct / 100.0) * 6.105 * np.exp((17.27 * temp_c) / (237.7 + temp_c))
        )
        wind_ms = np.clip(wind_kmh, 0.0, None) / 3.6
        return np.round(temp_c + (0.33 * vapor_pressure) - (0.70 * wind_ms) - 4.00, 2)

    def compute_dew_point(self) -> np.ndarray:
        return self.calc_dew_point_array(self.suhu_c, self.kelembapan_pct)

    def compute_apparent_temperature(self) -> np.ndarray:
        return self.calc_apparent_temp_array(
            self.suhu_c, self.kelembapan_pct, self.angin_kmh
        )

    def classify_comfort(self, apparent_temp: np.ndarray) -> np.ndarray:
        conditions = [
            apparent_temp < 27.0,
            (apparent_temp >= 27.0) & (apparent_temp < 32.0),
            (apparent_temp >= 32.0) & (apparent_temp < 37.0),
            apparent_temp >= 37.0,
        ]
        labels = ["Nyaman", "Waspada Gerah", "Panas / Lelah", "Bahaya Heat Stress"]
        return np.select(conditions, labels, default="Nyaman")

    def analyze_temp_humidity_correlation(self) -> dict:
        if len(self.suhu_c) < 3 or np.std(self.suhu_c) == 0 or np.std(self.kelembapan_pct) == 0:
            return {
                "pearson_r": 0.0,
                "p_value": 1.0,
                "slope": 0.0,
                "intercept": float(np.mean(self.kelembapan_pct)),
                "r_squared": 0.0,
                "interpretasi": "Data terlalu konstan untuk uji korelasi.",
            }

        r_val, p_val = pearsonr(self.suhu_c, self.kelembapan_pct)
        reg = linregress(self.suhu_c, self.kelembapan_pct)

        if r_val <= -0.7:
            interp = "Korelasi negatif kuat (suhu naik, kelembapan turun signifikan)"
        elif r_val <= -0.4:
            interp = "Korelasi negatif sedang"
        elif r_val >= 0.4:
            interp = "Korelasi positif"
        else:
            interp = "Korelasi lemah"

        return {
            "pearson_r": round(float(r_val), 4),
            "p_value": round(float(p_val), 6),
            "slope": round(float(reg.slope), 4),
            "intercept": round(float(reg.intercept), 4),
            "r_squared": round(float(reg.rvalue ** 2), 4),
            "interpretasi": interp,
        }


class SolarUVAnalyzer(BaseWeatherModel):
    """Child Class untuk estimasi posisi matahari, Indeks UV, dan paparan UV."""

    MERIDIAN_WIB = 105.0
    CLEAR_SKY_UV_MAX = 12.0

    @classmethod
    def estimate_uv_for_timestamps(
        cls, datetimes_list: list[datetime], lat: float, lon: float, cloud_pct: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lat_rad = np.radians(lat)
        elevations = []

        for dt in datetimes_list:
            day_of_year = dt.timetuple().tm_yday
            b_angle = 2.0 * np.pi * (day_of_year - 81) / 365.0
            declination = np.radians(23.44) * np.sin(b_angle)
            eot = 9.87 * np.sin(2 * b_angle) - 7.53 * np.cos(b_angle) - 1.5 * np.sin(b_angle)
            time_correction_min = 4.0 * (lon - cls.MERIDIAN_WIB) + eot

            local_hour = dt.hour + (dt.minute / 60.0) + (dt.second / 3600.0)
            solar_time = local_hour + (time_correction_min / 60.0)
            hour_angle = np.radians(15.0 * (solar_time - 12.0))

            sin_alpha = (
                np.sin(lat_rad) * np.sin(declination)
                + np.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle)
            )
            elevations.append(np.degrees(np.arcsin(np.clip(sin_alpha, -1.0, 1.0))))

        elev_arr = np.round(np.array(elevations, dtype=float), 2)
        sin_a = np.clip(np.sin(np.radians(elev_arr)), 0.0, 1.0)
        uv_clear = np.where(sin_a > 0.0, cls.CLEAR_SKY_UV_MAX * (sin_a ** 1.25), 0.0)
        cloud_factor = 1.0 - 0.75 * ((np.clip(cloud_pct, 0.0, 100.0) / 100.0) ** 3.4)
        uv_est = np.clip(uv_clear * cloud_factor, 0.0, 15.0)
        return elev_arr, np.round(uv_clear, 2), np.round(uv_est, 2)

    def compute_uv_index(self) -> dict:
        elev_deg, uv_clear, uv_est = self.estimate_uv_for_timestamps(
            self.datetimes, self.lat, self.lon, self.tutupan_awan_pct
        )
        uv_category = self.classify_uv(uv_est)
        uv_exposure_dose = float(trapezoid(uv_est, self.hours))

        return {
            "solar_elevation_deg": elev_deg,
            "uv_clear_sky": uv_clear,
            "uv_estimated": uv_est,
            "uv_category": uv_category,
            "uv_exposure_dose": round(uv_exposure_dose, 2),
        }

    @staticmethod
    def classify_uv(uv_values: np.ndarray) -> np.ndarray:
        conditions = [
            uv_values < 3.0,
            (uv_values >= 3.0) & (uv_values < 6.0),
            (uv_values >= 6.0) & (uv_values < 8.0),
            (uv_values >= 8.0) & (uv_values < 11.0),
            uv_values >= 11.0,
        ]
        labels = ["Rendah", "Sedang", "Tinggi", "Sangat Tinggi", "Ekstrem"]
        return np.select(conditions, labels, default="Rendah")


class PrecipitationAnalyzer(BaseWeatherModel):
    """
    Child Class khusus musim hujan: menganalisis intensitas curah hujan (mm),
    probabilitas hujan (%), serta total akumulasi volume hujan.
    """

    @staticmethod
    def classify_rain_intensity(tp_mm: np.ndarray, weather_codes: np.ndarray) -> np.ndarray:
        """Klasifikasi intensitas hujan berbasis curah hujan (mm) & kode cuaca BMKG."""
        is_thunder = np.isin(weather_codes, [95, 97])
        is_rain_code = weather_codes >= 60

        conditions = [
            is_thunder,
            tp_mm > 20.0,
            (tp_mm > 10.0) & (tp_mm <= 20.0),
            (tp_mm > 5.0) & (tp_mm <= 10.0),
            (tp_mm > 0.0) | is_rain_code,
        ]
        labels = [
            "Badai Petir",
            "Hujan Sangat Lebat",
            "Hujan Lebat",
            "Hujan Sedang",
            "Hujan Ringan",
        ]
        return np.select(conditions, labels, default="Tidak Hujan")

    @staticmethod
    def estimate_rain_probability(
        tp_mm: np.ndarray,
        weather_codes: np.ndarray,
        cloud_pct: np.ndarray,
        rh_pct: np.ndarray,
    ) -> np.ndarray:
        """Mengestimasi peluang hujan (0-100%) dari kombinasi tp, kode cuaca, awan, dan RH."""
        base_prob = (0.45 * cloud_pct) + (0.35 * np.maximum(0.0, rh_pct - 55.0) * 2.0)
        base_prob = np.clip(base_prob, 5.0, 65.0)

        # Jika BMKG sudah memprediksi kode hujan atau tp > 0, naikkan probabilitas secara proporsional
        rain_boost = np.where(
            np.isin(weather_codes, [95, 97]),
            95.0,
            np.where(
                (tp_mm >= 5.0) | np.isin(weather_codes, [61, 63]),
                90.0,
                np.where((tp_mm > 0.0) | (weather_codes >= 60), 78.0, base_prob),
            ),
        )
        return np.round(np.clip(rain_boost, 5.0, 99.0), 0)

    def analyze_precipitation(self) -> dict:
        intensity = self.classify_rain_intensity(self.curah_hujan_mm, self.weather_code)
        prob_pct = self.estimate_rain_probability(
            self.curah_hujan_mm, self.weather_code, self.tutupan_awan_pct, self.kelembapan_pct
        )
        # Curah hujan BMKG merupakan akumulasi per blok 3 jam -> konversi ke laju mm/jam lalu integrasi
        rain_rate_mmh = self.curah_hujan_mm / 3.0
        total_rain_mm = float(trapezoid(rain_rate_mmh, self.hours))

        return {
            "curah_hujan_mm": np.round(self.curah_hujan_mm, 2),
            "intensitas_hujan": intensity,
            "probabilitas_hujan_pct": prob_pct,
            "total_akumulasi_mm": round(total_rain_mm, 2),
        }


class ForecastInterpolator(BaseWeatherModel):
    """Child Class untuk rekonstruksi kurva kontinu (Cubic Spline) dan prakiraan per 1 jam."""

    def interpolate_series(self, values: np.ndarray, step_hours: float = 0.25) -> dict:
        t_min, t_max = float(self.hours[0]), float(self.hours[-1])
        t_dense = np.arange(t_min, t_max + (step_hours / 2.0), step_hours)
        t_dense = np.clip(t_dense, t_min, t_max)

        if len(self.hours) >= 3:
            spline = CubicSpline(self.hours, values, bc_type="natural")
            y_dense = spline(t_dense)
        else:
            spline = None
            y_dense = np.interp(t_dense, self.hours, values)

        dense_datetimes = [
            self.start_time + timedelta(hours=float(h)) for h in t_dense
        ]

        return {
            "spline": spline,
            "hours_dense": t_dense,
            "datetimes_dense": dense_datetimes,
            "values_dense": y_dense,
        }

    def find_exact_peak(self, values: np.ndarray) -> dict:
        interp = self.interpolate_series(values, step_hours=0.25)
        spline = interp["spline"]
        t_dense = interp["hours_dense"]
        y_dense = interp["values_dense"]

        idx_max = int(np.argmax(y_dense))
        t_candidate = float(t_dense[idx_max])

        if spline is not None:
            lower = max(float(self.hours[0]), t_candidate - 3.0)
            upper = min(float(self.hours[-1]), t_candidate + 3.0)
            result = minimize_scalar(
                lambda x: -float(spline(x)),
                bounds=(lower, upper),
                method="bounded",
            )
            peak_hour = float(result.x)
            peak_value = float(-result.fun)
        else:
            peak_hour = t_candidate
            peak_value = float(y_dense[idx_max])

        peak_dt = self.start_time + timedelta(hours=peak_hour)
        return {
            "peak_hour_offset": round(peak_hour, 2),
            "peak_datetime": peak_dt,
            "peak_value": round(peak_value, 2),
        }

    def compute_cooling_degree_hours(self, base_temp_c: float = 26.0) -> float:
        interp = self.interpolate_series(self.suhu_c, step_hours=0.25)
        excess_heat = np.maximum(0.0, interp["values_dense"] - base_temp_c)
        cdh = float(trapezoid(excess_heat, interp["hours_dense"]))
        return round(cdh, 2)

    def build_hourly_forecast_df(self) -> pd.DataFrame:
        """
        Membangun tabel prakiraan cuaca PER 1 JAM (06:00, 07:00, 08:00, ...)
        menggunakan interpolasi Cubic Spline untuk parameter kontinu & pemetaan blok cuaca BMKG.
        """
        t_min, t_max = float(self.hours[0]), float(self.hours[-1])
        hours_1h = np.arange(t_min, t_max + 0.01, 1.0)
        dt_1h = [self.start_time + timedelta(hours=float(h)) for h in hours_1h]

        suhu_1h = np.round(self.interpolate_series(self.suhu_c, 1.0)["values_dense"], 1)
        rh_1h = np.round(
            np.clip(self.interpolate_series(self.kelembapan_pct, 1.0)["values_dense"], 1.0, 100.0),
            0,
        )
        angin_1h = np.round(
            np.clip(self.interpolate_series(self.angin_kmh, 1.0)["values_dense"], 0.0, None),
            1,
        )
        awan_1h = np.round(
            np.clip(self.interpolate_series(self.tutupan_awan_pct, 1.0)["values_dense"], 0.0, 100.0),
            0,
        )

        # Pemetaan kondisi cuaca & curah hujan dari blok 3 jam terdekat ke setiap jam
        idx_block = np.searchsorted(self.hours, hours_1h, side="right") - 1
        idx_block = np.clip(idx_block, 0, len(self.hours) - 1)

        # Curah hujan per jam (mm/jam) diestimasi dari blok 3 jam dibagi 3
        tp_1h = np.round(self.curah_hujan_mm[idx_block] / 3.0, 2)
        code_1h = self.weather_code[idx_block]
        desc_1h = [self.deskripsi_cuaca[i] for i in idx_block]

        dew_1h = ThermalAnalyzer.calc_dew_point_array(suhu_1h, rh_1h)
        app_1h = ThermalAnalyzer.calc_apparent_temp_array(suhu_1h, rh_1h, angin_1h)
        _, _, uv_1h = SolarUVAnalyzer.estimate_uv_for_timestamps(
            dt_1h, self.lat, self.lon, awan_1h
        )
        rain_int_1h = PrecipitationAnalyzer.classify_rain_intensity(
            self.curah_hujan_mm[idx_block], code_1h
        )
        rain_prob_1h = PrecipitationAnalyzer.estimate_rain_probability(
            self.curah_hujan_mm[idx_block], code_1h, awan_1h, rh_1h
        )

        # Tentukan ikon visual cuaca tiap jam (memperhatikan siang/malam + kondisi hujan/awan)
        icons = []
        for dt, code, tp_val, awan_val in zip(dt_1h, code_1h, tp_1h, awan_1h):
            is_night = (dt.hour < 6) or (dt.hour >= 18)
            if code in (95, 97):
                icons.append("thunder")
            elif tp_val >= 1.5 or code in (61, 63):
                icons.append("heavy_rain")
            elif tp_val > 0.0 or code >= 60:
                icons.append("light_rain")
            elif awan_val >= 75 or code in (3, 4, 45):
                icons.append("cloudy")
            elif awan_val >= 30 or code in (1, 2):
                icons.append("partly_cloudy_night" if is_night else "partly_cloudy")
            else:
                icons.append("clear_night" if is_night else "clear_day")

        base_date = dt_1h[0].date()
        day_labels = []
        for dt in dt_1h:
            diff_days = (dt.date() - base_date).days
            if diff_days == 0:
                day_labels.append("Hari Ini")
            elif diff_days == 1:
                day_labels.append("Besok")
            elif diff_days == 2:
                day_labels.append("Lusa")
            else:
                day_labels.append(dt.strftime("%d %b"))

        return pd.DataFrame({
            "datetime": dt_1h,
            "Hari": day_labels,
            "Jam": [dt.strftime("%H:%M") for dt in dt_1h],
            "icon_key": icons,
            "Cuaca": desc_1h,
            "Suhu (°C)": suhu_1h,
            "Terasa (°C)": app_1h,
            "Titik Embun (°C)": dew_1h,
            "RH (%)": rh_1h,
            "Curah Hujan (mm/j)": tp_1h,
            "Peluang Hujan (%)": rain_prob_1h,
            "Intensitas Hujan": rain_int_1h,
            "Angin (km/j)": angin_1h,
            "Awan (%)": awan_1h,
            "Est. UV": uv_1h,
        })


class WeatherAdvisor:
    """
    Class OOP untuk menghasilkan catatan cerdas (smart weather notes)
    berdasarkan hasil analisis prakiraan per jam.
    """

    def __init__(self, location_label: str, hourly_df: pd.DataFrame):
        self.label = location_label
        self.df = hourly_df

    def generate_notes(self) -> list[dict]:
        """Menghasilkan daftar pesan peringatan & rekomendasi kontekstual."""
        notes = []

        # 1. Peringatan Payung / Hujan & Badai (Hari Ini & Besok)
        for hari in ["Hari Ini", "Besok"]:
            df_day = self.df[self.df["Hari"] == hari]
            if df_day.empty:
                continue

            rain_rows = df_day[
                (df_day["Curah Hujan (mm/j)"] > 0.0)
                | (df_day["Intensitas Hujan"] != "Tidak Hujan")
            ]
            if not rain_rows.empty:
                jam_mulai = rain_rows["Jam"].iloc[0]
                jam_selesai = rain_rows["Jam"].iloc[-1]
                has_thunder = (rain_rows["icon_key"] == "thunder").any()
                max_rate = float(rain_rows["Curah Hujan (mm/j)"].max())
                dominant_type = (
                    "Badai Petir"
                    if has_thunder
                    else str(rain_rows["Intensitas Hujan"].mode().iloc[0])
                )

                if hari == "Hari Ini":
                    notes.append({
                        "level": "warning",
                        "icon": "⛈️" if has_thunder else "☔",
                        "title": "Bawalah Payung / Jas Hujan Hari Ini!",
                        "message": (
                            f"Diprakirakan terjadi **{dominant_type}** mulai pukul **{jam_mulai} WIB** "
                            f"hingga pukul **{jam_selesai} WIB** (intensitas puncak {max_rate:.1f} mm/jam)."
                        ),
                    })
                else:
                    notes.append({
                        "level": "warning",
                        "icon": "🌦️",
                        "title": "Siapkan Payung untuk Besok",
                        "message": (
                            f"Besok berpotensi **{dominant_type}** pada pukul **{jam_mulai} – {jam_selesai} WIB** "
                            f"(intensitas hingga {max_rate:.1f} mm/jam)."
                        ),
                    })
                break  # Prioritaskan peringatan hujan terdekat agar ringkas
        else:
            notes.append({
                "level": "success",
                "icon": "🌂",
                "title": "Aman Tanpa Hujan Signifikan",
                "message": "Tidak terdeteksi curah hujan berarti dalam 48 jam ke depan, namun tetap pantau perubahan awan sore hari.",
            })

        # 2. Perbandingan Suhu Terasa vs Suhu Aktual Besok (atau Hari Ini)
        target_day = "Besok" if not self.df[self.df["Hari"] == "Besok"].empty else "Hari Ini"
        df_target = self.df[self.df["Hari"] == target_day]
        if not df_target.empty:
            idx_max_app = df_target["Terasa (°C)"].idxmax()
            row_peak = df_target.loc[idx_max_app]
            selisih = row_peak["Terasa (°C)"] - row_peak["Suhu (°C)"]

            if selisih >= 1.5:
                notes.append({
                    "level": "warning" if row_peak["Terasa (°C)"] >= 35.0 else "info",
                    "icon": "🌡️",
                    "title": f"Efek Gerah ({target_day} Pukul {row_peak['Jam']} WIB)",
                    "message": (
                        f"Suhu {target_day.lower()} **terasa seperti {row_peak['Terasa (°C)']:.1f}°C** "
                        f"padahal suhu aktualnya **{row_peak['Suhu (°C)']:.1f}°C** "
                        f"(lebih gerah +{selisih:.1f}°C karena kelembapan {row_peak['RH (%)']:.0f}%)."
                    ),
                })

        # 3. Jendela Sinar Matahari Optimal (Jangan Lewatkan Matahari)
        daylight = self.df[
            (self.df["datetime"].dt.hour >= 7)
            & (self.df["datetime"].dt.hour <= 16)
            & (self.df["Awan (%)"] <= 65)
            & (self.df["Curah Hujan (mm/j)"] == 0.0)
        ]
        if not daylight.empty:
            first_day = daylight["Hari"].iloc[0]
            sunny_block = daylight[daylight["Hari"] == first_day]
            jam_awal = sunny_block["Jam"].iloc[0]
            jam_akhir = sunny_block["Jam"].iloc[-1]
            uv_avg = float(sunny_block["Est. UV"].mean())
            notes.append({
                "level": "info",
                "icon": "☀️",
                "title": f"Jangan Lewatkan Sinar Matahari ({first_day})",
                "message": (
                    f"Cuaca cerah hingga cerah berawan diprediksi pada pukul **{jam_awal} – {jam_akhir} WIB** "
                    f"(rata-rata Indeks UV **{uv_avg:.1f}**). Waktu ideal untuk aktivitas luar ruangan atau menjemur."
                ),
            })

        # 4. Catatan Tambahan: Kelembapan Tinggi / Potensi Kabut & Angin Kencang
        dew_spread = self.df["Suhu (°C)"] - self.df["Titik Embun (°C)"]
        humid_hours = self.df[dew_spread <= 2.0]
        max_wind_row = self.df.loc[self.df["Angin (km/j)"].idxmax()]

        extra_parts = []
        if not humid_hours.empty:
            h_sample = humid_hours.iloc[0]
            extra_parts.append(
                f"udara sangat lembap mendekati titik jenuh (selisih suhu & titik embun ≤ 2°C sekitar "
                f"**{h_sample['Hari']} pukul {h_sample['Jam']} WIB**, berpotensi embun/kabut tipis)"
            )
        if float(max_wind_row["Angin (km/j)"]) >= 18.0:
            extra_parts.append(
                f"angin cukup kencang mencapai **{max_wind_row['Angin (km/j)']:.1f} km/jam** "
                f"pada **{max_wind_row['Hari']} pukul {max_wind_row['Jam']} WIB**"
            )

        if extra_parts:
            notes.append({
                "level": "info",
                "icon": "💨",
                "title": "Catatan Kondisi Mikro Atmosfer",
                "message": "Perhatikan bahwa " + " serta ".join(extra_parts) + ".",
            })

        return notes
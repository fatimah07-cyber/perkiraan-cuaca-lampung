import json
import os
import time
import requests


class BMKGClient:
    """Client OOP untuk mengambil data prakiraan cuaca 8 titik di Lampung dari API BMKG."""

    BASE_URL = "https://api.bmkg.go.id/publik/prakiraan-cuaca"

    # Daftar 8 titik tetap: 4 Lampung Selatan + 4 Bandar Lampung (sekitar ITERA)
    LOKASI_LAMPUNG = {
        "Area ITERA (Way Huwi)": {
            "adm4": "18.01.13.2001",
            "wilayah": "Lampung Selatan",
        },
        "Kalianda": {
            "adm4": "18.01.06.1007",
            "wilayah": "Lampung Selatan",
        },
        "Natar (Pemanggilan)": {
            "adm4": "18.01.04.2003",
            "wilayah": "Lampung Selatan",
        },
        "Bakauheni": {
            "adm4": "18.01.21.2004",
            "wilayah": "Lampung Selatan",
        },
        "Korpri Raya (Sukarame)": {
            "adm4": "18.71.02.1009",
            "wilayah": "Bandar Lampung",
        },
        "Tanjung Senang": {
            "adm4": "18.71.11.1001",
            "wilayah": "Bandar Lampung",
        },
        "Perumnas Way Halim": {
            "adm4": "18.71.15.1001",
            "wilayah": "Bandar Lampung",
        },
        "Kedaton": {
            "adm4": "18.71.01.1003",
            "wilayah": "Bandar Lampung",
        },
    }

    def __init__(self, cache_path: str = "data/sample_bmkg.json", timeout: int = 10):
        self.cache_path = cache_path
        self.timeout = timeout

    def fetch_single_location(self, nama_titik: str) -> dict:
        """Mengambil data cuaca untuk 1 titik berdasarkan nama pada LOKASI_LAMPUNG."""
        if nama_titik not in self.LOKASI_LAMPUNG:
            raise ValueError(f"Lokasi '{nama_titik}' tidak terdaftar.")

        adm4 = self.LOKASI_LAMPUNG[nama_titik]["adm4"]
        url = f"{self.BASE_URL}?adm4={adm4}"

        try:
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
            raw_json = response.json()
            return self._parse_bmkg_json(nama_titik, raw_json)
        except Exception as err:
            fallback = self._load_fallback()
            if nama_titik in fallback:
                print(f"[INFO] Menggunakan data offline untuk {nama_titik} ({err})")
                return fallback[nama_titik]
            raise RuntimeError(f"Gagal mengambil data {nama_titik}: {err}")

    def fetch_all_locations(self, save_backup: bool = True) -> dict:
        """Mengambil data seluruh 8 titik sekaligus dan menyimpannya sebagai cadangan."""
        semua_data = {}
        for nama_titik in self.LOKASI_LAMPUNG:
            semua_data[nama_titik] = self.fetch_single_location(nama_titik)
            time.sleep(0.3)

        if save_backup:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as file:
                json.dump(semua_data, file, indent=2, ensure_ascii=False)

        return semua_data

    def _parse_bmkg_json(self, nama_titik: str, raw_json: dict) -> dict:
        """Merapikan struktur JSON bersarang BMKG termasuk curah hujan (tp) dan kode cuaca."""
        lokasi_info = raw_json.get("lokasi", {})
        daftar_hari = raw_json.get("data", [{}])[0].get("cuaca", [])

        records = []
        for blok_hari in daftar_hari:
            for item in blok_hari:
                records.append({
                    "local_datetime": item.get("local_datetime"),
                    "suhu_c": float(item.get("t") or 0.0),
                    "kelembapan_pct": float(item.get("hu") or 0.0),
                    "kecepatan_angin_kmh": float(item.get("ws") or 0.0),
                    "arah_angin": item.get("wd", "-"),
                    "arah_angin_deg": float(item.get("wd_deg") or 0.0),
                    "tutupan_awan_pct": float(item.get("tcc") or 0.0),
                    "curah_hujan_mm": float(item.get("tp") or 0.0),
                    "weather_code": int(item.get("weather") or 3),
                    "jarak_pandang": item.get("vs_text", "-"),
                    "deskripsi_cuaca": item.get("weather_desc", "-"),
                    "image_url": str(item.get("image", "")).replace(" ", "%20"),
                })

        return {
            "label": nama_titik,
            "wilayah": self.LOKASI_LAMPUNG[nama_titik]["wilayah"],
            "adm4": self.LOKASI_LAMPUNG[nama_titik]["adm4"],
            "desa": lokasi_info.get("desa", nama_titik),
            "kecamatan": lokasi_info.get("kecamatan", "-"),
            "kotkab": lokasi_info.get("kotkab", "-"),
            "lat": float(lokasi_info.get("lat") or -5.358),
            "lon": float(lokasi_info.get("lon") or 105.314),
            "records": records,
        }

    def _load_fallback(self) -> dict:
        """Membaca data cadangan lokal jika server BMKG tidak merespons."""
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r", encoding="utf-8") as file:
                return json.load(file)
        return {}
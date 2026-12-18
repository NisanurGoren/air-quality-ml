"""Hava Kalitesi (PM2.5) Tahmin ve Model Karşılaştırma Arayüzü (Streamlit)."""

from pathlib import Path
import sys
if str(Path(__file__).resolve().parent / "src") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(
    page_title="Hava Kalitesi (PM2.5) Tahmin Sistemi",
    page_icon="🌫️",
    layout="wide",
)

# --- Sabitler (v5 Sözleşmesi) ---
STATIONS = [
    "Aotizhongxin", "Changping", "Dingling", "Dongsi",
    "Guanyuan", "Gucheng", "Huairou", "Nongzhanguan",
    "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
]

WIND_DIRS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

WIND_DIR_DEG = {d: i * 22.5 for i, d in enumerate(WIND_DIRS)}


def pm25_to_category(val: float) -> tuple[int, str, str]:
    """PM2.5 (µg/m³) değerini hava kalitesi seviyesine ve renge dönüştürür."""
    if val <= 35.0:
        return 1, "İyi", "🟢"
    if val <= 75.0:
        return 2, "Orta", "🟡"
    if val <= 115.0:
        return 3, "Hassas Gruplar İçin Sağlıksız", "🟠"
    if val <= 150.0:
        return 4, "Sağlıksız", "🔴"
    if val <= 250.0:
        return 5, "Çok Sağlıksız", "🟣"
    return 6, "Tehlikeli", "🟤"


@st.cache_resource
def discover_models(root_dir: str = ".") -> dict[str, dict[str, Path]]:
    """Proje kökündeki tüm .joblib modellerini otomatik bulur."""
    root = Path(root_dir)
    found: dict[str, dict[str, Path]] = {"S1": {}, "S2": {}}

    patterns = {
        "XGBoost": ("*xgboost*S1*/model.joblib", "*xgboost*S2*/model.joblib"),
        "Random Forest": ("*random_forest*S1*/pipeline.joblib", "*random_forest*S2*/pipeline.joblib"),
        "Linear Regression": ("*lr_s1_model.joblib", "*lr_s2_model.joblib"),
        "Gradient Boosting": ("*gradient_boosting*S1*/*.joblib", "*gradient_boosting*S2*/*.joblib"),
    }

    for model_name, (p_s1, p_s2) in patterns.items():
        m1 = list(root.rglob(p_s1))
        m2 = list(root.rglob(p_s2))
        if m1:
            found["S1"][model_name] = m1[0]
        if m2:
            found["S2"][model_name] = m2[0]

    return found


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


def build_s1_row(
    station: str, wd: str, month: int, hour: int, dayofweek: int,
    pm10: float, so2: float, no2: float, co: float, o3: float,
    temp: float, pres: float, dewp: float, rain: float, wspm: float,
) -> pd.DataFrame:
    """Kullanıcı girdilerinden v5 S1 özellik vektörünü oluşturur."""
    is_weekend = 1 if dayofweek >= 5 else 0
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)
    month_sin = np.sin(2 * np.pi * month / 12.0)
    month_cos = np.cos(2 * np.pi * month / 12.0)

    temp_dewp_diff = temp - dewp
    # Magnus formülü ile bağıl nem (RH)
    rh = 100.0 * np.exp((17.625 * dewp) / (243.04 + dewp)) / np.exp((17.625 * temp) / (243.04 + temp))
    rh = float(np.clip(rh, 0.0, 100.0))

    rad = np.deg2rad(WIND_DIR_DEG.get(wd, 0.0))
    wind_u = -wspm * np.sin(rad)
    wind_v = -wspm * np.cos(rad)

    row = {
        "station": station,
        "wd": wd,
        "PM10": pm10, "SO2": so2, "NO2": no2, "CO": co, "O3": o3,
        "TEMP": temp, "PRES": pres, "DEWP": dewp, "RAIN": rain, "WSPM": wspm,
        "PM10_missing": 0, "SO2_missing": 0, "NO2_missing": 0, "CO_missing": 0, "O3_missing": 0,
        "TEMP_missing": 0, "PRES_missing": 0, "DEWP_missing": 0, "RAIN_missing": 0, "WSPM_missing": 0,
        "month": month, "hour": hour, "dayofweek": dayofweek, "is_weekend": is_weekend,
        "hour_sin": hour_sin, "hour_cos": hour_cos,
        "month_sin": month_sin, "month_cos": month_cos,
        "TEMP_DEWP_DIFF": temp_dewp_diff, "RH": rh,
        "wd_missing": 0, "wind_u": wind_u, "wind_v": wind_v,
    }
    return pd.DataFrame([row])


# --- Arayüz Başlığı ---
st.title("🌫️ Hava Kalitesi (PM2.5) Tahmin Arayüzü")
st.caption("v5 S1/S2 Ortak Sözleşmesi | XGBoost • Random Forest • Linear Regression • Gradient Boosting")

models = discover_models(".")

# --- Sol Menü (Sidebar) ---
with st.sidebar:
    st.header("⚙️ Model Ayarları")
    scenario = st.radio("Senaryo Seçimi", ["S1", "S2"], horizontal=True)
    available = list(models[scenario].keys())

    if not available:
        st.warning(
            f"{scenario} için model dosyası (.joblib) bulunamadı. "
            "Model ZIP paketlerini proje köküne çıkarıp sayfayı yenileyin."
        )
        selected_model_name = None
    else:
        selected_model_name = st.selectbox("Tahmin Modeli", available)
        st.success(f"Aktif Model: **{selected_model_name}**")
        st.caption(f"Dosya: `{models[scenario][selected_model_name]}`")

    st.divider()
    st.subheader("📦 Algılanan Modeller")
    for sc in ("S1", "S2"):
        names = ", ".join(models[sc].keys()) if models[sc] else "Yok"
        st.write(f"**{sc}:** {names}")

# --- Ana Sekmeler ---
tab1, tab2 = st.tabs(["🔎 Tekil Tahmin (S1)", "📂 Toplu Tahmin (CSV / Parquet)"])

with tab1:
    st.subheader("Saatlik Meteoroloji ve Kirletici Girdileri (S1)")
    if scenario != "S1":
        st.info("Tekil form girişi S1 (anlık ölçüm) senaryosu içindir. S2 (geçmiş saatlik lag özellikleri) için 'Toplu Tahmin' sekmesini kullanın.")

    c1, c2, c3 = st.columns(3)
    with c1:
        station = st.selectbox("İstasyon", STATIONS)
        wd = st.selectbox("Rüzgâr Yönü (wd)", WIND_DIRS)
        month = st.slider("Ay", 1, 12, 6)
        hour = st.slider("Saat", 0, 23, 12)
        dayofweek = st.slider("Haftanın Günü (0=Pzt, 6=Paz)", 0, 6, 2)
    with c2:
        pm10 = st.number_input("PM10 (µg/m³)", 0.0, 1000.0, 80.0)
        so2 = st.number_input("SO2 (µg/m³)", 0.0, 500.0, 12.0)
        no2 = st.number_input("NO2 (µg/m³)", 0.0, 500.0, 45.0)
        co = st.number_input("CO (µg/m³)", 0.0, 10000.0, 1000.0)
        o3 = st.number_input("O3 (µg/m³)", 0.0, 500.0, 60.0)
    with c3:
        temp = st.number_input("Sıcaklık - TEMP (°C)", -30.0, 50.0, 15.0)
        pres = st.number_input("Basınç - PRES (hPa)", 950.0, 1060.0, 1012.0)
        dewp = st.number_input("Çiy Noktası - DEWP (°C)", -40.0, 40.0, 5.0)
        rain = st.number_input("Yağış - RAIN (mm)", 0.0, 100.0, 0.0)
        wspm = st.number_input("Rüzgâr Hızı - WSPM (m/s)", 0.0, 30.0, 1.8)

    if st.button("🚀 PM2.5 Tahmin Et", type="primary", use_container_width=True):
        if not models["S1"]:
            st.error("Önce S1 model dosyalarını proje klasörüne yerleştirin.")
        else:
            df_in = build_s1_row(
                station, wd, month, hour, dayofweek,
                pm10, so2, no2, co, o3, temp, pres, dewp, rain, wspm,
            )
            m_name = selected_model_name if (scenario == "S1" and selected_model_name) else list(models["S1"].keys())[0]
            model = load_model(models["S1"][m_name])

            # Modelin beklediği sütun sırasına hizala (varsa)
            if hasattr(model, "feature_names_in_"):
                df_in = df_in[list(model.feature_names_in_)]

            raw_pred = float(model.predict(df_in)[0])
            clipped = max(0.0, raw_pred)
            level, label, icon = pm25_to_category(clipped)

            r1, r2, r3 = st.columns(3)
            r1.metric("Tahmini PM2.5", f"{clipped:.2f} µg/m³")
            r2.metric("Hava Kalitesi Seviyesi", f"{icon} Seviye {level}")
            r3.metric("Durum", label)

with tab2:
    st.subheader(f"Toplu Tahmin ({scenario})")
    uploaded = st.file_uploader("v5 formatında CSV veya Parquet dosyası yükleyin", type=["csv", "parquet"])

    if uploaded is not None:
        df_batch = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded)
        st.write(f"Yüklenen veri: **{len(df_batch):,} satır**, **{df_batch.shape[1]} sütun**")
        st.dataframe(df_batch.head(5), use_container_width=True)

        if st.button("📊 Toplu Tahmini Çalıştır", type="primary"):
            if not selected_model_name:
                st.error(f"{scenario} için yüklü model bulunamadı.")
            else:
                model = load_model(models[scenario][selected_model_name])
                X_in = df_batch[list(model.feature_names_in_)] if hasattr(model, "feature_names_in_") else df_batch
                preds = np.clip(model.predict(X_in), 0.0, None)

                out = df_batch.copy()
                out["pm25_pred"] = np.round(preds, 2)
                out["air_quality_level"] = [pm25_to_category(v)[0] for v in preds]
                out["air_quality_label"] = [pm25_to_category(v)[1] for v in preds]

                st.success(f"Tamamlandı! Ortalama Tahmini PM2.5: **{preds.mean():.2f} µg/m³**")
                st.dataframe(out[["pm25_pred", "air_quality_level", "air_quality_label"]].head(20), use_container_width=True)

                st.download_button(
                    "⬇️ Sonuçları CSV Olarak İndir",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{scenario.lower()}_{selected_model_name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )

"""Hava Kalitesi (PM2.5) Tahmin ve Model Karşılaştırma Arayüzü (Streamlit - Pro UI)."""
from pathlib import Path
import sys

if str(Path(__file__).resolve().parent / "src") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AirQuality AI | PM2.5 Tahmin Sistemi",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Özel SaaS Dark-Mode CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at top right, #111827 0%, #090D16 55%, #060911 100%);
        color: #F3F4F6;
    }
    section[data-testid="stSidebar"] {
        background-color: #0D1321;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0 0 6px 0;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.95rem;
        margin: 0 0 14px 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.25);
    }
    .pill-green {
        background: rgba(34, 197, 94, 0.12);
        color: #4ADE80;
        border-color: rgba(34, 197, 94, 0.25);
    }
    .pill-purple {
        background: rgba(168, 85, 247, 0.12);
        color: #C084FC;
        border-color: rgba(168, 85, 247, 0.25);
    }
    .kpi-card {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 18px 20px;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #CBD5E1;
        margin-top: 4px;
    }
    .gauge-wrap {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px 22px;
        margin-top: 14px;
        margin-bottom: 18px;
    }
    .gauge-track {
        position: relative;
        height: 14px;
        border-radius: 999px;
        background: linear-gradient(90deg,
            #22C55E 0%, #22C55E 12%,
            #EAB308 12%, #EAB308 26%,
            #F97316 26%, #F97316 40%,
            #EF4444 40%, #EF4444 55%,
            #A855F7 55%, #A855F7 82%,
            #881337 82%, #881337 100%);
        margin: 14px 0 8px 0;
    }
    .gauge-marker {
        position: absolute;
        top: -5px;
        width: 4px;
        height: 24px;
        background: #FFFFFF;
        border-radius: 4px;
        box-shadow: 0 0 10px rgba(255, 255, 255, 0.9);
        transform: translateX(-50%);
    }
    .gauge-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: #94A3B8;
    }
    .comp-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }
    .comp-name {
        width: 150px;
        font-size: 0.88rem;
        font-weight: 600;
        color: #E2E8F0;
    }
    .comp-bar-bg {
        flex: 1;
        height: 12px;
        background: rgba(255, 255, 255, 0.07);
        border-radius: 999px;
        overflow: hidden;
    }
    .comp-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .comp-val {
        width: 110px;
        text-align: right;
        font-size: 0.88rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.6);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2563EB 0%, #3B82F6 100%);
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.65rem 1.2rem;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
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

PRESETS = {
    "🌿 Temiz Bahar Günü": {
        "station": "Huairou", "wd": "NW", "month": 5, "hour": 14, "dayofweek": 6,
        "pm10": 28.0, "so2": 4.0, "no2": 16.0, "co": 400.0, "o3": 75.0,
        "temp": 21.0, "pres": 1015.0, "dewp": 6.0, "rain": 0.0, "wspm": 3.4,
    },
    "🌆 Yoğun Kış Akşamı": {
        "station": "Aotizhongxin", "wd": "S", "month": 12, "hour": 20, "dayofweek": 2,
        "pm10": 135.0, "so2": 32.0, "no2": 78.0, "co": 1800.0, "o3": 18.0,
        "temp": 2.0, "pres": 1022.0, "dewp": -4.0, "rain": 0.0, "wspm": 1.1,
    },
    "🚨 Yüksek Kirlilik Alarmı": {
        "station": "Wanshouxigong", "wd": "ESE", "month": 1, "hour": 22, "dayofweek": 4,
        "pm10": 280.0, "so2": 65.0, "no2": 115.0, "co": 3400.0, "o3": 12.0,
        "temp": -2.0, "pres": 1018.0, "dewp": -5.0, "rain": 0.0, "wspm": 0.6,
    },
}

for k, v in PRESETS["🌆 Yoğun Kış Akşamı"].items():
    if f"in_{k}" not in st.session_state:
        st.session_state[f"in_{k}"] = v


def apply_preset(name: str):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v


def pm25_to_category(val: float):
    if val <= 35.0:
        return 1, "İyi", "#22C55E", "Hava kalitesi tatmin edici; açık hava aktiviteleri için tamamen uygundur."
    if val <= 75.0:
        return 2, "Orta", "#EAB308", "Hava kalitesi kabul edilebilir düzeyde; aşırı hassas bireyler dikkatli olmalıdır."
    if val <= 115.0:
        return 3, "Hassas Gruplar İçin Sağlıksız", "#F97316", "Çocuklar, yaşlılar ve solunum rahatsızlığı olanlar dış mekan süresini azaltmalıdır."
    if val <= 150.0:
        return 4, "Sağlıksız", "#EF4444", "Herkes sağlık etkileri hissedebilir; uzun süreli açık hava eforundan kaçınılmalıdır."
    if val <= 250.0:
        return 5, "Çok Sağlıksız", "#A855F7", "Sağlık uyarısı: Açık hava aktiviteleri sınırlandırılmalı, koruyucu önlem alınmalıdır."
    return 6, "Tehlikeli", "#E11D48", "Acil durum seviyesi: Dış mekânda bulunmaktan kaçınılmalıdır."


@st.cache_resource
def discover_models(root_dir: str = "."):
    root = Path(root_dir)
    found = {"S1": {}, "S2": {}}
    patterns = {
        "XGBoost": ("*xgboost*S1*/model.joblib", "*xgboost*S2*/model.joblib"),
        "Random Forest": ("*random_forest*S1*/pipeline.joblib", "*random_forest*S2*/pipeline.joblib"),
        "Linear Regression": ("*lr_s1_model.joblib", "*lr_s2_model.joblib"),
        "Gradient Boosting": ("*gradient_boosting*S1*/*.joblib", "*gradient_boosting*S2*/*.joblib"),
    }
    for name, (p1, p2) in patterns.items():
        m1 = list(root.rglob(p1))
        m2 = list(root.rglob(p2))
        if m1:
            found["S1"][name] = m1[0]
        if m2:
            found["S2"][name] = m2[0]
    return found


@st.cache_resource
def load_model(path_str: str):
    return joblib.load(path_str)


def build_s1_row():
    station = st.session_state["in_station"]
    wd = st.session_state["in_wd"]
    month = int(st.session_state["in_month"])
    hour = int(st.session_state["in_hour"])
    dayofweek = int(st.session_state["in_dayofweek"])
    pm10 = float(st.session_state["in_pm10"])
    so2 = float(st.session_state["in_so2"])
    no2 = float(st.session_state["in_no2"])
    co = float(st.session_state["in_co"])
    o3 = float(st.session_state["in_o3"])
    temp = float(st.session_state["in_temp"])
    pres = float(st.session_state["in_pres"])
    dewp = float(st.session_state["in_dewp"])
    rain = float(st.session_state["in_rain"])
    wspm = float(st.session_state["in_wspm"])

    is_weekend = 1 if dayofweek >= 5 else 0
    rh = float(
        np.clip(
            100.0 * np.exp((17.625 * dewp) / (243.04 + dewp)) / np.exp((17.625 * temp) / (243.04 + temp)),
            0.0,
            100.0,
        )
    )
    rad = np.deg2rad(WIND_DIR_DEG.get(wd, 0.0))
    row = {
        "station": station, "wd": wd,
        "PM10": pm10, "SO2": so2, "NO2": no2, "CO": co, "O3": o3,
        "TEMP": temp, "PRES": pres, "DEWP": dewp, "RAIN": rain, "WSPM": wspm,
        "PM10_missing": 0, "SO2_missing": 0, "NO2_missing": 0, "CO_missing": 0, "O3_missing": 0,
        "TEMP_missing": 0, "PRES_missing": 0, "DEWP_missing": 0, "RAIN_missing": 0, "WSPM_missing": 0,
        "month": month, "hour": hour, "dayofweek": dayofweek, "is_weekend": is_weekend,
        "hour_sin": np.sin(2 * np.pi * hour / 24.0), "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "month_sin": np.sin(2 * np.pi * month / 12.0), "month_cos": np.cos(2 * np.pi * month / 12.0),
        "TEMP_DEWP_DIFF": temp - dewp, "RH": rh, "wd_missing": 0,
        "wind_u": -wspm * np.sin(rad), "wind_v": -wspm * np.cos(rad),
    }
    return pd.DataFrame([row])


def predict_with_model(model, df_in: pd.DataFrame) -> np.ndarray:
    X_in = df_in[list(model.feature_names_in_)] if hasattr(model, "feature_names_in_") else df_in
    return np.clip(model.predict(X_in), 0.0, None)


# --- Modelleri Keşfet ---
models = discover_models(".")
total_s1 = len(models["S1"])
total_s2 = len(models["S2"])

# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Model Kontrol Paneli")
    scenario = st.radio(
        "Çalışma Senaryosu",
        ["S1", "S2"],
        horizontal=True,
        help="S1: Anlık meteoroloji + kirleticiler | S2: Geçmiş saatlik (lag) özellikli seri",
    )
    available = list(models[scenario].keys())
    selected_model_name = st.selectbox("Aktif Tahmin Modeli", available) if available else None

    if selected_model_name:
        st.success(f"Aktif: **{selected_model_name}** ({scenario})")
        st.caption(f"Kaynak: `{models[scenario][selected_model_name]}`")
    else:
        st.warning(f"{scenario} senaryosu için model dosyası bulunamadı.")

    st.divider()
    st.markdown("#### 📦 Yüklü Model Durumu")
    for sc in ("S1", "S2"):
        names = list(models[sc].keys())
        if names:
            st.markdown(f"**{sc} ({len(names)} model):** " + ", ".join(names))
        else:
            st.markdown(f"**{sc}:** Henüz yüklenmedi")

    st.divider()
    st.caption("v5 Ortak Veri Sözleşmesi • PM2.5 Regresyon & 6 Seviyeli Hava Kalitesi Sınıflandırması")

# --- Hero Header ---
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">🌫️ AirQuality AI — PM2.5 Tahmin & Karşılaştırma Sistemi</div>
        <div class="hero-sub">Saatlik meteoroloji ve kirletici ölçümlerinden gerçek zamanlı PM2.5 kestirimi, hava kalitesi seviyesi analizi ve çoklu model karşılaştırması.</div>
        <div class="badge-row">
            <span class="pill">v5 S1/S2 Sözleşmesi</span>
            <span class="pill pill-green">S1: {total_s1} Model Hazır</span>
            <span class="pill pill-purple">S2: {total_s2} Model Hazır</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Ana Sekmeler ---
tab1, tab2 = st.tabs(["🔎 Tekil Tahmin & Model Karşılaştırma (S1)", "📂 Toplu Veri Tahmini (S1 / S2)"])

with tab1:
    st.markdown("#### ⚡ Hızlı Senaryo Örnekleri")
    p_cols = st.columns(len(PRESETS))
    for idx, preset_name in enumerate(PRESETS.keys()):
        p_cols[idx].button(
            preset_name,
            use_container_width=True,
            on_click=apply_preset,
            args=(preset_name,),
        )

    st.markdown("#### 🌡️ Saatlik Ölçüm Parametreleri")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("**Konum & Zaman**")
        st.selectbox("İstasyon", STATIONS, key="in_station")
        st.selectbox("Rüzgâr Yönü (wd)", WIND_DIRS, key="in_wd")
        st.slider("Ay", 1, 12, key="in_month")
        st.slider("Saat", 0, 23, key="in_hour")
        st.slider("Haftanın Günü (0=Pzt, 6=Paz)", 0, 6, key="in_dayofweek")
    with c2:
        st.markdown("**Kirletici Konsantrasyonları**")
        st.number_input("PM10 (µg/m³)", 0.0, 1000.0, step=5.0, key="in_pm10")
        st.number_input("SO2 (µg/m³)", 0.0, 500.0, step=2.0, key="in_so2")
        st.number_input("NO2 (µg/m³)", 0.0, 500.0, step=2.0, key="in_no2")
        st.number_input("CO (µg/m³)", 0.0, 10000.0, step=50.0, key="in_co")
        st.number_input("O3 (µg/m³)", 0.0, 500.0, step=2.0, key="in_o3")
    with c3:
        st.markdown("**Meteorolojik Göstergeler**")
        st.number_input("Sıcaklık - TEMP (°C)", -30.0, 50.0, step=1.0, key="in_temp")
        st.number_input("Basınç - PRES (hPa)", 950.0, 1060.0, step=1.0, key="in_pres")
        st.number_input("Çiy Noktası - DEWP (°C)", -40.0, 40.0, step=1.0, key="in_dewp")
        st.number_input("Yağış - RAIN (mm)", 0.0, 100.0, step=0.5, key="in_rain")
        st.number_input("Rüzgâr Hızı - WSPM (m/s)", 0.0, 30.0, step=0.2, key="in_wspm")

    st.write("")
    if st.button("🚀 PM2.5 Tahmin Et ve Tüm Modelleri Karşılaştır", type="primary", use_container_width=True):
        if not models["S1"]:
            st.error("S1 için yüklü model bulunamadı. Lütfen model klasörlerini proje köküne ekleyin.")
        else:
            df_in = build_s1_row()
            primary_name = (
                selected_model_name
                if (scenario == "S1" and selected_model_name in models["S1"])
                else list(models["S1"].keys())[0]
            )

            all_preds = {}
            for m_name, m_path in models["S1"].items():
                try:
                    mdl = load_model(str(m_path))
                    all_preds[m_name] = float(predict_with_model(mdl, df_in)[0])
                except Exception as exc:
                    st.warning(f"{m_name} çalıştırılamadı: {exc}")

            if primary_name in all_preds:
                val = all_preds[primary_name]
                level, label, color, advice = pm25_to_category(val)
                marker_pct = min(max(val / 300.0 * 100.0, 1.0), 99.0)

                k1, k2, k3 = st.columns(3)
                k1.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Tahmini PM2.5 ({primary_name})</div>
                        <div class="kpi-value" style="color:{color};">{val:.2f} <span style="font-size:1rem;color:#94A3B8;">µg/m³</span></div>
                        <div class="kpi-sub">Anlık S1 regresyon kestirimi</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                k2.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Hava Kalitesi Seviyesi</div>
                        <div class="kpi-value" style="color:{color};">Seviye {level}</div>
                        <div class="kpi-sub">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                avg_val = float(np.mean(list(all_preds.values())))
                k3.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Çoklu Model Ortalaması</div>
                        <div class="kpi-value">{avg_val:.2f} <span style="font-size:1rem;color:#94A3B8;">µg/m³</span></div>
                        <div class="kpi-sub">{len(all_preds)} aktif S1 modelinin ortalaması</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="gauge-wrap">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="font-weight:700;color:#F8FAFC;">Hava Kalitesi Ölçeği</span>
                            <span style="font-size:0.85rem;color:{color};font-weight:600;">{label}</span>
                        </div>
                        <div class="gauge-track">
                            <div class="gauge-marker" style="left:{marker_pct:.1f}%;"></div>
                        </div>
                        <div class="gauge-labels">
                            <span>0 (İyi)</span><span>35</span><span>75</span><span>115</span><span>150</span><span>250+ (Tehlikeli)</span>
                        </div>
                        <div style="margin-top:12px;font-size:0.88rem;color:#CBD5E1;">💡 <b>Öneri:</b> {advice}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if len(all_preds) > 1:
                    st.markdown("#### 📊 Modeller Arası Tahmin Karşılaştırması (S1)")
                    max_v = max(max(all_preds.values()), 1.0)
                    bars_html = '<div class="gauge-wrap" style="margin-top:6px;">'
                    for m_name, m_val in sorted(all_preds.items(), key=lambda x: x[1], reverse=True):
                        _, _, m_color, _ = pm25_to_category(m_val)
                        width_pct = min(max((m_val / max_v) * 100.0, 4.0), 100.0)
                        bars_html += f"""
                        <div class="comp-row">
                            <div class="comp-name">{m_name}</div>
                            <div class="comp-bar-bg">
                                <div class="comp-bar-fill" style="width:{width_pct:.1f}%;background:{m_color};"></div>
                            </div>
                            <div class="comp-val">{m_val:.2f} µg/m³</div>
                        </div>
                        """
                    bars_html += "</div>"
                    st.markdown(bars_html, unsafe_allow_html=True)

with tab2:
    st.markdown(f"#### 📂 Toplu Tahmin Akışı (Aktif Senaryo: **{scenario}**)")
    uploaded = st.file_uploader(
        "v5 sözleşmesine uygun CSV veya Parquet dosyası yükleyin (örn. S1_X_val_raw_pretransform.parquet)",
        type=["csv", "parquet"],
    )
    if uploaded is not None:
        df_batch = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded)
        st.info(f"Yüklenen veri seti: **{len(df_batch):,} satır** × **{df_batch.shape[1]} sütun**")
        st.dataframe(df_batch.head(5), use_container_width=True)

        if st.button("📊 Toplu Tahmini Çalıştır", type="primary"):
            if not selected_model_name:
                st.error(f"{scenario} senaryosu için aktif model bulunamadı.")
            else:
                model = load_model(str(models[scenario][selected_model_name]))
                preds = predict_with_model(model, df_batch)
                out = df_batch.copy()
                out["pm25_pred"] = np.round(preds, 2)
                cats = [pm25_to_category(v) for v in preds]
                out["air_quality_level"] = [c[0] for c in cats]
                out["air_quality_label"] = [c[1] for c in cats]

                dominant_label = out["air_quality_label"].mode()[0]
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Toplam Kayıt", f"{len(out):,}")
                b2.metric("Ortalama PM2.5", f"{preds.mean():.2f} µg/m³")
                b3.metric("Maksimum PM2.5", f"{preds.max():.2f} µg/m³")
                b4.metric("Baskın Seviye", dominant_label)

                st.dataframe(
                    out[["pm25_pred", "air_quality_level", "air_quality_label"]].head(25),
                    use_container_width=True,
                )
                st.download_button(
                    "⬇️ Tahmin Sonuçlarını CSV Olarak İndir",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{scenario.lower()}_{selected_model_name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

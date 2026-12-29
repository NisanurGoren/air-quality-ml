"""PM2.5 Hava Kalitesi Tahmin ve Çoklu Model Karşılaştırma Sistemi."""
import importlib
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    from air_quality.models.gradient_boosting.inference import GradientBoostingPredictor
    GB_INFERENCE_IMPORTED = True
except ImportError:
    GB_INFERENCE_IMPORTED = False

    class GradientBoostingPredictor:
        """Fallback sarmalayıcı (air_quality.models.gradient_boosting.inference bulunamazsa)."""

        def __init__(self, model_path: Path):
            self.model_path = Path(model_path)
            self.model = joblib.load(self.model_path)

        def predict(self, df_in: pd.DataFrame) -> np.ndarray:
            X_in = df_in[list(self.model.feature_names_in_)] if hasattr(self.model, "feature_names_in_") else df_in
            return np.clip(self.model.predict(X_in), 0.0, None)

st.set_page_config(
    page_title="PM2.5 Hava Kalitesi Tahmin Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
header[data-testid="stHeader"] { background: transparent; height: 1.8rem; }
.block-container { padding-top: 1rem !important; padding-bottom: 2.2rem !important; max-width: 1380px; }
.stApp {
    background-color: #EEF2F7;
    background-image:
        radial-gradient(at 0% 0%, rgba(37, 99, 235, 0.08) 0px, transparent 48%),
        radial-gradient(at 100% 0%, rgba(16, 185, 129, 0.07) 0px, transparent 45%),
        radial-gradient(rgba(15, 23, 42, 0.06) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 22px 22px;
}
section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(10px);
    border-right: 1px solid #E2E8F0;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
}
.app-header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 16px 24px; margin-bottom: 16px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}
.app-title { font-size: 1.3rem; font-weight: 800; color: #0F172A; letter-spacing: -0.025em; margin: 0; }
.app-sub { font-size: 0.84rem; color: #64748B; margin: 3px 0 0 0; }
.meta-pills { display: flex; gap: 8px; flex-wrap: wrap; }
.m-pill {
    padding: 5px 11px; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
    background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0;
}
.m-pill-ok { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
.stTabs [data-baseweb="tab-list"] {
    gap: 6px; background: transparent; border-bottom: 1px solid #E2E8F0; padding-bottom: 0; margin-bottom: 18px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important; border: none !important; border-radius: 8px 8px 0 0;
    padding: 9px 16px !important; font-weight: 600; font-size: 0.88rem; color: #64748B !important;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important; color: #2563EB !important;
    border-bottom: 2.5px solid #2563EB !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.ui-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}
.sec-title { font-size: 0.88rem; font-weight: 700; color: #0F172A; margin-bottom: 12px; }
.cat-badge {
    display: inline-block; padding: 5px 14px; border-radius: 999px;
    font-size: 0.8rem; font-weight: 700; margin-top: 2px; margin-bottom: 14px;
}
.kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }
.kpi-box {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px;
}
.kpi-lbl { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 700; }
.kpi-val { font-size: 1.42rem; font-weight: 800; color: #0F172A; margin-top: 2px; line-height: 1.2; }
.kpi-sub { font-size: 0.77rem; color: #475569; margin-top: 2px; }
.advice-box {
    padding: 11px 14px; border-radius: 10px; background: #F8FAFC;
    border-left: 3.5px solid #2563EB; font-size: 0.82rem; color: #334155;
}
.comp-row { display: flex; align-items: center; gap: 12px; margin-bottom: 11px; }
.comp-row:last-child { margin-bottom: 0; }
.comp-name { width: 138px; font-size: 0.84rem; font-weight: 600; color: #1E293B; }
.comp-track { flex: 1; height: 9px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }
.comp-fill { height: 100%; border-radius: 999px; }
.comp-val { width: 90px; text-align: right; font-size: 0.84rem; font-weight: 700; color: #0F172A; }
div.stButton > button[kind="secondary"] {
    background: #FFFFFF; color: #1E293B; border: 1px solid #CBD5E1; border-radius: 9px;
    font-weight: 600; font-size: 0.82rem; padding: 0.45rem 0.6rem;
}
div.stButton > button[kind="secondary"]:hover { background: #EFF6FF; border-color: #93C5FD; color: #1D4ED8; }
div.stButton > button[kind="primary"] {
    background: #2563EB; color: #FFFFFF; border: none; border-radius: 10px;
    font-weight: 700; font-size: 0.92rem; padding: 0.65rem 1.2rem;
}
div.stButton > button[kind="primary"]:hover { background: #1D4ED8; }
</style>""",
    unsafe_allow_html=True,
)

STATION_COORDS = {
    "Aotizhongxin": (39.982, 116.397),
    "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220),
    "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339),
    "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628),
    "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655),
    "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287),
    "Wanshouxigong": (39.878, 116.352),
}
STATIONS = list(STATION_COORDS.keys())
WIND_DIRS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]
WIND_DIR_DEG = {d: i * 22.5 for i, d in enumerate(WIND_DIRS)}

# Ortak protokol: 0-5 sınıf etiketleri, 9/35.4/55.4/125.4/225.4, shared_upper_inclusive
THRESHOLD_POLICY = "shared_upper_inclusive"
PM25_CLASSES = [
    (0, 9.0, "İyi", "#10B981", "#ECFDF5", "Hava kalitesi tatmin edici; açık hava aktiviteleri için uygundur."),
    (1, 35.4, "Orta", "#D97706", "#FFFBEB", "Kabul edilebilir düzeyde; aşırı hassas bireyler dikkatli olmalıdır."),
    (2, 55.4, "Hassas Gruplar İçin Sağlıksız", "#EA580C", "#FFF7ED", "Çocuklar, yaşlılar ve solunum rahatsızlığı olanlar dış mekan süresini azaltmalıdır."),
    (3, 125.4, "Sağlıksız", "#DC2626", "#FEF2F2", "Herkes sağlık etkileri hissedebilir; uzun süreli dış mekan eforundan kaçınılmalıdır."),
    (4, 225.4, "Çok Sağlıksız", "#9333EA", "#FAF5FF", "Sağlık uyarısı: Açık hava aktiviteleri sınırlandırılmalı, koruyucu önlem alınmalıdır."),
    (5, float("inf"), "Tehlikeli", "#BE123C", "#FFF1F2", "Acil durum seviyesi: Dış mekânda bulunmaktan kaçınılmalıdır."),
]

PRESETS = {
    "Temiz Hava": {
        "station": "Huairou", "wd": "NW", "month": 5, "hour": 14, "dayofweek": 6,
        "pm10": 28.0, "so2": 4.0, "no2": 16.0, "co": 400.0, "o3": 75.0,
        "temp": 21.0, "pres": 1015.0, "dewp": 6.0, "rain": 0.0, "wspm": 3.4,
    },
    "Kış Akşamı": {
        "station": "Aotizhongxin", "wd": "S", "month": 12, "hour": 20, "dayofweek": 2,
        "pm10": 135.0, "so2": 32.0, "no2": 78.0, "co": 1800.0, "o3": 18.0,
        "temp": 2.0, "pres": 1022.0, "dewp": -4.0, "rain": 0.0, "wspm": 1.1,
    },
    "Yüksek Kirlilik": {
        "station": "Wanshouxigong", "wd": "ESE", "month": 1, "hour": 22, "dayofweek": 4,
        "pm10": 280.0, "so2": 65.0, "no2": 115.0, "co": 3400.0, "o3": 12.0,
        "temp": -2.0, "pres": 1018.0, "dewp": -5.0, "rain": 0.0, "wspm": 0.6,
    },
}

for k, v in PRESETS["Kış Akşamı"].items():
    if f"in_{k}" not in st.session_state:
        st.session_state[f"in_{k}"] = v


def apply_preset(name: str):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v
    st.session_state["run_trigger"] = True


def pm25_to_category(val: float):
    for level, upper, label, color, bg, advice in PM25_CLASSES:
        if val <= upper:
            return level, label, color, bg, advice
    return PM25_CLASSES[-1][0], PM25_CLASSES[-1][2], PM25_CLASSES[-1][3], PM25_CLASSES[-1][4], PM25_CLASSES[-1][5]


def _load_external_inference_module():
    for mod_name in ("inference", "src.inference"):
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    return None


@st.cache_resource
def discover_models(root_dir: str = "."):
    root = Path(root_dir)
    found = {"S1": {}, "S2": {}}

    def pick_best(matches, preferred_tags):
        if not matches:
            return None
        matches = sorted(matches, key=lambda p: str(p))
        for tag in preferred_tags:
            for m in matches:
                if tag in str(m):
                    return m
        return matches[0]

    # XGBoost
    xgb_s1 = pick_best(list(root.rglob("*xgboost*S1*/*.joblib")), ["common_tuned_v1", "model.joblib"])
    xgb_s2 = pick_best(list(root.rglob("*xgboost*S2*/*.joblib")), ["common_tuned_v1", "model.joblib"])
    if xgb_s1:
        found["S1"]["XGBoost"] = xgb_s1
    if xgb_s2:
        found["S2"]["XGBoost"] = xgb_s2

    # Random Forest: S1 -> common_baseline_v1, S2 -> common_tuned_v1
    rf_s1 = pick_best(list(root.rglob("*random_forest*S1*/*.joblib")), ["common_baseline_v1", "pipeline.joblib"])
    rf_s2 = pick_best(list(root.rglob("*random_forest*S2*/*.joblib")), ["common_tuned_v1", "pipeline.joblib"])
    if rf_s1:
        found["S1"]["Random Forest"] = rf_s1
    if rf_s2:
        found["S2"]["Random Forest"] = rf_s2

    # Linear Regression
    lr_s1 = pick_best(list(root.rglob("*lr_s1*.joblib")) + list(root.rglob("*linear*S1*/*.joblib")), ["common_baseline_v1", "lr_s1_model.joblib"])
    lr_s2 = pick_best(list(root.rglob("*lr_s2*.joblib")) + list(root.rglob("*linear*S2*/*.joblib")), ["common_tuned_v1", "lr_s2_model.joblib"])
    if lr_s1:
        found["S1"]["Linear Regression"] = lr_s1
    if lr_s2:
        found["S2"]["Linear Regression"] = lr_s2

    # Gradient Boosting: common_tuned_v1 öncelikli
    gb_s1 = pick_best(list(root.rglob("*gradient_boosting*S1*/*.joblib")), ["common_tuned_v1", "model.joblib"])
    gb_s2 = pick_best(list(root.rglob("*gradient_boosting*S2*/*.joblib")), ["common_tuned_v1", "model.joblib"])
    if gb_s1:
        found["S1"]["Gradient Boosting"] = gb_s1
    if gb_s2:
        found["S2"]["Gradient Boosting"] = gb_s2

    return found


@st.cache_resource
def load_model(path_str: str, model_name: str = ""):
    path = Path(path_str)
    if model_name == "Gradient Boosting":
        if GB_INFERENCE_IMPORTED:
            scenario = "S2" if "s2" in path.name.lower() else "S1"
            return GradientBoostingPredictor(scenario)
        return GradientBoostingPredictor(path)
    return joblib.load(path)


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
    rh = float(np.clip(100.0 * np.exp((17.625 * dewp) / (243.04 + dewp)) / np.exp((17.625 * temp) / (243.04 + temp)), 0.0, 100.0))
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


def predict_with_model(model, df_in: pd.DataFrame, scenario: str = "S1", model_name: str = "") -> np.ndarray:
    ext = _load_external_inference_module()
    if ext is not None and hasattr(ext, "predict"):
        try:
            res = ext.predict(model=model, df=df_in, scenario=scenario, model_name=model_name)
            return np.clip(np.asarray(res, dtype=float), 0.0, None)
        except TypeError:
            pass
    if isinstance(model, GradientBoostingPredictor):
        return np.clip(np.asarray(model.predict(df_in), dtype=float), 0.0, None)
    X_in = df_in[list(model.feature_names_in_)] if hasattr(model, "feature_names_in_") else df_in
    return np.clip(model.predict(X_in), 0.0, None)


def compute_s1_predictions(models_s1: dict):
    df_in = build_s1_row()
    preds = {}
    for m_name, m_path in models_s1.items():
        try:
            mdl = load_model(str(m_path), m_name)
            preds[m_name] = float(predict_with_model(mdl, df_in, scenario="S1", model_name=m_name)[0])
        except Exception as exc:
            st.warning(f"{m_name} çalıştırılamadı: {exc}")
    st.session_state["last_preds"] = preds
    st.session_state["last_meta"] = {
        "station": st.session_state["in_station"],
        "wspm": float(st.session_state["in_wspm"]),
        "wd": st.session_state["in_wd"],
    }


def render_station_map_svg(active_station: str, color_hex: str):
    lats = [c[0] for c in STATION_COORDS.values()]
    lons = [c[1] for c in STATION_COORDS.values()]
    min_lat, max_lat = min(lats) - 0.04, max(lats) + 0.04
    min_lon, max_lon = min(lons) - 0.06, max(lons) + 0.06
    w, h = 360, 145
    dots = []
    for name, (lat, lon) in STATION_COORDS.items():
        x = 24 + (lon - min_lon) / (max_lon - min_lon) * (w - 48)
        y = h - 22 - (lat - min_lat) / (max_lat - min_lat) * (h - 44)
        if name == active_station:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{color_hex}" opacity="0.2"/>')
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{color_hex}" stroke="#FFFFFF" stroke-width="2"/>')
            lbl_x = x - 8 if x > w - 105 else x + 9
            anchor = "end" if x > w - 105 else "start"
            dots.append(f'<text x="{lbl_x:.1f}" y="{y+3.5:.1f}" text-anchor="{anchor}" font-size="11" font-weight="700" fill="#0F172A">{name}</text>')
        else:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#94A3B8" opacity="0.75"/>')
    return (
        f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:8px 10px;margin-top:8px;">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#64748B;font-weight:600;margin-bottom:4px;">'
        f'<span>Pekin İstasyon Ağı (12 Nokta)</span><span style="color:#0F172A;">Seçili: {active_station}</span></div>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="135">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#FFFFFF"/>'
        f'{"".join(dots)}</svg></div>'
    )


def render_3d_atmosphere(pm25_val: float, color_hex: str, station: str, wspm: float, wd: str):
    particle_count = int(min(max(pm25_val * 5, 120), 1400))
    speed = round(0.002 + min(wspm, 10.0) * 0.0012, 4)
    html_3d = f"""
    <div style="position:relative;width:100%;height:240px;border-radius:14px;overflow:hidden;
         background:radial-gradient(circle at 30% 25%, #1E293B 0%, #0F172A 68%, #020617 100%);
         border:1px solid #E2E8F0;font-family:'Inter',sans-serif;">
      <div id="canvas3d" style="width:100%;height:100%;cursor:grab;"></div>
      <div style="position:absolute;top:14px;left:16px;pointer-events:none;">
        <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#94A3B8;">3D Atmosfer Simülasyonu</div>
        <div style="font-size:15px;font-weight:700;color:#F8FAFC;margin-top:2px;">{station} &bull; {pm25_val:.1f} µg/m³</div>
      </div>
      <div style="position:absolute;bottom:11px;left:16px;right:16px;display:flex;justify-content:space-between;
           font-size:11px;color:#94A3B8;pointer-events:none;">
        <span>Partikül: <b style="color:#E2E8F0;">{particle_count}</b></span>
        <span>Rüzgâr: <b style="color:#E2E8F0;">{wspm:.1f} m/s ({wd})</b> &bull; Sürükleyerek çevir</span>
      </div>
    </div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
      (function() {{
        const container = document.getElementById('canvas3d');
        if (typeof THREE === 'undefined') return;
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 100);
        camera.position.z = 4.6;
        const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.setPixelRatio(window.devicePixelRatio);
        container.appendChild(renderer.domElement);
        const accent = new THREE.Color("{color_hex}");
        const coreSphere = new THREE.Mesh(
          new THREE.IcosahedronGeometry(1.12, 2),
          new THREE.MeshBasicMaterial({{ color: accent, wireframe: true, transparent: true, opacity: 0.28 }})
        );
        scene.add(coreSphere);
        scene.add(new THREE.Mesh(
          new THREE.SphereGeometry(0.92, 32, 32),
          new THREE.MeshBasicMaterial({{ color: accent, transparent: true, opacity: 0.12 }})
        ));
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(1.52, 0.007, 12, 100),
          new THREE.MeshBasicMaterial({{ color: 0x94A3B8, transparent: true, opacity: 0.28 }})
        );
        ring.rotation.x = Math.PI / 2.4;
        scene.add(ring);
        const count = {particle_count};
        const pGeo = new THREE.BufferGeometry();
        const positions = new Float32Array(count * 3);
        for (let i = 0; i < count; i++) {{
          const r = 1.22 + Math.random() * 1.42;
          const theta = Math.random() * Math.PI * 2;
          const phi = Math.acos(2 * Math.random() - 1);
          positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
          positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
          positions[i * 3 + 2] = r * Math.cos(phi);
        }}
        pGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        const particles = new THREE.Points(
          pGeo,
          new THREE.PointsMaterial({{ color: accent, size: 0.044, transparent: true, opacity: 0.85 }})
        );
        scene.add(particles);
        let isDragging = false, prevX = 0, prevY = 0;
        container.addEventListener('mousedown', e => {{ isDragging = true; prevX = e.clientX; prevY = e.clientY; }});
        window.addEventListener('mouseup', () => {{ isDragging = false; }});
        window.addEventListener('mousemove', e => {{
          if (!isDragging) return;
          const dx = (e.clientX - prevX) * 0.008, dy = (e.clientY - prevY) * 0.008;
          coreSphere.rotation.y += dx; coreSphere.rotation.x += dy;
          particles.rotation.y += dx; particles.rotation.x += dy;
          prevX = e.clientX; prevY = e.clientY;
        }});
        function animate() {{
          requestAnimationFrame(animate);
          if (!isDragging) {{
            coreSphere.rotation.y += {speed};
            particles.rotation.y += {speed} * 1.35;
            particles.rotation.x += {speed} * 0.35;
            ring.rotation.z -= {speed} * 0.55;
          }}
          renderer.render(scene, camera);
        }}
        animate();
      }})();
    </script>
    """
    components.html(html_3d, height=250)


def render_svg_gauge(val: float, color_hex: str, bg_hex: str, label: str):
    pct = min(max(val / 300.0, 0.0), 1.0)
    dash = 267.0
    offset = dash * (1.0 - pct)
    return (
        f'<div style="display:flex;flex-direction:column;align-items:center;">'
        f'<svg viewBox="0 0 220 120" width="215" height="118">'
        f'<path d="M 25 105 A 85 85 0 0 1 195 105" fill="none" stroke="#E2E8F0" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M 25 105 A 85 85 0 0 1 195 105" fill="none" stroke="{color_hex}" stroke-width="14" stroke-linecap="round" '
        f'stroke-dasharray="{dash}" stroke-dashoffset="{offset:.1f}"/>'
        f'<text x="110" y="84" text-anchor="middle" font-size="30" font-weight="800" fill="#0F172A">{val:.1f}</text>'
        f'<text x="110" y="104" text-anchor="middle" font-size="12" font-weight="600" fill="#64748B">µg/m³ PM2.5</text>'
        f'</svg>'
        f'<div class="cat-badge" style="color:{color_hex};background:{bg_hex};border:1px solid {color_hex}33;">{label}</div>'
        f'</div>'
    )


models = discover_models(".")
total_s1, total_s2 = len(models["S1"]), len(models["S2"])
ext_inference = _load_external_inference_module()

if "last_preds" not in st.session_state and models["S1"]:
    compute_s1_predictions(models["S1"])

with st.sidebar:
    st.markdown("### Model Kontrol Paneli")
    scenario = st.radio("Senaryo", ["S1", "S2"], horizontal=True, help="S1: Anlık ölçüm | S2: Zaman serisi (lag)")
    available = list(models[scenario].keys())
    selected_model_name = st.selectbox("Aktif Model", available) if available else None

    if selected_model_name:
        st.success(f"Aktif: **{selected_model_name}** ({scenario})")
    else:
        st.warning(f"{scenario} için model bulunamadı.")

    st.caption(f"Sınıf Protokolü: `0–5` ({THRESHOLD_POLICY})")
    st.caption("GB inference: " + ("Paketten (aktif)" if GB_INFERENCE_IMPORTED else "Yerel fallback"))
    st.caption("inference.py köprüsü: " + ("Aktif" if ext_inference else "Yerel fallback"))

    st.divider()
    st.markdown("#### Yüklü Modeller")
    for sc in ("S1", "S2"):
        names = list(models[sc].keys())
        st.markdown(f"**{sc} ({len(names)}):** " + (", ".join(names) if names else "Yok"))

    with st.expander("Model Dosya Yolları"):
        for sc in ("S1", "S2"):
            for m_name, m_path in models[sc].items():
                st.caption(f"**{sc} • {m_name}:** `{m_path}`")

st.markdown(
    f'<div class="app-header">'
    f'<div><div class="app-title">PM2.5 Hava Kalitesi Tahmin Sistemi</div>'
    f'<div class="app-sub">Meteoroloji ve kirletici ölçümlerinden saatlik partikül madde kestirimi ve çoklu model analizi</div></div>'
    f'<div class="meta-pills">'
    f'<span class="m-pill m-pill-ok">S1: {total_s1} Model Hazır</span>'
    f'<span class="m-pill">S2: {total_s2} Model Hazır</span>'
    f'</div></div>',
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Tekil Tahmin ve 3D Analiz (S1)", "Toplu Veri Tahmini (S1 / S2)"])

with tab1:
    if st.session_state.pop("run_trigger", False) and models["S1"]:
        compute_s1_predictions(models["S1"])

    col_left, col_right = st.columns([1.1, 1.1], gap="large")
    cur_preds = st.session_state.get("last_preds", {})
    cur_primary = selected_model_name if (scenario == "S1" and selected_model_name in cur_preds) else (list(cur_preds.keys())[0] if cur_preds else None)
    cur_color = pm25_to_category(cur_preds[cur_primary])[2] if cur_primary else "#2563EB"

    with col_left:
        with st.container(border=True):
            st.markdown("**Hızlı Senaryo Seçimi**")
            p_cols = st.columns(len(PRESETS))
            for idx, preset_name in enumerate(PRESETS.keys()):
                p_cols[idx].button(preset_name, use_container_width=True, on_click=apply_preset, args=(preset_name,))

        with st.container(border=True):
            st.markdown("**İstasyon ve Zaman**")
            lc1, lc2 = st.columns(2)
            lc1.selectbox("İstasyon", STATIONS, key="in_station")
            lc2.selectbox("Rüzgâr Yönü", WIND_DIRS, key="in_wd")
            lc3, lc4, lc5 = st.columns(3)
            lc3.slider("Ay", 1, 12, key="in_month")
            lc4.slider("Saat", 0, 23, key="in_hour")
            lc5.slider("Gün (0=Pzt)", 0, 6, key="in_dayofweek")
            st.markdown(render_station_map_svg(st.session_state["in_station"], cur_color), unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("**Temel Ölçüm Parametreleri**")
            s1, s2 = st.columns(2)
            s1.slider("PM10 (µg/m³)", 0.0, 400.0, step=5.0, key="in_pm10")
            s2.slider("NO2 (µg/m³)", 0.0, 200.0, step=2.0, key="in_no2")
            s3, s4 = st.columns(2)
            s3.slider("Sıcaklık (°C)", -20.0, 42.0, step=1.0, key="in_temp")
            s4.slider("Rüzgâr Hızı (m/s)", 0.0, 15.0, step=0.2, key="in_wspm")

            with st.expander("Gelişmiş Sensör Parametreleri (SO2, CO, O3, Basınç, Çiy, Yağış)"):
                a1, a2 = st.columns(2)
                a1.slider("SO2 (µg/m³)", 0.0, 200.0, step=2.0, key="in_so2")
                a2.slider("CO (µg/m³)", 0.0, 6000.0, step=100.0, key="in_co")
                a3, a4 = st.columns(2)
                a3.slider("O3 (µg/m³)", 0.0, 300.0, step=2.0, key="in_o3")
                a4.slider("Basınç (hPa)", 980.0, 1050.0, step=1.0, key="in_pres")
                a5, a6 = st.columns(2)
                a5.slider("Çiy Noktası (°C)", -30.0, 30.0, step=1.0, key="in_dewp")
                a6.slider("Yağış (mm)", 0.0, 50.0, step=0.5, key="in_rain")

        if st.button("PM2.5 Tahminini Hesapla", type="primary", use_container_width=True):
            if models["S1"]:
                compute_s1_predictions(models["S1"])

    with col_right:
        all_preds = st.session_state.get("last_preds", {})
        meta = st.session_state.get("last_meta", {"station": "Aotizhongxin", "wspm": 1.1, "wd": "S"})
        if not all_preds:
            st.info("Tahmin sonuçlarını görmek için 'PM2.5 Tahminini Hesapla' butonuna basın.")
        else:
            primary_name = selected_model_name if (scenario == "S1" and selected_model_name in all_preds) else list(all_preds.keys())[0]
            val = all_preds[primary_name]
            level, label, color, bg_color, advice = pm25_to_category(val)
            avg_val = float(np.mean(list(all_preds.values())))

            render_3d_atmosphere(val, color, meta["station"], meta["wspm"], meta["wd"])
            gauge_svg = render_svg_gauge(val, color, bg_color, label)
            summary_html = (
                f'<div class="ui-card">'
                f'{gauge_svg}'
                f'<div class="kpi-grid">'
                f'<div class="kpi-box"><div class="kpi-lbl">Seçili Model ({primary_name})</div>'
                f'<div class="kpi-val" style="color:{color};">Seviye {level}</div>'
                f'<div class="kpi-sub">0–5 AQI sınıfı ({THRESHOLD_POLICY})</div></div>'
                f'<div class="kpi-box"><div class="kpi-lbl">Model Ortalaması</div>'
                f'<div class="kpi-val">{avg_val:.2f} <span style="font-size:0.82rem;color:#64748B;">µg/m³</span></div>'
                f'<div class="kpi-sub">{len(all_preds)} aktif S1 modeli</div></div>'
                f'</div>'
                f'<div class="advice-box" style="border-left-color:{color};"><b>Değerlendirme:</b> {advice}</div>'
                f'</div>'
            )
            st.markdown(summary_html, unsafe_allow_html=True)

            if len(all_preds) > 1:
                max_v = max(max(all_preds.values()), 1.0)
                rows = []
                for m_name, m_val in sorted(all_preds.items(), key=lambda x: x[1], reverse=True):
                    _, _, m_color, _, _ = pm25_to_category(m_val)
                    width_pct = min(max((m_val / max_v) * 100.0, 5.0), 100.0)
                    rows.append(
                        f'<div class="comp-row">'
                        f'<div class="comp-name">{m_name}</div>'
                        f'<div class="comp-track"><div class="comp-fill" style="width:{width_pct:.1f}%;background:{m_color};"></div></div>'
                        f'<div class="comp-val">{m_val:.2f} µg/m³</div>'
                        f'</div>'
                    )
                st.markdown(
                    f'<div class="ui-card"><div class="sec-title">Modeller Arası Tahmin Karşılaştırması (S1)</div>{"".join(rows)}</div>',
                    unsafe_allow_html=True,
                )

with tab2:
    with st.container(border=True):
        st.markdown(f"**Toplu Tahmin Akışı — Aktif Senaryo: {scenario}**")
        uploaded = st.file_uploader("CSV veya Parquet dosyası yükleyin", type=["csv", "parquet"])
        if uploaded is not None:
            df_batch = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded)
            st.caption(f"Yüklenen veri: {len(df_batch):,} satır × {df_batch.shape[1]} sütun")
            st.dataframe(df_batch.head(5), use_container_width=True)

            if st.button("Toplu Tahmini Çalıştır", type="primary"):
                if not selected_model_name:
                    st.error(f"{scenario} senaryosu için aktif model bulunamadı.")
                else:
                    model = load_model(str(models[scenario][selected_model_name]), selected_model_name)
                    preds = predict_with_model(model, df_batch, scenario=scenario, model_name=selected_model_name)
                    out = df_batch.copy()
                    out["pm25_pred"] = np.round(preds, 2)
                    cats = [pm25_to_category(v) for v in preds]
                    out["air_quality_level"] = [c[0] for c in cats]
                    out["air_quality_label"] = [c[1] for c in cats]

                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Toplam Kayıt", f"{len(out):,}")
                    b2.metric("Ortalama PM2.5", f"{preds.mean():.2f} µg/m³")
                    b3.metric("Maksimum PM2.5", f"{preds.max():.2f} µg/m³")
                    b4.metric("Baskın Seviye", out["air_quality_label"].mode()[0])

                    st.dataframe(out[["pm25_pred", "air_quality_level", "air_quality_label"]].head(25), use_container_width=True)
                    st.download_button(
                        "Sonuçları CSV Olarak İndir",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name=f"predictions_{scenario.lower()}_{selected_model_name.lower().replace(' ', '_')}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

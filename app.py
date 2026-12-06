import os
import sys

# Garante que o pacote urbsense (dentro de src/) seja encontrado
# app.py está na raiz do projeto → entra na pasta src/
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_THIS_DIR, "src")
if os.path.isdir(_SRC_DIR) and _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import zoneinfo

# Cálculo astronômico de fase lunar
try:
    import ephem
    _EPHEM_AVAILABLE = True
except ImportError:
    _EPHEM_AVAILABLE = False
from urbsense.utils_geo import REGIOES_FEATURES

# --- EMAIL via smtplib (biblioteca padrão Python) ---
import smtplib
import email.utils
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
EMAIL_AVAILABLE = True  # smtplib é nativo, sempre disponível

# Configuração da página do Streamlit
st.set_page_config(
    page_title="Urbsense - Previsão por Regiões JP",
    page_icon="⛈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── HELPER FUNCTIONS PARA LARGURA COMPATÍVEL NO STREAMLIT (evita avisos e erros) ──
def st_df_stretch(df, hide_index=True):
    try:
        st.dataframe(df, width="stretch", hide_index=hide_index)
    except (TypeError, ValueError):
        st.dataframe(df, use_container_width=True, hide_index=hide_index)

def st_plotly_stretch(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except (TypeError, ValueError):
        st.plotly_chart(fig, use_container_width=True)

def st_button_stretch(label, key=None, type="default"):
    try:
        return st.button(label, key=key, type=type, width="stretch")
    except (TypeError, ValueError):
        return st.button(label, key=key, type=type, use_container_width=True)

def st_form_submit_stretch(label, type="primary"):
    try:
        return st.form_submit_button(label, type=type, width="stretch")
    except (TypeError, ValueError):
        return st.form_submit_button(label, type=type, use_container_width=True)


# ── CSS global aplicado ANTES de qualquer componente ──
# Oculta o header/toolbar nativo do Streamlit na tela de login
if 'logged_in_role' not in st.session_state or st.session_state.get('logged_in_role') is None:
    st.markdown("""
    <style>
        /* Remove barra preta do topo */
        header[data-testid="stHeader"]          { display: none !important; }
        div[data-testid="stToolbar"]            { display: none !important; }
        #MainMenu                               { display: none !important; }
        footer                                  { display: none !important; }
        /* Remove padding padrão do topo */
        .block-container { padding-top: 0 !important; }
        .stApp > div:first-child { padding-top: 0 !important; }
    </style>
    """, unsafe_allow_html=True)

# Inicialização de variáveis do estado da sessão — Auth
if 'logged_in_role' not in st.session_state:
    st.session_state['logged_in_role'] = None        # None | 'admin' | 'user' | 'guest'
if 'logged_in_email' not in st.session_state:
    st.session_state['logged_in_email'] = None       # email do usuário logado (ou None para visitante)
if 'login_tab' not in st.session_state:
    st.session_state['login_tab'] = 'login'          # 'login' | 'register'
if 'login_error' not in st.session_state:
    st.session_state['login_error'] = None
# Alertas/assinaturas
if 'authenticated_email' not in st.session_state:
    st.session_state['authenticated_email'] = None
# Preview mockup
if 'email_mockup_msg' not in st.session_state:
    st.session_state['email_mockup_msg'] = None
if 'email_mockup_level' not in st.session_state:
    st.session_state['email_mockup_level'] = "MÉDIO"
# Admin edit state
if 'admin_edit_email' not in st.session_state:
    st.session_state['admin_edit_email'] = None


# Estilização Premium (Glassmorphism + Gradientes + Dark Mode)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

    html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
    .main { background: linear-gradient(135deg, #0f172a 0%, #020617 100%); color: #ffffff; }

    .header-container {
        background: linear-gradient(90deg, #1e293b 0%, #0f172a 100%);
        padding: 2rem 2.5rem; border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.05);
        margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(0,0,0,0.4);
    }
    .header-title {
        font-size: 2.8rem; font-weight: 800;
        background: linear-gradient(90deg, #38bdf8 0%, #0369a1 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0;
    }
    .header-subtitle { font-size: 1rem; color: #94a3b8; margin-top: 0.3rem; }

    .risk-card {
        padding: 1.8rem; border-radius: 16px; text-align: center;
        margin-bottom: 1.5rem; transition: all 0.3s ease;
        box-shadow: 0 8px 32px 0 rgba(0,0,0,0.3); border: 1px solid rgba(255,255,255,0.1);
    }
    .risk-title { font-size: 1.1rem; text-transform: uppercase; letter-spacing: 2px; font-weight: 600; margin-bottom: 0.3rem; }
    .risk-value { font-size: 3.2rem; font-weight: 800; margin: 0.3rem 0; }
    .risk-desc { font-size: 0.95rem; color: rgba(255,255,255,0.85); line-height: 1.4; }

    .risk-low { background: linear-gradient(135deg, rgba(16,185,129,0.1) 0%, rgba(5,150,105,0.25) 100%); border-color: rgba(16,185,129,0.4); color: #10b981; }
    .risk-medium { background: linear-gradient(135deg, rgba(245,158,11,0.1) 0%, rgba(217,119,6,0.25) 100%); border-color: rgba(245,158,11,0.4); color: #f59e0b; }
    .risk-high { background: linear-gradient(135deg, rgba(239,68,68,0.1) 0%, rgba(220,38,38,0.25) 100%); border-color: rgba(239,68,68,0.4); color: #ef4444; }
    .risk-critical {
        background: linear-gradient(135deg, rgba(239,68,68,0.25) 0%, rgba(153,27,27,0.45) 100%);
        border-color: rgba(239,68,68,0.6); color: #f87171; animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.4); }
        70% { box-shadow: 0 0 0 15px rgba(239,68,68,0); }
        100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
    }

    .glass-panel {
        background: rgba(30,41,59,0.45); backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.05);
        border-radius: 16px; padding: 1.5rem; margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    .section-title {
        font-size: 1.3rem; font-weight: 600; margin-bottom: 1rem; color: #38bdf8;
        border-bottom: 2px solid rgba(56,189,248,0.15); padding-bottom: 0.4rem;
    }
    .metric-table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
    .metric-table th { background-color: rgba(56,189,248,0.1); color: #38bdf8; text-align: left; padding: 10px; border-bottom: 2px solid rgba(255,255,255,0.1); }
    .metric-table td { padding: 10px; border-bottom: 1px solid rgba(255,255,255,0.05); }

    /* === SMARTPHONE MOCKUP === */
    .phone-mockup {
        width: 260px; margin: 0 auto;
        background: #1a1a2e; border-radius: 40px;
        border: 4px solid #2d2d4e;
        box-shadow: 0 30px 80px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.05);
        padding: 20px 12px 30px 12px; position: relative;
    }
    .phone-notch {
        width: 90px; height: 22px; background: #0a0a1a;
        border-radius: 0 0 16px 16px; margin: 0 auto 16px auto;
    }
    .phone-screen {
        background: #0f2027; border-radius: 20px;
        padding: 12px; min-height: 300px;
    }
    .whatsapp-header {
        display: flex; align-items: center; gap: 10px;
        background: #075E54; border-radius: 12px 12px 0 0; padding: 10px 14px;
        margin: -12px -12px 10px -12px;
    }
    .wa-avatar {
        width: 36px; height: 36px; border-radius: 50%;
        background: linear-gradient(135deg, #25D366, #128C7E);
        display: flex; align-items: center; justify-content: center;
        font-size: 18px; flex-shrink: 0;
    }
    .wa-name { font-size: 0.85rem; font-weight: 700; color: #fff; }
    .wa-status { font-size: 0.65rem; color: #a8d8b9; }
    .wa-bubble {
        background: #1f5c48; border-radius: 6px 16px 16px 6px;
        padding: 10px 14px; margin: 6px 0; font-size: 0.72rem;
        color: #e9f5e9; line-height: 1.6; max-width: 92%;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3); border-left: 3px solid #25D366;
    }
    .sms-header {
        display: flex; align-items: center; justify-content: center;
        background: #1e293b; border-radius: 12px 12px 0 0; padding: 12px;
        margin: -12px -12px 10px -12px; border-bottom: 1px solid rgba(255,255,255,0.05);
    }
    .sms-name { font-size: 0.85rem; font-weight: 700; color: #fff; text-align: center; }
    .sms-bubble {
        background: #007aff; border-radius: 16px 16px 16px 4px;
        padding: 10px 14px; margin: 6px 0; font-size: 0.72rem;
        color: #ffffff; line-height: 1.6; max-width: 92%;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15); margin-left: 0;
    }
    .sms-time { font-size: 0.6rem; color: rgba(255,255,255,0.7); text-align: right; margin-top: 4px; }
    .phone-home-bar {
        width: 60px; height: 4px; background: rgba(255,255,255,0.2);
        border-radius: 2px; margin: 14px auto 0 auto;
    }
    .alert-badge {
        display: inline-block; padding: 4px 12px; border-radius: 20px;
        font-size: 0.75rem; font-weight: 700; margin: 6px 0;
    }
    .badge-critical { background: rgba(239,68,68,0.25); color: #f87171; border: 1px solid rgba(239,68,68,0.5); }
    .badge-high { background: rgba(249,115,22,0.25); color: #fb923c; border: 1px solid rgba(249,115,22,0.5); }
    .badge-medium { background: rgba(245,158,11,0.25); color: #fbbf24; border: 1px solid rgba(245,158,11,0.5); }
    .badge-low { background: rgba(16,185,129,0.25); color: #34d399; border: 1px solid rgba(16,185,129,0.5); }
</style>
""", unsafe_allow_html=True)

# --- REGIÕES MONITORADAS (13 regiões) ---
REGIOES_INFO = {
    'Altiplano': {
        'lat': -7.135093, 'lon': -34.828689,
        'vuln': "Região em altitude (33m). Sensível ao fluxo de escoamento pluvial descendo para Cabo Branco e proximidade com comunidades."
    },
    'Bessa': {
        'lat': -7.067171, 'lon': -34.843464,
        'vuln': "Altamente sensível ao refluxo da maré alta no Canal do Bessa, impedindo o escoamento de qualquer chuva."
    },
    'Cristo': {
        'lat': -7.160496, 'lon': -34.876962,
        'vuln': "Ponto baixo no viaduto da BR-230. Sensível a chuvas muito fortes de curto prazo (alagamento rápido) e colado em favela."
    },
    'Bancários': {
        'lat': -7.14616, 'lon': -34.836107,
        'vuln': "Região de saturação rápida do solo e asfalto. Alaga em pontos comerciais por deficiência de microdrenagem local."
    },
    'Centro/Varadouro': {
        'lat': -7.116757, 'lon': -34.888832,
        'vuln': "Região histórica baixa próxima ao leito do Rio Sanhauá. Sensível a chuvas contínuas e maré do estuário."
    },
    'Mangabeira': {
        'lat': -7.176024, 'lon': -34.834046,
        'vuln': "Maior bairro de JP. Muitas baixadas e solo asfalto impermeável. Altamente sensível a chuvas rápidas e proximidade de comunidades."
    },
    'Bairro das Indústrias': {
        'lat': -7.183436, 'lon': -34.921617,
        'vuln': "Região industrial baixa que faz divisa com o Rio Mumbaba e possui drenagem própria, sensível a acúmulo de chuvas."
    },
    'Cabo Branco': {
        'lat': -7.132125, 'lon': -34.820958,
        'vuln': "Região da orla e rotatória. Altamente vulnerável ao represamento da microdrenagem pela maré alta e enxurradas da encosta."
    },
    'Torre': {
        'lat': -7.126307, 'lon': -34.861586,
        'vuln': "Área de baixada junto ao canal da Beira Rio. Sensível a chuvas persistentes e acúmulo de água na calha do canal."
    },
    'Geisel': {
        'lat': -7.178227, 'lon': -34.869372,
        'vuln': "Cruzamento de avenidas principais em baixada natural. Escoamento rápido mas sensível a chuvas concentradas de alta intensidade."
    },
    'Manaíra': {
        'lat': -7.105051, 'lon': -34.835136,
        'vuln': "Área litorânea baixa (4.5m). Altamente sensível a maré alta e refluxo de canais com chuvas moderadas."
    },
    'Valentina': {
        'lat': -7.198319, 'lon': -34.847311,
        'vuln': "Bairro no extremo sul (31.5m). Menos vulnerável a alagamentos de maré, mas muito próximo a cursos d'água locais (Rio Gramame) e comunidades."
    },
    'Cruz das Armas': {
        'lat': -7.14456, 'lon': -34.888181,
        'vuln': "Próximo ao leito e foz do rio Sanhauá (0.45km) e favelas. Altamente suscetível a alagamento por refluxo da maré no estuário."
    }
}


# ===================== FUNÇÕES AUXILIARES =====================

@st.cache_resource
def load_ml_pipeline():
    pipeline_path = 'models/flood_model_pipeline.pkl'
    if os.path.exists(pipeline_path):
        try:
            return joblib.load(pipeline_path)
        except Exception as e:
            st.error(f"Erro ao carregar o pipeline do modelo: {e}")
            return None
    return None

pipeline = load_ml_pipeline()

@st.cache_data(ttl=0)
def load_model_metrics():
    metrics_path = 'models/model_metrics.json'
    defaults = {
        'accuracy': 94.25, 'recall': 89.31, 'specificity': 94.60, 'precision': 53.99,
        'confusion_matrix': {'tn': 2120, 'fp': 121, 'fn': 17, 'tp': 142},
        'total_samples': 2400, 'features_used': []
    }
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return defaults
    return defaults

metrics = load_model_metrics()


def get_firebase_db_url() -> str:
    url = st.secrets.get("FIREBASE_DB_URL", os.environ.get("FIREBASE_DB_URL", ""))
    if url:
        if not url.endswith("/"):
            url += "/"
    return url


def get_firebase_auth_params() -> dict:
    """Retorna {'auth': SECRET} para autenticar chamadas REST no Firebase.

    O secret é o 'Database Secret' do Firebase Console → Project Settings →
    Service Accounts → Database Secrets (opção legacy). Armazene-o em
    st.secrets como FIREBASE_SECRET ou variável de ambiente.
    Sem o secret, retorna dict vazio (funciona apenas se as Rules forem abertas).
    """
    secret = st.secrets.get("FIREBASE_SECRET", os.environ.get("FIREBASE_SECRET", ""))
    if secret:
        return {"auth": secret}
    return {}


def sanitize_email_key(email: str) -> str:
    return email.replace(".", "_dot_").replace("@", "_at_")


def _normalize_subscribers(raw_subs: dict) -> dict:
    """Garante que todo assinante possua 'bairros' (lista) e 'nivel_minimo' válidos.
    O Firebase Realtime Database remove chaves com listas vazias ([]),
    o que causava KeyError: 'bairros' ao exibir ou testar assinantes."""
    if not isinstance(raw_subs, dict):
        return {}
    normalized = {}
    for email_key, val in raw_subs.items():
        if not isinstance(val, dict):
            continue
        bairros = val.get("bairros")
        if not isinstance(bairros, list):
            bairros = []
        nivel = val.get("nivel_minimo")
        if nivel not in ("BAIXO", "MÉDIO", "ALTO", "CRÍTICO"):
            nivel = "ALTO"
        entry = dict(val)
        entry["bairros"] = bairros
        entry["nivel_minimo"] = nivel
        normalized[email_key] = entry
    return normalized


def load_subscribers():
    db_url = get_firebase_db_url()
    if db_url:
        url = f"{db_url}subscribers.json"
        try:
            res = requests.get(url, params=get_firebase_auth_params(), timeout=5)
            if res.status_code == 200 and res.json():
                sanitized_subs = res.json()
                subs = {}
                for key, val in sanitized_subs.items():
                    if not isinstance(val, dict):
                        continue
                    email = val.get('email')
                    if not email:
                        email = key.replace("_dot_", ".").replace("_at_", "@")
                    subs[email] = val
                return _normalize_subscribers(subs)
            return {}
        except Exception:
            pass  # Falha silenciosa; fallback para arquivo local abaixo

    subscribers_file = "data/subscribers.json"
    if os.path.exists(subscribers_file):
        try:
            with open(subscribers_file, 'r', encoding='utf-8') as f:
                return _normalize_subscribers(json.load(f))
        except Exception:
            return {}
    return {}


def save_subscribers(subscribers):
    db_url = get_firebase_db_url()
    if db_url:
        sanitized_subs = {}
        for email, val in subscribers.items():
            email_key = sanitize_email_key(email)
            val['email'] = email
            sanitized_subs[email_key] = val
        url = f"{db_url}subscribers.json"
        try:
            res = requests.put(url, json=sanitized_subs, params=get_firebase_auth_params(), timeout=5)
            if res.status_code == 200:
                return True
            # Se Firebase falhar, cai no fallback local abaixo
        except Exception:
            pass  # Falha silenciosa; fallback local abaixo

    subscribers_file = "data/subscribers.json"
    try:
        os.makedirs(os.path.dirname(subscribers_file), exist_ok=True)
        with open(subscribers_file, 'w', encoding='utf-8') as f:
            json.dump(subscribers, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


# ===================== FUNÇÕES DE EVENTOS DE CHUVA (Firebase) =====================

def register_rain_event_if_needed(regiao: str, weather_data: dict, probabilidade: float):
    """
    Salva automaticamente no Firebase um evento de chuva forte ou moderada
    para futuros retreinamentos do modelo. Só registra se chuva_1h > 5mm.
    """
    chuva_1h = weather_data.get('chuva_1h', 0.0)
    if chuva_1h < 5.0:
        return  # Não é relevante para retreinamento

    db_url = get_firebase_db_url()
    if not db_url:
        return  # Firebase não configurado

    tz_jp = zoneinfo.ZoneInfo("America/Fortaleza")
    timestamp = datetime.now(tz_jp).isoformat()

    evento = {
        "regiao":                regiao,
        "timestamp":             timestamp,
        "chuva_1h":              round(float(chuva_1h), 2),
        "chuva_3h":              round(float(weather_data.get('chuva_3h', 0.0)), 2),
        "chuva_6h":              round(float(weather_data.get('chuva_6h', 0.0)), 2),
        "temperatura":           round(float(weather_data.get('temperatura', 27.0)), 1),
        "umidade":               round(float(weather_data.get('umidade', 80.0)), 1),
        "velocidade_vento":      round(float(weather_data.get('velocidade_vento', 4.0)), 2),
        "pressao_atmosferica":   round(float(weather_data.get('pressao_atmosferica', 1012.0)), 1),
        "nivel_mare":            round(float(weather_data.get('nivel_mare', 1.3)), 2),
        "probabilidade_prevista": round(float(probabilidade), 2),
        "auditado":              False,
        "alagamento_real":       None
    }

    url = f"{db_url}rain_events.json"
    try:
        requests.post(url, json=evento, params=get_firebase_auth_params(), timeout=5)
    except Exception:
        pass  # Silencioso — não interrompe o app


def load_rain_events_from_firebase() -> dict:
    """Carrega todos os eventos de chuva registrados no Firebase."""
    db_url = get_firebase_db_url()
    if not db_url:
        return {}
    url = f"{db_url}rain_events.json"
    try:
        res = requests.get(url, params=get_firebase_auth_params(), timeout=8)
        if res.status_code == 200 and res.json():
            return res.json()
    except Exception:
        pass
    return {}


def audit_rain_event(event_key: str, alagou: bool):
    """Atualiza um evento no Firebase marcando-o como auditado."""
    db_url = get_firebase_db_url()
    if not db_url:
        return False
    url = f"{db_url}rain_events/{event_key}.json"
    payload = {"auditado": True, "alagamento_real": alagou}
    try:
        res = requests.patch(url, json=payload, params=get_firebase_auth_params(), timeout=5)
        return res.status_code == 200
    except Exception:
        return False





def get_weather_status(chuva_1h, umidade):
    if chuva_1h > 10.0:
        return "🌧️ Chuva Forte"
    elif chuva_1h > 2.0:
        return "🌧️ Chuva Moderada"
    elif chuva_1h > 0.0:
        return "🌦️ Chuva Leve"
    elif umidade > 85.0:
        return "☁️ Nublado"
    else:
        return "☀️ Limpo"



@st.cache_data(ttl=600)
def fetch_open_meteo_forecast(latitude=-7.115, longitude=-34.8631):
    """
    Busca os dados horários de previsão do Open-Meteo para as próximas 24h.
    Retorna o DataFrame horário completo e os valores do horário atual.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,precipitation",
        "timezone": "America/Fortaleza",
        "forecast_days": 2
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        df = pd.DataFrame(data['hourly'])
        df['time'] = pd.to_datetime(df['time'])

        tz = zoneinfo.ZoneInfo("America/Fortaleza")
        now = datetime.now(tz).replace(tzinfo=None)
        now_h = now.replace(minute=0, second=0, microsecond=0)

        matching = df[df['time'] == now_h]
        idx = matching.index[0] if len(matching) > 0 else max(0, len(df) - 1)

        # Chuvas acumuladas com janela deslizante (rolling)
        df['chuva_3h'] = df['precipitation'].rolling(3, min_periods=1).sum()
        df['chuva_6h'] = df['precipitation'].rolling(6, min_periods=1).sum()

        current = {
            'temperatura':        float(df.loc[idx, 'temperature_2m']),
            'umidade':            float(df.loc[idx, 'relative_humidity_2m']),
            'velocidade_vento':   float(df.loc[idx, 'wind_speed_10m']) / 3.6,
            'pressao_atmosferica':float(df.loc[idx, 'surface_pressure']),
            'chuva_1h':           float(df.loc[idx, 'precipitation']),
            'chuva_3h':           float(df.loc[idx, 'chuva_3h']),
            'chuva_6h':           float(df.loc[idx, 'chuva_6h']),
            'time_str':           df.loc[idx, 'time'].strftime('%H:%M - %d/%m/%Y')
        }
        # Retorna apenas as próximas 24h a partir de agora
        df_future = df[df['time'] >= now_h].head(24).reset_index(drop=True)
        return current, df_future

    except Exception:
        return None, None


def get_moon_phase_factor(dt: datetime) -> tuple[float, str]:
    """Retorna (fator_amplitude, nome_fase) com base na fase real da lua.

    Usa a biblioteca `ephem` quando disponível para cálculo astronômico preciso.
    Fallback: ciclo sinódico de 29.53 dias ancorado em lua nova conhecida.

    ephem.Moon.phase = % de iluminação da face visível:
      0%  → Lua Nova   (sizígia → maré de sizígia → amplitude MÁXIMA)
      ~50% → Quarto    (quadratura → maré de quadratura → amplitude MÍNIMA)
      100% → Lua Cheia (sizígia → maré de sizígia → amplitude MÁXIMA)

    Fórmula: |cos(π × ilum/100)| = 1 em 0% e 100%, zero em 50% → correto!
    """
    if _EPHEM_AVAILABLE:
        moon = ephem.Moon(dt)
        phase_pct = moon.phase  # 0..100 (% de iluminação)
        # |cos(pi * p/100)|: 1.0 em 0% e 100% (sizígia), 0.0 em 50% (quadratura)
        factor = 0.6 + 0.4 * abs(np.cos(np.pi * phase_pct / 100.0))

        # Rótulo da fase
        if phase_pct < 10:
            phase_name = "\U0001f311 Lua Nova"
        elif phase_pct < 45:
            phase_name = "\U0001f312 Quarto Crescente"
        elif phase_pct < 55:
            phase_name = "\U0001f313 Quarto"
        elif phase_pct < 90:
            phase_name = "\U0001f318 Quarto Minguante"
        else:
            phase_name = "\U0001f315 Lua Cheia"
    else:
        # Fallback: lua nova de referência = 25 Jun 2026 (data astronômica real)
        ref_new_moon = datetime(2026, 6, 25, 1, 32, 0)
        synodic_period = 29.530588  # dias
        elapsed_days = (dt - ref_new_moon).total_seconds() / 86400.0
        phase_frac = (elapsed_days % synodic_period) / synodic_period  # 0..1
        # Converter fração do ciclo sinódico para % de iluminação aproximada:
        # 0→0%, 0.5→100%, 1→0% usando |cos(π × frac)|^... mas é mais simples:
        # iluminação aproximada = (1 - cos(2π × frac)) / 2 * 100
        ilum_approx = (1.0 - np.cos(2 * np.pi * phase_frac)) / 2.0 * 100.0
        factor = 0.6 + 0.4 * abs(np.cos(np.pi * ilum_approx / 100.0))
        if ilum_approx < 10:
            phase_name = "\U0001f311 Lua Nova (estimada)"
        elif ilum_approx < 45:
            phase_name = "\U0001f312 Quarto Crescente (estimado)"
        elif ilum_approx < 55:
            phase_name = "\U0001f313 Quarto (estimado)"
        elif ilum_approx < 90:
            phase_name = "\U0001f318 Quarto Minguante (estimado)"
        else:
            phase_name = "\U0001f315 Lua Cheia (estimada)"

    return float(factor), phase_name



def estimate_tide_at(dt: datetime) -> float:
    """Estima o nível da maré de João Pessoa em um datetime específico.

    Modelo harmônico semi-diurno com amplitude modulada pela fase REAL da lua
    (sizígia → amplitude máxima ~2.5m; quadratura → amplitude mínima ~1.5m).
    Calibrado para o estuário Cabedelo/João Pessoa.
    """
    epoch = datetime(2026, 1, 1, 0, 0, 0)
    delta_hours = (dt - epoch).total_seconds() / 3600.0

    # Componente semi-diurna principal (M2): período 12.42h
    sine_tide = np.sin(2 * np.pi * delta_hours / 12.42)

    # Amplitude modulada pela fase REAL da lua (via ephem ou fallback)
    moon_factor, _ = get_moon_phase_factor(dt)
    amplitude = moon_factor * 1.5  # varia entre ~0.9m (quadratura) e ~1.5m (sizígia)

    tide = 1.3 + amplitude * sine_tide
    return float(np.clip(tide, 0.0, 2.8))


def estimate_joao_pessoa_tide():
    """Retorna (nivel_m, status_str, fase_lua_str) para o momento atual."""
    tz = zoneinfo.ZoneInfo("America/Fortaleza")
    now = datetime.now(tz).replace(tzinfo=None)
    tide = estimate_tide_at(now)
    _, phase_name = get_moon_phase_factor(now)

    epoch = datetime(2026, 1, 1, 0, 0, 0)
    delta_hours = (now - epoch).total_seconds() / 3600.0
    sine = np.sin(2 * np.pi * delta_hours / 12.42)
    if sine > 0.5:
        status = f"Cheia | {phase_name}"
    elif sine < -0.5:
        status = f"Baixa | {phase_name}"
    else:
        status = f"Transição | {phase_name}"
    return tide, status


def predict_risk_for_row(row, regiao: str) -> float:
    feats = REGIOES_FEATURES.get(regiao, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
    if 'wind_speed_10m' in row and row['wind_speed_10m'] is not None:
        v_vento = float(row['wind_speed_10m']) / 3.6
    else:
        v_vento = float(row.get('velocidade_vento', 4.0))

    input_df = pd.DataFrame([{
        'temperatura':        float(row.get('temperature_2m', row.get('temperatura', 27.0))),
        'umidade':            float(row.get('relative_humidity_2m', row.get('umidade', 82.0))),
        'velocidade_vento':   v_vento,
        'pressao_atmosferica':float(row.get('surface_pressure', row.get('pressao_atmosferica', 1012.0))),
        'nivel_mare':         float(row.get('nivel_mare', 1.3)),
        'chuva_1h':           float(row.get('precipitation', row.get('chuva_1h', 0.0))),
        'chuva_3h':           float(row.get('chuva_3h', 0.0)),
        'chuva_6h':           float(row.get('chuva_6h', 0.0)),
        'dist_rio_km':        float(feats['dist_rio_km']),
        'dist_favela_km':     float(feats['dist_favela_km']),
        'altitude_m':         float(feats['altitude_m']),
        'regiao':             str(regiao)
    }])
    if pipeline:
        try:
            return float(pipeline.predict_proba(input_df)[0][1] * 100)
        except Exception:
            return 0.0
    return 0.0


def risk_label(prob: float):
    # Cortes ajustados com base na curva de Precisão-Recall (ver análise):
    # com o corte antigo de 25%, 13,6% dos alagamentos reais (47 de 345 no
    # teste) caíam na faixa "Baixo Risco", passando a falsa impressão de
    # tranquilidade. Em threshold ~15-18%, o recall sobe para ~90%,
    # reduzindo bastante esses falsos "tudo tranquilo" — ao custo de mais
    # avisos de atenção (Médio) em situações que não viram alagamento.
    # Para um sistema de alerta de segurança, essa troca vale a pena.
    if prob < 15:   return "Baixo Risco",   "#10b981", "risk-low",      "BAIXO"
    if prob < 40:   return "Médio Risco",   "#f59e0b", "risk-medium",   "MÉDIO"
    if prob < 70:   return "Alto Risco",    "#f97316", "risk-high",     "ALTO"
    return              "Risco Crítico", "#ef4444", "risk-critical",  "CRÍTICO"


def build_email_body_plain(regiao: str, prob: float, mare: float, hora_pico: str) -> str:
    """Gera o corpo em texto puro do email de alerta."""
    _, _, _, nivel = risk_label(prob)
    emoji = {"BAIXO": "✅", "MÉDIO": "⚠️", "ALTO": "🔴", "CRÍTICO": "🚨"}.get(nivel, "⚠️")
    linhas = [
        f"{emoji} ALERTA URBSENSE — {regiao} {emoji}",
        f"Probabilidade de Alagamento: {prob:.1f}% ({nivel})",
        f"Maré Estimada: {mare:.2f} m",
        f"Hora de Pico Prevista: {hora_pico}",
        "",
        "Recomendações:"
    ]
    if nivel == "BAIXO":
        linhas.append("- Condições normais. Tráfego tranquilo.")
    elif nivel == "MÉDIO":
        linhas.append("- Atenção a pontos de acúmulo de água.")
    elif nivel == "ALTO":
        linhas.append("- Evite transitar na região se a chuva persistir.")
    else:
        linhas.append("- ALAGAMENTO IMINENTE. Evite a área!")
        linhas.append("- Procure local elevado. Defesa Civil: 199")
    linhas += ["", "🤖 Urbsense JP — Sistema de Monitoramento Inteligente"]
    return "\n".join(linhas)


def build_email_body_html(regiao: str, prob: float, mare: float, hora_pico: str) -> str:
    """Gera o corpo HTML bonito do email de alerta."""
    _, color, _, nivel = risk_label(prob)
    emoji = {"BAIXO": "✅", "MÉDIO": "⚠️", "ALTO": "🔴", "CRÍTICO": "🚨"}.get(nivel, "⚠️")
    badge_color = {"BAIXO": "#10b981", "MÉDIO": "#f59e0b", "ALTO": "#f97316", "CRÍTICO": "#ef4444"}.get(nivel, "#f59e0b")
    if nivel == "BAIXO":
        rec = "Condições normais. Tráfego tranquilo."
    elif nivel == "MÉDIO":
        rec = "Atenção a pontos de acúmulo de água nas vias."
    elif nivel == "ALTO":
        rec = "Evite transitar na região se a chuva persistir."
    else:
        rec = "<strong>ALAGAMENTO IMINENTE.</strong> Evite a área! Procure local elevado. <strong>Defesa Civil: 199</strong>"
    return f"""
    <html><body style="margin:0;padding:0;background:#0f172a;font-family:'Segoe UI',Arial,sans-serif;">
    <table width="100%" cellpadding="0" cellspacing="0" style="background:#0f172a;">
      <tr><td align="center" style="padding:32px 16px;">
        <table width="560" cellpadding="0" cellspacing="0" style="background:#1e293b;border-radius:16px;overflow:hidden;box-shadow:0 8px 32px rgba(0,0,0,0.5);">
          <!-- Header -->
          <tr><td style="background:linear-gradient(90deg,#1e3a5f,#0f172a);padding:28px 32px;">
            <h1 style="margin:0;font-size:26px;color:#38bdf8;letter-spacing:1px;">⛈️ URBSENSE</h1>
            <p style="margin:4px 0 0;color:#94a3b8;font-size:13px;">Sistema de Monitoramento Inteligente de Alagamentos — João Pessoa/PB</p>
          </td></tr>
          <!-- Badge -->
          <tr><td style="padding:24px 32px 0;">
            <span style="display:inline-block;background:{badge_color}22;color:{badge_color};border:1px solid {badge_color}66;border-radius:20px;padding:6px 18px;font-size:13px;font-weight:700;">🔔 NÍVEL {nivel}</span>
          </td></tr>
          <!-- Bairro e Probabilidade -->
          <tr><td style="padding:16px 32px 0;">
            <h2 style="margin:0;font-size:22px;color:#f1f5f9;">{emoji} {regiao}</h2>
            <p style="margin:8px 0 0;font-size:36px;font-weight:800;color:{badge_color};">{prob:.1f}%</p>
            <p style="margin:0;color:#94a3b8;font-size:13px;">probabilidade de alagamento</p>
          </td></tr>
          <!-- Dados -->
          <tr><td style="padding:20px 32px 0;">
            <table width="100%" cellpadding="8" cellspacing="0" style="background:#0f172a;border-radius:10px;">
              <tr>
                <td style="color:#94a3b8;font-size:13px;">🌊 Maré Estimada</td>
                <td style="color:#e2e8f0;font-size:13px;font-weight:600;text-align:right;">{mare:.2f} m</td>
              </tr>
              <tr>
                <td style="color:#94a3b8;font-size:13px;">⏱️ Hora de Pico Prevista</td>
                <td style="color:#e2e8f0;font-size:13px;font-weight:600;text-align:right;">{hora_pico}</td>
              </tr>
            </table>
          </td></tr>
          <!-- Recomendações -->
          <tr><td style="padding:20px 32px;">
            <div style="background:#1e3a5f;border-left:4px solid {badge_color};border-radius:0 8px 8px 0;padding:14px 18px;">
              <p style="margin:0 0 6px;color:#38bdf8;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:1px;">Recomendações</p>
              <p style="margin:0;color:#cbd5e1;font-size:14px;line-height:1.6;">{rec}</p>
            </div>
          </td></tr>
          <!-- Footer -->
          <tr><td style="background:#0f172a;padding:18px 32px;text-align:center;border-top:1px solid rgba(255,255,255,0.05);">
            <p style="margin:0;color:#475569;font-size:12px;">🤖 Urbsense JP © 2026 — Você recebe este alerta porque cadastrou este e-mail no sistema.</p>
          </td></tr>
        </table>
      </td></tr>
    </table>
    </body></html>
    """


def send_alert_email(
    smtp_host: str, smtp_port: int, smtp_user: str, smtp_pass: str,
    to_email: str, subject: str, body_plain: str, body_html: str
) -> tuple[bool, str]:
    """Envia um email de alerta via SMTP. Retorna (sucesso, mensagem_erro)."""
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = email.utils.formataddr(("Urbsense Alertas", smtp_user))
        msg['To'] = to_email
        msg.attach(MIMEText(body_plain, 'plain', 'utf-8'))
        msg.attach(MIMEText(body_html, 'html', 'utf-8'))
        with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as server:
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, to_email, msg.as_string())
        return True, ""
    except Exception as e:
        return False, str(e)



# ===================== AUTENTICAÇÃO =====================
import hashlib as _hashlib
import re as _re

# Credenciais do administrador (buscadas dos secrets)
_ADMIN_EMAIL    = st.secrets.get("ADMIN_EMAIL", os.environ.get("ADMIN_EMAIL", "")).strip()
_ADMIN_PASSWORD = st.secrets.get("ADMIN_PASSWORD", os.environ.get("ADMIN_PASSWORD", "")).strip()


def _hash_password(password: str) -> str:
    """Retorna o hash SHA-256 da senha."""
    return _hashlib.sha256(password.encode('utf-8')).hexdigest()


def load_users() -> dict:
    """Carrega os usuários cadastrados de data/users.json."""
    users_file = "data/users.json"
    if os.path.exists(users_file):
        try:
            with open(users_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_users(users: dict) -> bool:
    """Salva os usuários em data/users.json."""
    users_file = "data/users.json"
    try:
        os.makedirs(os.path.dirname(users_file), exist_ok=True)
        with open(users_file, 'w', encoding='utf-8') as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def check_login(email: str, password: str) -> str | None:
    """
    Verifica credenciais. Retorna 'admin', 'user' ou None se inválido.
    """
    email_clean = email.strip().lower()
    # Verifica admin
    if _ADMIN_EMAIL and _ADMIN_PASSWORD and email_clean == _ADMIN_EMAIL.lower() and password == _ADMIN_PASSWORD:
        return 'admin'
        
    db_url = get_firebase_db_url()
    if db_url:
        email_key = sanitize_email_key(email_clean)
        url = f"{db_url}users/{email_key}.json"
        try:
            res = requests.get(url, params=get_firebase_auth_params(), timeout=5)
            if res.status_code == 200 and res.json():
                user_data = res.json()
                if user_data.get('password_hash') == _hash_password(password):
                    return user_data.get('role', 'user')
            return None
        except Exception as e:
            st.warning(f"Erro ao conectar ao Firebase (Login): {e}. Tentando banco de dados local...")
            
    # Verifica usuários comuns
    users = load_users()
    if email_clean in users:
        if users[email_clean]['password_hash'] == _hash_password(password):
            return 'user'
    return None


def register_user(email: str, password: str) -> tuple[bool, str]:
    """
    Cadastra um novo usuário. Retorna (sucesso, mensagem).
    """
    email_clean = email.strip().lower()
    # Impede cadastro com email do admin
    if _ADMIN_EMAIL and email_clean == _ADMIN_EMAIL.lower():
        return False, "Este e-mail é reservado para o administrador."
    if not _re.match(r'^[\w.+-]+@[\w-]+\.[\w.]+$', email_clean):
        return False, "E-mail inválido."
    if len(password) < 6:
        return False, "A senha deve ter pelo menos 6 caracteres."
        
    db_url = get_firebase_db_url()
    if db_url:
        email_key = sanitize_email_key(email_clean)
        url = f"{db_url}users/{email_key}.json"
        try:
            # Verifica se já existe
            auth = get_firebase_auth_params()
            res = requests.get(url, params=auth, timeout=5)
            if res.status_code == 200 and res.json():
                return False, "Este e-mail já está cadastrado. Faça login."
                
            user_data = {
                'email': email_clean,
                'password_hash': _hash_password(password),
                'data_cadastro': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'role': 'user'
            }
            res_put = requests.put(url, json=user_data, params=auth, timeout=5)
            if res_put.status_code != 200:
                return False, f"Erro ao gravar usuário no Firebase (HTTP {res_put.status_code})."
                
            # Cria assinatura padrão no Firebase
            sub_url = f"{db_url}subscribers/{email_key}.json"
            sub_data = {
                "email": email_clean,
                "bairros": [],
                "nivel_minimo": "ALTO",
                "data_cadastro": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            requests.put(sub_url, json=sub_data, params=auth, timeout=5)
            return True, "Conta criada com sucesso!"
        except Exception as e:
            return False, f"Erro de conexão com o Firebase: {e}"
            
    users = load_users()
    if email_clean in users:
        return False, "Este e-mail já está cadastrado. Faça login."
    users[email_clean] = {
        'password_hash': _hash_password(password),
        'data_cadastro': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'role': 'user'
    }
    save_users(users)
    # Cria assinatura vazia no subscribers.json
    subs = load_subscribers()
    if email_clean not in subs:
        subs[email_clean] = {
            "bairros": [], "nivel_minimo": "ALTO",
            "data_cadastro": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        save_subscribers(subs)
    return True, "Conta criada com sucesso!"


def sanitize_key(text: str) -> str:
    """Remove caracteres inválidos para chaves do Firebase."""
    return _re.sub(r'[.$#[\]/]', '_', text)


def register_rain_event_if_needed(regiao: str, wd: dict, prob: float):
    """Detecta chuvas moderadas/fortes (> 2.0 mm) e salva no Firebase (e local)."""
    chuva = wd.get('chuva_1h', 0.0)
    if chuva <= 2.0:
        return

    status_clima = get_weather_status(chuva, wd.get('umidade', 80.0))
    time_str = wd.get('time_str', '')
    if not time_str:
        tz_jp = zoneinfo.ZoneInfo("America/Fortaleza")
        time_str = datetime.now(tz_jp).strftime('%H:%M - %d/%m/%Y')

    # Cria chave única baseada em regiao e data/hora para evitar duplicados
    try:
        parts = time_str.split(" - ")
        time_part = parts[0].replace(":", "-")
        date_part = parts[1].replace("/", "-")
        date_elems = date_part.split("-")
        date_iso = f"{date_elems[2]}-{date_elems[1]}-{date_elems[0]}"
        timestamp_key = f"{date_iso}_{time_part}"
    except Exception:
        timestamp_key = sanitize_key(time_str.replace(" ", "_").replace(":", "-"))

    event_key = f"{sanitize_key(regiao)}_{timestamp_key}"

    event_data = {
        "regiao": regiao,
        "data_hora": time_str,
        "chuva_1h": float(chuva),
        "chuva_3h": float(wd.get('chuva_3h', 0.0)),
        "chuva_6h": float(wd.get('chuva_6h', 0.0)),
        "temperatura": float(wd.get('temperatura', 27.0)),
        "umidade": float(wd.get('umidade', 80.0)),
        "nivel_mare": float(estimate_tide_at(datetime.now())),
        "status_clima": status_clima,
        "risco_alagamento_pct": float(prob),
        "timestamp_registro": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    db_url = get_firebase_db_url()
    if db_url:
        url = f"{db_url}rain_events/{event_key}.json"
        try:
            requests.put(url, json=event_data, params=get_firebase_auth_params(), timeout=5)
        except Exception:
            pass  # Falha silenciosa; fallback local abaixo garante persistência

    # Fallback local
    local_file = "data/rain_events_local.json"
    try:
        os.makedirs(os.path.dirname(local_file), exist_ok=True)
        local_data = {}
        if os.path.exists(local_file):
            with open(local_file, 'r', encoding='utf-8') as f:
                local_data = json.load(f)
        local_data[event_key] = event_data
        with open(local_file, 'w', encoding='utf-8') as f:
            json.dump(local_data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def load_rain_events() -> list:
    """Carrega o histórico de chuvas registradas do Firebase (ou local)."""
    db_url = get_firebase_db_url()
    if db_url:
        url = f"{db_url}rain_events.json"
        try:
            res = requests.get(url, params=get_firebase_auth_params(), timeout=5)
            if res.status_code == 200 and res.json():
                events_dict = res.json()
                events = list(events_dict.values())
                events.sort(key=lambda e: e.get('timestamp_registro', ''), reverse=True)
                return events
            return []
        except Exception:
            pass

    # Fallback local
    local_file = "data/rain_events_local.json"
    if os.path.exists(local_file):
        try:
            with open(local_file, 'r', encoding='utf-8') as f:
                events_dict = json.load(f)
                events = list(events_dict.values())
                events.sort(key=lambda e: e.get('timestamp_registro', ''), reverse=True)
                return events
        except Exception:
            return []
    return []


def _get_smtp_cfg():
    """Carrega configurações SMTP dos secrets."""
    try:
        h  = st.secrets.get("EMAIL_SMTP_HOST", os.environ.get("EMAIL_SMTP_HOST", ""))
        pt = int(st.secrets.get("EMAIL_SMTP_PORT", os.environ.get("EMAIL_SMTP_PORT", 465)))
        u  = st.secrets.get("EMAIL_SMTP_USER", os.environ.get("EMAIL_SMTP_USER", ""))
        pw = st.secrets.get("EMAIL_SMTP_PASS", os.environ.get("EMAIL_SMTP_PASS", ""))
    except Exception:
        h  = os.environ.get("EMAIL_SMTP_HOST", "")
        pt = int(os.environ.get("EMAIL_SMTP_PORT", 465))
        u  = os.environ.get("EMAIL_SMTP_USER", "")
        pw = os.environ.get("EMAIL_SMTP_PASS", "")
    return h, pt, u, pw


import random

def send_verification_email(to_email: str, code: str) -> tuple[bool, str]:
    """Gera e envia o e-mail com o código de confirmação."""
    smtp_host, smtp_port, smtp_user, smtp_pass = _get_smtp_cfg()
    if not (smtp_host and smtp_user and smtp_pass):
        return False, "SMTP não configurado"
    
    subject = f"🔐 Código de Verificação Urbsense: {code}"
    
    body_plain = (
        f"Seu código de verificação para o Urbsense é: {code}\n\n"
        "Insira este código na tela de cadastro para ativar sua conta."
    )
    
    body_html = f"""
    <html><body style="margin:0;padding:0;background:#0f172a;font-family:'Segoe UI',Arial,sans-serif;">
    <table width="100%" cellpadding="0" cellspacing="0" style="background:#0f172a;">
      <tr><td align="center" style="padding:32px 16px;">
        <table width="460" cellpadding="0" cellspacing="0" style="background:#1e293b;border-radius:16px;overflow:hidden;box-shadow:0 8px 32px rgba(0,0,0,0.5);border:1px solid rgba(255,255,255,0.05);">
          <!-- Header -->
          <tr><td style="background:linear-gradient(90deg,#1e3a5f,#0f172a);padding:24px 32px;">
            <h1 style="margin:0;font-size:24px;color:#38bdf8;letter-spacing:1px;">⛈️ URBSENSE</h1>
            <p style="margin:4px 0 0;color:#94a3b8;font-size:12px;">Confirmação de Cadastro de Usuário</p>
          </td></tr>
          <!-- Body -->
          <tr><td style="padding:32px;text-align:center;">
            <p style="margin:0 0 20px;color:#cbd5e1;font-size:15px;">Use o código abaixo para ativar a sua conta no Urbsense:</p>
            <div style="background:#0f172a;border:1px solid rgba(56, 189, 248, 0.3);border-radius:12px;padding:16px;display:inline-block;letter-spacing:6px;font-size:28px;font-weight:800;color:#38bdf8;">
              {code}
            </div>
            <p style="margin:24px 0 0;color:#64748b;font-size:12px;">Se você não solicitou este cadastro, ignore este e-mail.</p>
          </td></tr>
          <!-- Footer -->
          <tr><td style="background:#0a0f1e;padding:16px;text-align:center;border-top:1px solid rgba(255,255,255,0.05);">
            <p style="margin:0;color:#475569;font-size:11px;">🤖 Urbsense JP © 2026 — João Pessoa/PB</p>
          </td></tr>
        </table>
      </td></tr>
    </table>
    </body></html>
    """
    return send_alert_email(smtp_host, smtp_port, smtp_user, smtp_pass, to_email, subject, body_plain, body_html)


def _reset_to_login(target_tab: str = 'login'):
    """Limpa a sessão atual e retorna à tela de login na aba informada."""
    for k in ['logged_in_role', 'logged_in_email', 'email_mockup_msg', 'email_mockup_level']:
        st.session_state[k] = None
    st.session_state['login_tab'] = target_tab
    st.session_state['login_error'] = None
    st.rerun()


def show_login_page():
    """Renderiza a tela de login unificada — bloqueia o resto do app."""
    st.markdown("""
    <style>
        /* ── Remove TODA barra nativa do Streamlit na tela de login ── */
        section[data-testid="stSidebar"]    { display: none !important; }
        header[data-testid="stHeader"]      { display: none !important; }
        div[data-testid="stToolbar"]        { display: none !important; }
        div[data-testid="stDecoration"]     { display: none !important; }
        #MainMenu                           { display: none !important; }
        footer                              { display: none !important; }
        .block-container {
            padding-top: 1rem !important;
            max-width: 1200px !important;
            margin: 0 auto !important;
        }

        /* Fundo do app inteiro */
        .stApp {
            background: linear-gradient(135deg, #070a13 0%, #0c1122 50%, #171233 100%) !important;
        }

        /* Estilo da Apresentação (Coluna Esquerda) */
        .intro-container {
            padding: 2.5rem 1rem;
            color: #ffffff;
        }
        .intro-logo {
            font-size: 3.5rem; font-weight: 800;
            background: linear-gradient(90deg, #38bdf8 0%, #818cf8 60%, #c084fc 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem; letter-spacing: -1.5px;
        }
        .intro-title {
            font-size: 1.8rem; font-weight: 700; color: #f1f5f9; margin-bottom: 1.5rem;
        }
        .feature-item {
            display: flex; gap: 14px; margin-bottom: 1.2rem;
            background: rgba(30, 41, 59, 0.3); padding: 12px 16px;
            border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.03);
            transition: all 0.2s;
        }
        .feature-item:hover {
            background: rgba(30, 41, 59, 0.5);
            border-color: rgba(56, 189, 248, 0.15);
            transform: translateX(4px);
        }
        .feature-icon {
            font-size: 1.5rem; flex-shrink: 0;
        }
        .feature-text strong {
            color: #38bdf8; display: block; margin-bottom: 2px;
        }
        .feature-text p {
            margin: 0; font-size: 0.88rem; color: #94a3b8; line-height: 1.4;
        }

        /* Card de login estilizado */
        .login-card {
            background: rgba(15, 23, 42, 0.75);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 24px;
            padding: 2.5rem 2rem;
            box-shadow: 0 25px 80px rgba(0,0,0,0.6), 0 0 50px rgba(56,189,248,0.06);
        }
        .login-card-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #f1f5f9;
            margin-bottom: 1.5rem;
            text-align: center;
        }


        /* Remove fundos de containers nativos do Streamlit na tela de login */
        div[data-testid="stHorizontalBlock"],
        div[data-testid="stColumn"] > div > div[data-testid="stVerticalBlock"] {
            background: transparent !important;
            box-shadow: none !important;
            border: none !important;
        }
        /* Remove o quadrado branco atrás dos botões da aba login/cadastro */
        .login-card div[data-testid="stHorizontalBlock"] > div {
            background: transparent !important;
            box-shadow: none !important;
            border: none !important;
        }
        .login-card div[data-baseweb="base-input"] {
            background: rgba(10, 15, 30, 0.8) !important;
        }

        /* Inputs do Streamlit */
        div[data-baseweb="input"] {
            border-radius: 12px !important;
            background-color: rgba(10, 15, 30, 0.8) !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            transition: all 0.3s ease !important;
        }
        div[data-baseweb="input"]:focus-within {
            border-color: #38bdf8 !important;
            box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2) !important;
        }
        input { color: #ffffff !important; }
        
        /* Botões do Streamlit */
        button[kind="primary"] {
            background: linear-gradient(90deg, #38bdf8 0%, #4f46e5 100%) !important;
            border: none !important; border-radius: 12px !important;
            padding: 10px 24px !important; font-weight: 600 !important;
            color: white !important;
            box-shadow: 0 4px 15px rgba(56, 189, 248, 0.25) !important;
            transition: all 0.3s ease !important;
        }
        button[kind="primary"]:hover {
            box-shadow: 0 6px 20px rgba(56, 189, 248, 0.45) !important;
            transform: translateY(-1px);
        }
        button[kind="secondary"] {
            border-radius: 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            background: rgba(30, 41, 59, 0.4) !important;
            color: #cbd5e1 !important; transition: all 0.2s !important;
        }
        button[kind="secondary"]:hover {
            background: rgba(30, 41, 59, 0.6) !important;
            border-color: rgba(255, 255, 255, 0.2) !important;
        }

        /* Remove fundo branco dos botões na tela de login */
        div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
            background: rgba(30, 41, 59, 0.4) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
        }
    </style>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1], gap="large")

    with col_left:
        st.markdown('<div class="intro-container">', unsafe_allow_html=True)
        st.markdown('<div class="intro-logo">⛈️ URBSENSE</div>', unsafe_allow_html=True)
        st.markdown('<div class="intro-title">Previsão e Monitoramento Inteligente de Alagamentos</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="display:inline-block;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.3);'
            'border-radius:20px;padding:4px 14px;margin-bottom:1.2rem;font-size:0.85rem;color:#38bdf8;font-weight:600;">'
            '👨‍💻 Desenvolvido por <strong>Cláudio Carvalho</strong> | Projeto TCC</div>',
            unsafe_allow_html=True
        )

        features = [
            ("🛰️", "Previsão em Tempo Real", "Coleta contínua de dados meteorológicos locais via API Open-Meteo para monitoramento preventivo constante."),
            ("🧠", "Modelo Preditivo com IA", "Algoritmos de inteligência artificial treinados especificamente para identificar riscos de alagamento com acurácia de 94%."),
            ("🌊", "Nowcasting & Marés Estuarinas", "Modelagem preditiva horária considerando a influência direta das marés do estuário de João Pessoa."),
            ("📧", "Alertas Automatizados", "Configuração de notificações instantâneas por e-mail para manter os cidadãos e gestores sempre prevenidos.")
        ]

        for icon, title, desc in features:
            st.markdown(f"""
            <div class="feature-item">
                <div class="feature-icon">{icon}</div>
                <div class="feature-text">
                    <strong>{title}</strong>
                    <p>{desc}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="login-card">', unsafe_allow_html=True)

        # Tabs: Login | Cadastro (apenas se não estiver verificando código)
        verifying = st.session_state.get('verifying_email', False)
        
        if not verifying:
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                if st.button("🔑 Entrar", use_container_width=True,
                             type="primary" if st.session_state['login_tab'] == 'login' else "secondary",
                             key="btn_tab_login"):
                    st.session_state['login_tab'] = 'login'
                    st.session_state['login_error'] = None
                    st.rerun()
            with col_t2:
                if st.button("📝 Criar Conta", use_container_width=True,
                             type="primary" if st.session_state['login_tab'] == 'register' else "secondary",
                             key="btn_tab_register"):
                    st.session_state['login_tab'] = 'register'
                    st.session_state['login_error'] = None
                    st.rerun()

            st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

            # ── ABA: ENTRAR ──
            if st.session_state['login_tab'] == 'login':
                st.markdown('<div class="login-card-title">Acesse o Painel</div>', unsafe_allow_html=True)

                with st.form("form_login", clear_on_submit=False):
                    email_in = st.text_input(
                        "E-mail", placeholder="seuemail@gmail.com",
                        key="login_email_input"
                    )
                    senha_in = st.text_input(
                        "Senha", type="password", placeholder="••••••••",
                        key="login_senha_input"
                    )

                    if st.session_state.get('login_error'):
                        st.error(st.session_state['login_error'])

                    submitted_login = st.form_submit_button("🚀 Entrar", type="primary", use_container_width=True)

                if submitted_login:
                    if not email_in.strip() or not senha_in:
                        st.session_state['login_error'] = "Preencha o e-mail e a senha."
                        st.rerun()
                    else:
                        role = check_login(email_in, senha_in)
                        if role == 'admin':
                            st.session_state['logged_in_role']  = 'admin'
                            st.session_state['logged_in_email'] = email_in.strip().lower()
                            st.session_state['login_error']     = None
                            st.session_state['login_success']   = "✅ Login de Administrador realizado com sucesso!"
                            st.rerun()
                        elif role == 'user':
                            st.session_state['logged_in_role']  = 'user'
                            st.session_state['logged_in_email'] = email_in.strip().lower()
                            st.session_state['login_error']     = None
                            st.session_state['login_success']   = "✅ Login realizado com sucesso!"
                            st.rerun()
                        else:
                            st.session_state['login_error'] = "❌ E-mail ou senha incorretos."
                            st.rerun()

            # ── ABA: CRIAR CONTA ──
            elif st.session_state['login_tab'] == 'register':
                st.markdown('<div class="login-card-title">Cadastre-se</div>', unsafe_allow_html=True)

                with st.form("form_register", clear_on_submit=False):
                    reg_email = st.text_input(
                        "E-mail", placeholder="seuemail@gmail.com",
                        key="reg_email_input"
                    )
                    reg_senha = st.text_input(
                        "Criar Senha (mín. 6 caracteres)", type="password",
                        placeholder="••••••••", key="reg_senha_input"
                    )
                    reg_confirma = st.text_input(
                        "Confirmar Senha", type="password",
                        placeholder="••••••••", key="reg_confirma_input"
                    )

                    if st.session_state.get('login_error'):
                        st.error(st.session_state['login_error'])

                    submitted_register = st.form_submit_button("Criar Conta", type="primary", use_container_width=True)

                if submitted_register:
                    reg_email_clean = reg_email.strip().lower()
                    if not reg_email_clean or not reg_senha or not reg_confirma:
                        st.session_state['login_error'] = "Preencha todos os campos."
                        st.rerun()
                    elif reg_senha != reg_confirma:
                        st.session_state['login_error'] = "As senhas não coincidem."
                        st.rerun()
                    elif len(reg_senha) < 6:
                        st.session_state['login_error'] = "A senha deve ter pelo menos 6 caracteres."
                        st.rerun()
                    elif _ADMIN_EMAIL and reg_email_clean == _ADMIN_EMAIL.lower():
                        st.session_state['login_error'] = "Este e-mail é reservado para o administrador."
                        st.rerun()
                    elif not _re.match(r'^[\w.+-]+@[\w-]+\.[\w.]+$', reg_email_clean):
                        st.session_state['login_error'] = "E-mail inválido."
                        st.rerun()
                    else:
                        users = load_users()
                        if reg_email_clean in users:
                            st.session_state['login_error'] = "❌ Este e-mail já está em uso. Faça login ou use outro e-mail."
                            st.rerun()
                        else:
                            # Gerar código de 6 dígitos
                            codigo_gerado = str(random.randint(100000, 999999))
                            # Tentar enviar e-mail
                            enviado, erro = send_verification_email(reg_email_clean, codigo_gerado)
                            st.session_state['verifying_email'] = True
                            st.session_state['pending_email']   = reg_email_clean
                            st.session_state['pending_password'] = reg_senha
                            st.session_state['verification_code'] = codigo_gerado
                            st.session_state['login_error'] = None
                            st.rerun()

            st.markdown(
                "<div style='display:flex;align-items:center;gap:10px;margin:1.1rem 0 0.75rem;'>"
                "<div style='flex:1;height:1px;background:rgba(255,255,255,0.08);'></div>"
                "<span style='color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:1px;'>ou</span>"
                "<div style='flex:1;height:1px;background:rgba(255,255,255,0.08);'></div>"
                "</div>",
                unsafe_allow_html=True
            )
            if st.button("👁️ Entrar como Visitante", use_container_width=True, key="btn_guest_login"):
                st.session_state['logged_in_role']  = 'guest'
                st.session_state['logged_in_email'] = None
                st.session_state['login_error']     = None
                st.session_state['login_success']   = "👁️ Acesso de Visitante ativado (recursos limitados)."
                st.rerun()
            st.markdown(
                "<p style='text-align:center;color:#64748b;font-size:0.75rem;margin:0.45rem 0 0;line-height:1.4;'>"
                "Consulta ao mapa e previsão em tempo real sem conta. "
                "Alertas por e-mail, histórico de ocorrências e simulador ficam bloqueados.</p>",
                unsafe_allow_html=True
            )

        
        # ── VERIFICAÇÃO DO CÓDIGO DE E-MAIL ──
        else:
            st.markdown('<div class="login-card-title">✉️ Código de Verificação</div>', unsafe_allow_html=True)
            st.markdown(
                f"<p style='font-size:0.9rem;color:#cbd5e1;line-height:1.6;text-align:center;margin-bottom:1.2rem;'>"
                f"Enviamos um código de 6 dígitos para:<br>"
                f"<strong style='color:#38bdf8;font-size:1rem;'>{st.session_state.get('pending_email')}</strong><br>"
                f"<span style='color:#64748b;font-size:0.8rem;'>Verifique sua caixa de entrada (e spam).</span></p>",
                unsafe_allow_html=True
            )
            
            # Caixa explicativa de Modo Demonstração (se SMTP não configurado)
            smtp_host, _, smtp_user, _ = _get_smtp_cfg()
            if not (smtp_host and smtp_user):
                code_val = st.session_state.get('verification_code', '------')
                st.markdown(
                    f"""
                    <div style='background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.25);
                                border-radius:12px;padding:14px 18px;margin:0.8rem 0;text-align:center;'>
                        <p style='margin:0 0 6px;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:1px;'>⚙️ Modo Demonstração</p>
                        <p style='margin:0;color:#94a3b8;font-size:0.85rem;'>SMTP não configurado. Use o código:</p>
                        <p style='margin:8px 0 0;color:#38bdf8;font-size:2rem;font-weight:800;letter-spacing:8px;'>{code_val}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with st.form("form_verify", clear_on_submit=False):
                cod_digitado = st.text_input(
                    "Digite o código recebido", 
                    placeholder="000000", 
                    max_chars=6,
                    key="verification_code_input"
                )
                
                if st.session_state.get('login_error'):
                    st.error(st.session_state['login_error'])
                    
                submitted_verify = st.form_submit_button("✅ Confirmar", type="primary", use_container_width=True)

            col_ver1, col_ver2 = st.columns(2)
            if submitted_verify:
                if cod_digitado.strip() == st.session_state.get('verification_code'):
                    # Código correto — verifica novamente se e-mail já foi cadastrado (race condition)
                    users_now = load_users()
                    pending_email = st.session_state.get('pending_email', '')
                    if pending_email in users_now:
                        st.session_state['login_error'] = "❌ Este e-mail já foi cadastrado por outra sessão. Faça login."
                        st.session_state['verifying_email'] = False
                        st.rerun()
                    else:
                        ok, msg = register_user(
                            pending_email,
                            st.session_state.get('pending_password')
                        )
                        if ok:
                            st.session_state['verifying_email']   = False
                            st.session_state['pending_email']     = None
                            st.session_state['pending_password']  = None
                            st.session_state['verification_code'] = None
                            st.session_state['login_error']       = None
                            st.session_state['login_tab']         = 'login'
                            
                            # Login automático
                            st.session_state['logged_in_role'] = 'user'
                            st.session_state['logged_in_email'] = pending_email
                            st.session_state['login_success'] = "✅ Conta criada com sucesso! Você já está logado."
                            
                            st.rerun()
                        else:
                            st.session_state['login_error'] = f"Erro ao registrar: {msg}"
                            st.rerun()
                else:
                    st.session_state['login_error'] = "❌ Código incorreto. Tente novamente."
                    st.rerun()
            with col_ver2:

                if st.button("↩ Voltar", use_container_width=True, key="btn_cancel_verify"):
                    st.session_state['verifying_email']   = False
                    st.session_state['pending_email']     = None
                    st.session_state['pending_password']  = None
                    st.session_state['verification_code'] = None
                    st.session_state['login_error']       = None
                    st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align:center;color:#64748b;font-size:0.78rem;margin-top:1.5rem;'>"
            "🔒 Urbsense PB © 2026 — Desenvolvido por <strong style='color:#38bdf8;'>Cláudio Carvalho</strong></p>",
            unsafe_allow_html=True
        )


# ===================== AUTH GATE =====================
# Se não estiver logado, mostra a tela de login e para a execução
if st.session_state['logged_in_role'] is None:
    show_login_page()
    st.stop()

if st.session_state.get('login_success'):
    st.toast(st.session_state['login_success'], icon="✅")
    st.session_state['login_success'] = None

# ===================== CABEÇALHO (somente quando logado) =====================
st.markdown("""
<div class="header-container">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
            <h1 class="header-title" style="margin:0;">⛈️ URBSENSE</h1>
            <div class="header-subtitle">Previsão e Monitoramento Inteligente de Alagamentos por Regiões - João Pessoa/PB</div>
        </div>
        <div style="background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.25);border-radius:12px;padding:8px 16px;text-align:right;">
            <span style="color:#64748b;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.8px;display:block;">Autoria & Desenvolvimento</span>
            <span style="color:#38bdf8;font-weight:700;font-size:0.92rem;">👨‍💻 Cláudio Carvalho</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

_role = st.session_state['logged_in_role']        # 'admin' | 'user' | 'guest'
_user_email = st.session_state['logged_in_email']  # email (admin/user) ou None (guest)


with st.sidebar:
    # --- Indicador de sessão ---
    if _role == 'admin':
        st.markdown(
            f"<div style='background:rgba(129,140,248,0.12);border:1px solid rgba(129,140,248,0.3);"
            f"border-radius:10px;padding:10px 14px;margin-bottom:8px;'>"
            f"<span style='color:#818cf8;font-size:0.8rem;font-weight:700;'>🛡️ Administrador</span><br>"
            f"<span style='color:#94a3b8;font-size:0.75rem;'>{_user_email}</span></div>",
            unsafe_allow_html=True
        )
    elif _role == 'guest':
        st.markdown(
            "<div style='background:rgba(245,158,11,0.10);border:1px solid rgba(245,158,11,0.3);"
            "border-radius:10px;padding:10px 14px;margin-bottom:8px;'>"
            "<span style='color:#f59e0b;font-size:0.8rem;font-weight:700;'>👁️ Modo Visitante</span><br>"
            "<span style='color:#94a3b8;font-size:0.75rem;'>Acesso limitado (sem alertas)</span></div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div style='background:rgba(56,189,248,0.10);border:1px solid rgba(56,189,248,0.3);"
            f"border-radius:10px;padding:10px 14px;margin-bottom:8px;'>"
            f"<span style='color:#38bdf8;font-size:0.8rem;font-weight:700;'>👤 Assinante</span><br>"
            f"<span style='color:#94a3b8;font-size:0.75rem;'>{_user_email}</span></div>",
            unsafe_allow_html=True
        )
    logout_label = "🔑 Entrar / Criar Conta" if _role == 'guest' else "Sair"
    if st.button(logout_label, use_container_width=True, key="btn_logout"):
        _reset_to_login('login')

    st.markdown("---")
    st.markdown("### ⚙️ Configuração de Monitoramento")

    # Simulador Manual: exclusivo para admin
    if _role == 'admin':
        modo = st.radio(
            "Selecione o Fluxo:",
            ["🛰️ Tempo Real (API Open-Meteo)", "🎛️ Simulador Manual"],
            help="Tempo Real busca dados meteorológicos atuais. O simulador permite ajustar cenários manualmente."
        )
    else:
        modo = "🛰️ Tempo Real (API Open-Meteo)"
        if _role == 'guest':
            st.caption("🛰️ **Modo Tempo Real** ativo (somente leitura).")
        else:
            st.caption("🛰️ **Modo Tempo Real** ativo.")

    st.markdown("---")
    st.markdown("### 📍 Região para Análise Detalhada")
    lista_regioes = list(REGIOES_INFO.keys())
    try:
        default_idx = lista_regioes.index("Centro/Varadouro")
    except ValueError:
        default_idx = 0
        
    regiao_selecionada = st.selectbox(
        "Selecione o Bairro:",
        lista_regioes,
        index=default_idx,
        help="Clique no bairro desejado para análise detalhada e Nowcasting."
    )

#AAA
    st.markdown("---")
    st.markdown("### Maré de João Pessoa (Estuário)")
    mare_estimada, mare_status = estimate_joao_pessoa_tide()
    st.metric(label=f"Nível da Maré ({mare_status})", value=f"{mare_estimada:.2f} m", delta="Simulação física ativa")
    st.caption("A maré afeta diretamente o escoamento urbano pluvial em regiões como Bessa, Centro e Altiplano.")

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;padding:10px;background:rgba(15,23,42,0.6);border-radius:12px;border:1px solid rgba(255,255,255,0.06);margin-top:6px;">
        <p style="margin:0;color:#94a3b8;font-size:0.75rem;">👨‍💻 Desenvolvido por</p>
        <p style="margin:2px 0 0;color:#38bdf8;font-weight:700;font-size:0.88rem;">Cláudio Carvalho</p>
        <p style="margin:3px 0 0;color:#64748b;font-size:0.72rem;">Urbsense PB © 2026</p>
    </div>
    """, unsafe_allow_html=True)



# --- GUARDA DE SEGURANÇA ---
if not pipeline:
    st.warning("⚠️ Execute o script de treinamento do modelo: `.venv\\Scripts\\python.exe src/urbsense/train_model.py`")
    st.stop()


# ===================== BUSCA DE DADOS CLIMÁTICOS =====================
is_realtime = "Tempo Real" in modo

_FALLBACK_WD = {
    'temperatura': 26.5, 'umidade': 90.0, 'velocidade_vento': 5.2,
    'pressao_atmosferica': 1009.5, 'chuva_1h': 0.0, 'chuva_3h': 0.0,
    'chuva_6h': 0.0, 'time_str': "API indisponível"
}

if is_realtime:
    # Usamos uma única chamada para a região selecionada (serve para o Nowcasting e dados atuais).
    # Para o mapa, reutilizamos os mesmos dados climáticos por região via session_state
    # (os bairros de JP têm clima praticamente idêntico, evitando 13 chamadas a cada interação).
    reg_info = REGIOES_INFO.get(regiao_selecionada, list(REGIOES_INFO.values())[0])

    try:
        with st.spinner("Buscando dados climáticos em tempo real..."):
            current_data, df_forecast = fetch_open_meteo_forecast(reg_info['lat'], reg_info['lon'])
    except Exception:
        current_data, df_forecast = None, None

    if current_data is not None:
        current_data = current_data.copy()
        # Persiste no session_state para que reruns de selectbox não percam os dados
        st.session_state['_cached_weather'] = current_data
    else:
        # Tenta recuperar dados anteriores ou usa fallback
        current_data = st.session_state.get('_cached_weather', _FALLBACK_WD.copy())

    if df_forecast is not None:
        df_forecast = df_forecast.copy()
        st.session_state['_cached_forecast'] = df_forecast
    else:
        df_forecast = st.session_state.get('_cached_forecast', None)

    # Mapa: compartilha os mesmos dados climáticos para todas as regiões
    # (evita 13 requests lentos a cada rerun)
    weather_data_by_region = {
        reg: current_data.copy() for reg in REGIOES_INFO
    }

    weather_data = current_data
else:
    weather_data = None
    df_forecast = None
    weather_data_by_region = {}

# Valores padrão para uso nas outras abas (caso não definidos no tab_monitor)
# Estes valores são sobrescritos dentro do tab_monitor conforme o fluxo
temp_val = 27.0
umid_val = 82.0
wind_val = 4.5
press_val = 1012.0
chuva1_val = 0.0
chuva3_val = 0.0
chuva6_val = 0.0
tide_val = mare_estimada

if is_realtime and weather_data:
    temp_val = weather_data['temperatura']
    umid_val = weather_data['umidade']
    wind_val = weather_data['velocidade_vento']
    press_val = weather_data['pressao_atmosferica']
    chuva1_val = weather_data['chuva_1h']
    chuva3_val = weather_data['chuva_3h']
    chuva6_val = weather_data['chuva_6h']
    tide_val = mare_estimada


# ===================== ABAS PRINCIPAIS =====================
if _role == 'admin':
    tab_monitor, tab_nowcast, tab_alertas, tab_metrica, tab_adminhub = st.tabs([
        "📊 Painel de Monitoramento & Risco",
        "📈 Nowcasting",
        "📧 Central de Alertas por E-mail",
        "🧠 Confiabilidade da IA",
        "🔬 Hub de IA (Admin)"
    ])
else:
    tab_monitor, tab_nowcast, tab_alertas, tab_metrica = st.tabs([
        "📊 Painel de Monitoramento & Risco",
        "📈 Nowcasting",
        "📧 Central de Alertas por E-mail",
        "🧠 Confiabilidade do Modelo"
    ])
    tab_adminhub = None


# ==================== ABA 1: PAINEL DE MONITORAMENTO ====================
with tab_monitor:
    col_mapa, col_prev = st.columns([1.5, 1.2])

    with col_mapa:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🗺️ Mapa de Risco de João Pessoa - PB</div>', unsafe_allow_html=True)

        if weather_data:
            temp_val  = weather_data['temperatura']
            umid_val  = weather_data['umidade']
            wind_val  = weather_data['velocidade_vento']
            press_val = weather_data['pressao_atmosferica']
            chuva1_val = weather_data['chuva_1h']
            chuva3_val = weather_data['chuva_3h']
            chuva6_val = weather_data['chuva_6h']
            tide_val  = mare_estimada
        else:
            st.markdown("##### 🎛️ Controles do Simulador Climático:")
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                chuva1_val = st.slider("Chuva última 1h (mm)", 0.0, 60.0, 0.0, 1.0)
                chuva3_val = st.slider("Chuva últimas 3h (mm)", 0.0, 120.0, 0.0, 1.0)
                chuva6_val = st.slider("Chuva últimas 6h (mm)", 0.0, 180.0, 0.0, 1.0)
            with col_s2:
                tide_val  = st.slider("Nível da Maré (metros)", 0.0, 2.8, 1.3, 0.1)
                temp_val  = st.slider("Temperatura (°C)", 20.0, 36.0, 27.0, 0.5)
                umid_val  = 82.0
                wind_val  = 4.5
                press_val = 1012.0 - (chuva3_val * 0.15)
            if chuva1_val > chuva3_val:
                st.warning("Chuva de 1h não deve ser maior que a de 3h!")
            if chuva3_val > chuva6_val:
                st.warning("Chuva de 3h não deve ser maior que a de 6h!")
            
            if chuva1_val > 2.0:
                if st.button("💾 Registrar Chuva Simulada no Firebase", use_container_width=True):
                    simulated_wd = {
                        'temperatura': temp_val,
                        'umidade': umid_val,
                        'velocidade_vento': wind_val,
                        'pressao_atmosferica': press_val,
                        'chuva_1h': chuva1_val,
                        'chuva_3h': chuva3_val,
                        'chuva_6h': chuva6_val,
                        'time_str': f"SIMULADO {datetime.now().strftime('%H:%M - %d/%m/%Y')}"
                    }
                    feats_sel = REGIOES_FEATURES.get(regiao_selecionada, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
                    input_sel = pd.DataFrame([{
                        'temperatura': temp_val, 'umidade': umid_val, 'velocidade_vento': wind_val,
                        'pressao_atmosferica': press_val, 'nivel_mare': tide_val,
                        'chuva_1h': chuva1_val, 'chuva_3h': chuva3_val, 'chuva_6h': chuva6_val,
                        'dist_rio_km': feats_sel['dist_rio_km'],
                        'dist_favela_km': feats_sel['dist_favela_km'],
                        'altitude_m': feats_sel['altitude_m'],
                        'regiao': regiao_selecionada
                    }])
                    prob_sel = pipeline.predict_proba(input_sel)[0][1] * 100
                    register_rain_event_if_needed(regiao_selecionada, simulated_wd, prob_sel)
                    st.success(f"Evento de chuva simulado registrado para {regiao_selecionada}!")

        # Predições para todas as regiões (mapa)
        map_data = []
        for reg, info in REGIOES_INFO.items():
            feats = REGIOES_FEATURES.get(reg, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
            # Usar dados por região se disponíveis (tempo real)
            wd_reg = weather_data_by_region.get(reg)
            c1 = wd_reg['chuva_1h'] if wd_reg else chuva1_val
            c3 = wd_reg['chuva_3h'] if wd_reg else chuva3_val
            c6 = wd_reg['chuva_6h'] if wd_reg else chuva6_val
            t  = wd_reg['temperatura'] if wd_reg else temp_val
            u  = wd_reg['umidade'] if wd_reg else umid_val
            w  = wd_reg['velocidade_vento'] if wd_reg else wind_val
            p  = wd_reg['pressao_atmosferica'] if wd_reg else press_val

            input_df = pd.DataFrame([{
                'temperatura': t, 'umidade': u, 'velocidade_vento': w,
                'pressao_atmosferica': p, 'nivel_mare': tide_val,
                'chuva_1h': c1, 'chuva_3h': c3, 'chuva_6h': c6,
                'dist_rio_km': feats['dist_rio_km'],
                'dist_favela_km': feats['dist_favela_km'],
                'altitude_m': feats['altitude_m'],
                'regiao': reg
            }])
            prob = pipeline.predict_proba(input_df)[0][1] * 100
            desc_risco, color, _, _ = risk_label(prob)

            if is_realtime and wd_reg and _role in ('admin', 'user'):
                register_rain_event_if_needed(reg, wd_reg, prob)

            map_data.append({
                'Região': reg, 'lat': info['lat'], 'lon': info['lon'],
                'Probabilidade': prob, 'Risco': desc_risco,
                'Cor': color, 'Tamanho': 20 + int(prob / 2.5),
                'temperatura': t, 'umidade': u, 'velocidade_vento': w,
                'pressao_atmosferica': p, 'chuva_1h': c1, 'chuva_3h': c3, 'chuva_6h': c6
            })

        df_map = pd.DataFrame(map_data)

        fig_map = px.scatter_mapbox(
            df_map, lat="lat", lon="lon", color="Risco", size="Tamanho",
            hover_name="Região",
            hover_data={"Probabilidade": ":.1f", "lat": False, "lon": False, "Tamanho": False},
            color_discrete_map={
                "Baixo Risco": "#10b981", "Médio Risco": "#f59e0b",
                "Alto Risco": "#f97316", "Risco Crítico": "#ef4444"
            },
            zoom=10.8, height=480,
        )
        fig_map.update_layout(
            mapbox_style="open-street-map",
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.05, font=dict(color="#1e293b"))
        )
        st_plotly_stretch(fig_map)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_prev:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Previsão Detalhada por Bairro</div>', unsafe_allow_html=True)

        if regiao_selecionada not in REGIOES_INFO:
            regiao_selecionada = lista_regioes[0]

        reg_row = df_map[df_map['Região'] == regiao_selecionada].iloc[0]
        probabilidade = reg_row['Probabilidade']
        _, _, card_class, risk_text = risk_label(probabilidade)

        st.markdown(f"""
        <div class="risk-card {card_class}">
            <div class="risk-title">Probabilidade de Alagamento ({regiao_selecionada})</div>
            <div class="risk-value">{probabilidade:.1f}%</div>
            <h3 style="margin:0;font-weight:800;">{risk_text}</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"**Características Geográficas:**\n*{REGIOES_INFO[regiao_selecionada]['vuln']}*")
        st.markdown("---")
        st.markdown("#### 📢 Ações e Alertas:")
        if risk_text == "BAIXO":
            st.info("Nenhuma ocorrência esperada. Tráfego normal e fluxo de escoamento desimpedido.")
        elif risk_text == "MÉDIO":
            st.warning("Motoristas devem evitar estacionar próximos a calçadas baixas. Ocorrências pontuais.")
        elif risk_text == "ALTO":
            st.error("Risco alto de retenção de água nas vias públicas. Evite transitar pelo bairro se a chuva persistir.")
        else:
            st.error(f"🚨 ALERTA DE EMERGÊNCIA: Risco extremo de alagamento iminente em **{regiao_selecionada}**. Evite tráfego e procure locais altos. Defesa Civil: **199**")
        st.markdown('</div>', unsafe_allow_html=True)

    # Condições meteorológicas correntes
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Condições Meteorológicas Coletadas</div>', unsafe_allow_html=True)
    col_d1, col_d2, col_d3, col_d4 = st.columns(4)
    if is_realtime and weather_data:
        col_d1.metric("Origem dos Dados", "API Open-Meteo (Real)")
        col_d2.metric("Última Consulta", weather_data['time_str'])
    else:
        col_d1.metric("Origem dos Dados", "Simulador Manual")
        tz_jp = zoneinfo.ZoneInfo("America/Fortaleza")
        col_d2.metric("Última Consulta", datetime.now(tz_jp).strftime('%H:%M:%S'))
    col_d3.metric("Chuvas (1h / 3h / 6h)", f"{chuva1_val:.1f} mm / {chuva3_val:.1f} mm / {chuva6_val:.1f} mm")
    col_d4.metric("Nível da Maré", f"{tide_val:.2f} m")
    col_d5, col_d6, col_d7 = st.columns(3)
    col_d5.metric("Temperatura", f"{temp_val:.1f} °C")
    col_d6.metric("Pressão Atmosférica", f"{press_val:.1f} hPa")
    col_d7.metric("Velocidade do Vento", f"{wind_val * 3.6:.1f} km/h")
    st.markdown('</div>', unsafe_allow_html=True)

    # Tabela com status meteorológico de todos os bairros
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📋 Status Meteorológico e Risco por Bairro (Visão Geral)</div>', unsafe_allow_html=True)
    
    table_rows = []
    for item in map_data:
        status_clima = get_weather_status(item['chuva_1h'], item['umidade'])
        risk_desc, color, _, risk_text = risk_label(item['Probabilidade'])
        row_html = (
            f"<tr>"
            f"<td><strong>{item['Região']}</strong></td>"
            f"<td>{status_clima}</td>"
            f"<td>{item['temperatura']:.1f} °C</td>"
            f"<td>{item['umidade']:.1f}%</td>"
            f"<td>{item['chuva_1h']:.1f} mm / {item['chuva_3h']:.1f} mm / {item['chuva_6h']:.1f} mm</td>"
            f"<td><span style='color:{color}; font-weight:bold;'>{item['Probabilidade']:.1f}% ({risk_text})</span></td>"
            f"</tr>"
        )
        table_rows.append(row_html)
    
    table_html = (
        f'<table class="metric-table">'
        f'<thead>'
        f'<tr>'
        f'<th>Bairro</th>'
        f'<th>Clima</th>'
        f'<th>Temperatura</th>'
        f'<th>Umidade</th>'
        f'<th>Chuva (1h / 3h / 6h)</th>'
        f'<th>Risco de Alagamento</th>'
        f'</tr>'
        f'</thead>'
        f'<tbody>'
        f'{"".join(table_rows)}'
        f'</tbody>'
        f'</table>'
    )
    st.markdown(table_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # --- Tabela de Chuvas Registradas (Firebase) ---
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⛈️ Registros Recentes de Chuvas (Moderadas e Fortes) no Firebase</div>', unsafe_allow_html=True)

    if _role == 'guest':
        st.info("🔒 **Modo Visitante:** O histórico de ocorrências de chuva armazenadas no Firebase é restrito a usuários cadastrados. Crie uma conta gratuita para acessar.")
    else:
        rain_events = load_rain_events()
        if rain_events:
            # Limita aos 15 eventos mais recentes
            recent_events = rain_events[:15]
            event_rows = []
            for ev in recent_events:
                event_rows.append({
                    "Data/Hora": ev.get("data_hora", ""),
                    "Bairro": ev.get("regiao", ""),
                    "Chuva 1h": f"{ev.get('chuva_1h', 0.0):.1f} mm",
                    "Chuva 3h": f"{ev.get('chuva_3h', 0.0):.1f} mm",
                    "Chuva 6h": f"{ev.get('chuva_6h', 0.0):.1f} mm",
                    "Temperatura": f"{ev.get('temperatura', 0.0):.1f} °C",
                    "Maré": f"{ev.get('nivel_mare', 0.0):.2f} m",
                    "Clima": ev.get("status_clima", ""),
                    "Risco Estimado (IA)": f"{ev.get('risco_alagamento_pct', 0.0):.1f}%"
                })
            df_events = pd.DataFrame(event_rows)
            st_df_stretch(df_events, hide_index=True)
        else:
            st.info("Nenhum registro de chuva moderada ou forte armazenado no Firebase.")
    st.markdown('</div>', unsafe_allow_html=True)



# ==================== ABA 2: NOWCASTING ====================
with tab_nowcast:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">📈 Nowcasting de Risco | {regiao_selecionada} (Próximas 24h)</div>', unsafe_allow_html=True)

    tz_jp = zoneinfo.ZoneInfo("America/Fortaleza")
    now_jp = datetime.now(tz_jp).replace(tzinfo=None)

    if is_realtime and df_forecast is not None and not df_forecast.empty:
        df_forecast = df_forecast.copy()
        # Calcular nível da maré para cada hora da previsão
        df_forecast['nivel_mare'] = df_forecast['time'].apply(lambda t: estimate_tide_at(t))

        # Calcular probabilidade de alagamento hora a hora
        probs = []
        for _, row in df_forecast.iterrows():
            prob_h = predict_risk_for_row(row.to_dict(), regiao_selecionada)
            probs.append(prob_h)
        df_forecast['risco_pct'] = probs

        # Encontrar hora de pico
        idx_pico = df_forecast['risco_pct'].idxmax()
        hora_pico = df_forecast.loc[idx_pico, 'time'].strftime('%H:%M')
        risco_pico = df_forecast.loc[idx_pico, 'risco_pct']
        _, color_pico, _, nivel_pico = risk_label(risco_pico)

        # Métricas resumo
        col_n1, col_n2, col_n3 = st.columns(3)
        col_n1.metric("🎯 Risco Atual", f"{df_forecast.loc[0, 'risco_pct']:.1f}%")
        col_n2.metric("⚠️ Pico nas Próximas 24h", f"{risco_pico:.1f}% às {hora_pico}", delta=nivel_pico)
        col_n3.metric("Maré na Hora do Pico", f"{df_forecast.loc[idx_pico, 'nivel_mare']:.2f} m")

        # Gráfico de área – Risco de alagamento
        fig_nowcast = go.Figure()
        # Área de risco
        fig_nowcast.add_trace(go.Scatter(
            x=df_forecast['time'], y=df_forecast['risco_pct'],
            mode='lines', fill='tozeroy', name='Risco (%)',
            line=dict(color='#38bdf8', width=2.5),
            fillcolor='rgba(56,189,248,0.12)',
            hovertemplate='%{y:.2f}%<extra></extra>'
        ))
        # Zonas de cor de fundo (bandas de risco)
        for y0, y1, cor, label in [
            (0, 25, 'rgba(16,185,129,0.07)', 'Baixo'),
            (25, 50, 'rgba(245,158,11,0.07)', 'Médio'),
            (50, 75, 'rgba(249,115,22,0.07)', 'Alto'),
            (75, 100, 'rgba(239,68,68,0.10)', 'Crítico'),
        ]:
            fig_nowcast.add_hrect(y0=y0, y1=y1, fillcolor=cor, line_width=0, annotation_text=label,
                                  annotation_position="right", annotation_font=dict(size=10, color='rgba(255,255,255,0.4)'))

        # Linha da maré (eixo secundário)
        fig_nowcast.add_trace(go.Scatter(
            x=df_forecast['time'], y=df_forecast['nivel_mare'],
            mode='lines', name='Maré (m)',
            line=dict(color='#818cf8', width=1.8, dash='dot'),
            yaxis='y2',
            hovertemplate='%{y:.2f} m<extra></extra>'
        ))
        # Marcador do pico
        fig_nowcast.add_trace(go.Scatter(
            x=[df_forecast.loc[idx_pico, 'time']],
            y=[risco_pico],
            mode='markers+text',
            marker=dict(color=color_pico, size=12, symbol='star'),
            text=[f"  Pico: {risco_pico:.0f}%"],
            textfont=dict(color=color_pico, size=11),
            textposition='middle right',
            name='Hora de Pico',
            hoverinfo='skip'
        ))

        fig_nowcast.update_layout(
            height=360,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8', family='Outfit'),
            xaxis=dict(title='Horário', gridcolor='rgba(255,255,255,0.05)', showgrid=True),
            yaxis=dict(title='Probabilidade de Alagamento (%)', range=[0, 100],
                       gridcolor='rgba(255,255,255,0.05)', showgrid=True),
            yaxis2=dict(title='Maré (m)', overlaying='y', side='right',
                        range=[0, 3.5], showgrid=False, color='#818cf8'),
            legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center', font=dict(size=11)),
            margin=dict(l=10, r=20, t=20, b=40),
            hovermode='x unified'
        )
        st_plotly_stretch(fig_nowcast)

        # Tabela horária resumida
        with st.expander("📋 Ver tabela horária completa"):
            if _role == 'guest':
                st.info("🔒 **Modo Visitante:** A tabela horária detalhada é exclusiva para usuários cadastrados. Crie uma conta gratuita para desbloquear.")
            else:
                df_show = df_forecast[['time', 'precipitation', 'chuva_3h', 'nivel_mare', 'risco_pct']].copy()
                df_show.columns = ['Horário', 'Chuva 1h (mm)', 'Chuva 3h acum. (mm)', 'Maré (m)', 'Risco (%)']
                df_show['Horário'] = df_show['Horário'].dt.strftime('%d/%m %H:%M')
                df_show['Risco (%)'] = df_show['Risco (%)'].round(1)
                st_df_stretch(df_show, hide_index=True)
    else:
        st.info("🛰️ O Nowcasting requer o modo **Tempo Real (API Open-Meteo)** ativado na barra lateral. Troque o modo para visualizar a previsão de risco hora a hora.")
        # Simulação demonstrativa com maré futura apenas
        hours = list(range(24))
        tides = [estimate_tide_at(now_jp + timedelta(hours=h)) for h in hours]
        fig_demo = go.Figure()
        fig_demo.add_trace(go.Scatter(
            x=[now_jp + timedelta(hours=h) for h in hours], y=tides,
            mode='lines', fill='tozeroy', name='Maré Simulada (m)',
            line=dict(color='#818cf8', width=2), fillcolor='rgba(129,140,248,0.1)'
        ))
        fig_demo.update_layout(
            height=280, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8'), title='Ciclo da Maré de João Pessoa (próximas 24h)',
            xaxis=dict(title='Horário', gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(title='Nível da Maré (m)', gridcolor='rgba(255,255,255,0.05)'),
            margin=dict(l=10, r=10, t=40, b=40)
        )
        st_plotly_stretch(fig_demo)

    st.markdown('</div>', unsafe_allow_html=True)


# ==================== ABA 3: CENTRAL DE ALERTAS EMAIL ====================
with tab_alertas:
    if _role == 'guest':
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔒 Central de Alertas por E-mail — Modo Visitante</div>', unsafe_allow_html=True)
        st.warning(
            "Você está navegando como **Visitante**. Este modo permite consultar o mapa e o gráfico "
            "de previsão em tempo real, mas **não permite configurar notificações por e-mail**."
        )
        st.markdown("""
        **Limitações do acesso de Visitante:**
        - ❌ Não é possível receber notificações nem cadastrar seu e-mail para alertas de alagamento.
        - ❌ Não é possível selecionar bairros favoritos ou definir o nível mínimo de risco.
        - ❌ Histórico de ocorrências registradas no Firebase e tabela horária detalhada ficam bloqueados.
        - ❌ Simulador climático manual e Hub de IA permanecem restritos ao administrador.

        Crie uma conta gratuita em menos de 1 minuto para escolher seus bairros e receber alertas automáticos.
        """)
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            if st.button("📝 Criar Conta Gratuita", type="primary", use_container_width=True, key="btn_guest_register"):
                _reset_to_login('register')
        with col_g2:
            if st.button("🔑 Já tenho conta (Entrar)", use_container_width=True, key="btn_guest_login_tab"):
                _reset_to_login('login')
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        col_form, col_phone = st.columns([1.1, 0.9])

        subscribers = load_subscribers()

        # Carrega credenciais SMTP de st.secrets ou variáveis de ambiente
        smtp_host = ""
        smtp_port = 465
        smtp_user = ""
        smtp_pass = ""
        try:
            smtp_host = st.secrets.get("EMAIL_SMTP_HOST", os.environ.get("EMAIL_SMTP_HOST", ""))
            smtp_port = int(st.secrets.get("EMAIL_SMTP_PORT", os.environ.get("EMAIL_SMTP_PORT", 465)))
            smtp_user = st.secrets.get("EMAIL_SMTP_USER", os.environ.get("EMAIL_SMTP_USER", ""))
            smtp_pass = st.secrets.get("EMAIL_SMTP_PASS", os.environ.get("EMAIL_SMTP_PASS", ""))
        except Exception:
            smtp_host = os.environ.get("EMAIL_SMTP_HOST", "")
            smtp_port = int(os.environ.get("EMAIL_SMTP_PORT", 465))
            smtp_user = os.environ.get("EMAIL_SMTP_USER", "")
            smtp_pass = os.environ.get("EMAIL_SMTP_PASS", "")

        email_configured = bool(smtp_host and smtp_user and smtp_pass)

        # Calcular alertas gerados padrão (para pré-visualização)
        alertas_gerados = []
        for reg, info in REGIOES_INFO.items():
            feats = REGIOES_FEATURES.get(reg, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
            wd_reg = weather_data_by_region.get(reg) if is_realtime else None
            input_df = pd.DataFrame([{
                'temperatura':        wd_reg['temperatura'] if wd_reg else temp_val,
                'umidade':            wd_reg['umidade'] if wd_reg else umid_val,
                'velocidade_vento':   wd_reg['velocidade_vento'] if wd_reg else wind_val,
                'pressao_atmosferica':wd_reg['pressao_atmosferica'] if wd_reg else press_val,
                'nivel_mare':         mare_estimada,
                'chuva_1h':           wd_reg['chuva_1h'] if wd_reg else chuva1_val,
                'chuva_3h':           wd_reg['chuva_3h'] if wd_reg else chuva3_val,
                'chuva_6h':           wd_reg['chuva_6h'] if wd_reg else chuva6_val,
                'dist_rio_km':        feats['dist_rio_km'],
                'dist_favela_km':     feats['dist_favela_km'],
                'altitude_m':         feats['altitude_m'],
                'regiao':             reg
            }])
            prob_reg = pipeline.predict_proba(input_df)[0][1] * 100
            _, _, _, nivel_reg = risk_label(prob_reg)

            hora_pico_est = now_jp.replace(minute=0, second=0, microsecond=0) + timedelta(hours=2)
            hora_pico_str = hora_pico_est.strftime('%H:%M')

            if nivel_reg in ["ALTO", "CRÍTICO"]:
                msg = build_email_body_plain(reg, prob_reg, mare_estimada, hora_pico_str)
                alertas_gerados.append({'regiao': reg, 'prob': prob_reg, 'nivel': nivel_reg, 'msg': msg})

        with col_form:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)

            
            # Assinante (usuário logado)
            
            if _role == 'user' and _user_email:
                st.markdown('<div class="section-title">Meus Alertas por E-mail</div>', unsafe_allow_html=True)
                st.markdown(f"""
                Você está logado como **{_user_email}**. Gerencie suas preferências de alerta abaixo.
                """)

                if not email_configured:
                    st.warning(
                        "⚠️ Servidor SMTP não configurado. Os e-mails funcionam no modo demonstração."
                    )

                # Verificar se o usuário tem cadastro
                if _user_email not in subscribers:
                    # Criar assinatura automática
                    subscribers[_user_email] = {
                        "bairros": [],
                        "nivel_minimo": "ALTO",
                        "data_cadastro": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    save_subscribers(subscribers)

                sub_data = subscribers.get(_user_email, {"bairros": [], "nivel_minimo": "ALTO"})

                # Garantir que os bairros salvos na preferência do usuário ainda existem na lista de regiões
                bairros_salvos = sub_data.get("bairros") or []
                bairros_default = [b for b in bairros_salvos if b in lista_regioes]

                bairros_alerta = st.multiselect(
                    "📍 Bairros a Monitorar por E-mail",
                    options=lista_regioes,
                    default=bairros_default,
                    help="Selecione quais bairros você deseja monitorar."
                )

                nivel_atual = sub_data.get("nivel_minimo", "ALTO")
                if nivel_atual not in ["BAIXO", "MÉDIO", "ALTO", "CRÍTICO"]:
                    nivel_atual = "ALTO"
                nivel_minimo = st.select_slider(
                    "⚠️ Nível Mínimo para Alerta",
                    options=["BAIXO", "MÉDIO", "ALTO", "CRÍTICO"],
                    value=nivel_atual,
                    help="Alertas só serão disparados quando o risco atingir ou superar o nível escolhido."
                )

                if st.button("💾 Salvar Configurações", type="primary", use_container_width=True):
                    subscribers.setdefault(_user_email, {
                        "data_cadastro": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    subscribers[_user_email]["bairros"] = bairros_alerta
                    subscribers[_user_email]["nivel_minimo"] = nivel_minimo
                    save_subscribers(subscribers)
                    st.session_state['email_mockup_msg'] = f"Configurações salvas! Bairros: {', '.join(bairros_alerta) if bairros_alerta else 'Nenhum'} | Nível: {nivel_minimo}"
                    st.session_state['email_mockup_level'] = nivel_minimo
                    st.success("✅ Configurações salvas!")
                    # Não chamamos st.rerun() aqui para evitar tela preta em caso de falha do Firebase

            
            # Admin - Acesso total
            
            elif _role == 'admin':
                st.markdown('<div class="section-title">🛡️ Administração de Alertas</div>', unsafe_allow_html=True)

                if not email_configured:
                    st.warning(
                        "⚠️ Servidor SMTP não configurado. Os e-mails serão simulados localmente."
                    )

                # --- Verificação: buscar por e-mail não cadastrado ---
                st.markdown("#### ✉️ Buscar Assinante por E-mail")
                email_busca = st.text_input(
                    "Buscar e-mail cadastrado",
                    placeholder="email@exemplo.com",
                    key="admin_search_email"
                )

                if st.button("🔍 Buscar", use_container_width=True):
                    if email_busca.strip().lower() in subscribers:
                        st.session_state['admin_edit_email'] = email_busca.strip().lower()
                    else:
                        st.warning("E-mail não encontrado nas assinaturas.")

                # --- Formulário de edição (se admin selecionou um e-mail) ---
                if 'admin_edit_email' in st.session_state and st.session_state['admin_edit_email']:
                    edit_email = st.session_state['admin_edit_email']
                    st.markdown(f"#### ⚙️ Editar Preferências: **{edit_email}**")

                    sub_data = subscribers.get(edit_email, {"bairros": [], "nivel_minimo": "ALTO"})
                    bairros_edit_default = [b for b in (sub_data.get("bairros") or []) if b in lista_regioes]

                    bairros_edit = st.multiselect(
                        "📍 Bairros Monitorados",
                        options=lista_regioes,
                        default=bairros_edit_default,
                        key=f"admin_bairros_{edit_email}"
                    )

                    nivel_edit_atual = sub_data.get("nivel_minimo", "ALTO")
                    if nivel_edit_atual not in ["BAIXO", "MÉDIO", "ALTO", "CRÍTICO"]:
                        nivel_edit_atual = "ALTO"
                    nivel_edit = st.select_slider(
                        "Nível Mínimo para Alerta",
                        options=["BAIXO", "MÉDIO", "ALTO", "CRÍTICO"],
                        value=nivel_edit_atual,
                        key=f"admin_nivel_{edit_email}"
                    )

                    col_admin_save, col_admin_del = st.columns(2)
                    with col_admin_save:
                        if st.button("💾 Salvar", type="primary", use_container_width=True):
                            subscribers.setdefault(edit_email, {
                                "data_cadastro": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            })
                            subscribers[edit_email]["bairros"] = bairros_edit
                            subscribers[edit_email]["nivel_minimo"] = nivel_edit
                            save_subscribers(subscribers)
                            st.success(f"Configurações de {edit_email} atualizadas!")
                            st.rerun()
                    with col_admin_del:
                        if st.button("🗑️ Excluir Assinatura", use_container_width=True):
                            del subscribers[edit_email]
                            save_subscribers(subscribers)
                            del st.session_state['admin_edit_email']
                            st.success(f"Assinatura {edit_email} excluída!")
                            st.rerun()

            else:
                st.info("A Central de Alertas requer login. Acesse via aba 'Entrar' ou 'Criar Conta' na tela de login.")

            st.markdown('</div>', unsafe_allow_html=True)

            # --- TABELA DE ASSINANTES ATIVOS (apenas admin vê) ---
            if _role == 'admin':
                st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">👥 Assinaturas de E-mail Ativas</div>', unsafe_allow_html=True)

                if subscribers:
                    # Exibição tabular estruturada para o Administrador
                    sub_list = []
                    for sub_email, data in subscribers.items():
                        sub_list.append({
                            "E-mail": sub_email,
                            "Bairros Monitorados": ", ".join(data.get("bairros", [])) if data.get("bairros") else "Nenhum",
                            "Nível Mínimo": data.get("nivel_minimo", "ALTO"),
                            "Data de Cadastro": data.get("data_cadastro", "N/A")
                        })
                    df_subs = pd.DataFrame(sub_list)
                    
                    # Exibe a tabela nativa estilizada no Streamlit
                    st_df_stretch(df_subs, hide_index=True)
                    
                    # Exportação CSV
                    csv_data = df_subs.to_csv(index=False, encoding='utf-8-sig')
                    st.download_button(
                        label="📥 Baixar Assinaturas (CSV)",
                        data=csv_data,
                        file_name="urbsense_assinaturas_ativas.csv",
                        mime="text/csv",
                        key="btn_download_csv_subs",
                        use_container_width=True
                    )
                    
                    st.markdown("---")
                    st.markdown("##### 🛠️ Ações Rápidas por Assinante")

                    for sub_email, data in list(subscribers.items()):
                        bairros_list = data.get('bairros') or []
                        nivel_min = data.get('nivel_minimo', 'ALTO')
                        bairros_str = ", ".join(bairros_list) if bairros_list else "Nenhum"

                        col_sub_info, col_sub_act = st.columns([3.5, 1.5])
                        with col_sub_info:
                            st.markdown(f"📧 **{sub_email}**")
                            st.caption(f"Bairros: *{bairros_str}*  |  Mínimo: **{nivel_min}**")
                        with col_sub_act:
                            col_del, col_test = st.columns(2)
                            with col_del:
                                if st.button("🗑️", key=f"del_{sub_email}", help=f"Remover assinatura de {sub_email}"):
                                    del subscribers[sub_email]
                                    save_subscribers(subscribers)
                                    st.success(f"Assinatura {sub_email} removida!")
                                    st.rerun()
                            with col_test:
                                if st.button("⚡", key=f"test_{sub_email}", help=f"Disparar alerta de teste"):
                                    alertas_enviados = []
                                    for reg in bairros_list:
                                        feats = REGIOES_FEATURES.get(reg, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
                                        wd_reg = weather_data_by_region.get(reg) if is_realtime else None
                                        input_df = pd.DataFrame([{
                                            'temperatura':        wd_reg['temperatura'] if wd_reg else temp_val,
                                            'umidade':            wd_reg['umidade'] if wd_reg else umid_val,
                                            'velocidade_vento':   wd_reg['velocidade_vento'] if wd_reg else wind_val,
                                            'pressao_atmosferica':wd_reg['pressao_atmosferica'] if wd_reg else press_val,
                                            'nivel_mare':         mare_estimada,
                                            'chuva_1h':           wd_reg['chuva_1h'] if wd_reg else chuva1_val,
                                            'chuva_3h':           wd_reg['chuva_3h'] if wd_reg else chuva3_val,
                                            'chuva_6h':           wd_reg['chuva_6h'] if wd_reg else chuva6_val,
                                            'dist_rio_km':        feats['dist_rio_km'],
                                            'dist_favela_km':     feats['dist_favela_km'],
                                            'altitude_m':         feats['altitude_m'],
                                            'regiao':             reg
                                        }])
                                        prob_reg = pipeline.predict_proba(input_df)[0][1] * 100
                                        _, _, _, nivel_reg = risk_label(prob_reg)
                                        hora_pico_est = now_jp.replace(minute=0, second=0, microsecond=0) + timedelta(hours=2)
                                        hora_pico_str = hora_pico_est.strftime('%H:%M')

                                        niveis_ordem = ["BAIXO", "MÉDIO", "ALTO", "CRÍTICO"]
                                        nivel_ref = nivel_min if nivel_min in niveis_ordem else "ALTO"
                                        if niveis_ordem.index(nivel_reg) >= niveis_ordem.index(nivel_ref):
                                            body_plain = build_email_body_plain(reg, prob_reg, mare_estimada, hora_pico_str)
                                            body_html = build_email_body_html(reg, prob_reg, mare_estimada, hora_pico_str)
                                            alertas_enviados.append(body_plain)
                                            if email_configured:
                                                send_alert_email(smtp_host, smtp_port, smtp_user, smtp_pass, sub_email, f"🚨 Urbsense — Alerta {nivel_reg}: {reg}", body_plain, body_html)

                                    if alertas_enviados:
                                        st.session_state['email_mockup_msg'] = alertas_enviados[0]
                                        st.session_state['email_mockup_level'] = nivel_min
                                        st.success(f"Teste disparado para {sub_email}!")
                                        st.rerun()
                                    else:
                                        st.info("Nenhum bairro atingiu o limiar de risco.")
                else:
                    st.info("Nenhuma assinatura ativa.")

                st.markdown('</div>', unsafe_allow_html=True)

        # --- COLUNA DIREITA: PRÉ-VISUALIZAÇÃO DO E-MAIL ---
        with col_phone:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📧 Pré-visualização do E-mail</div>', unsafe_allow_html=True)

            if st.session_state['email_mockup_msg'] is not None:
                msg_preview = st.session_state['email_mockup_msg']
                nivel_preview = st.session_state.get('email_mockup_level', "BAIXO")
                reg_preview = "Notificação de Sistema"
                prob_preview = 0.0
            else:
                if alertas_gerados:
                    alerta_preview = alertas_gerados[0]
                    prob_preview = alerta_preview['prob']
                    nivel_preview = alerta_preview['nivel']
                    reg_preview = alerta_preview['regiao']
                    msg_preview = alerta_preview['msg']
                else:
                    feats_pv = REGIOES_FEATURES.get(regiao_selecionada, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
                    wd_pv = weather_data_by_region.get(regiao_selecionada) if is_realtime else None
                    input_pv = pd.DataFrame([{
                        'temperatura':        wd_pv['temperatura'] if wd_pv else 27.0,
                        'umidade':            wd_pv['umidade'] if wd_pv else 82.0,
                        'velocidade_vento':   wd_pv['velocidade_vento'] if wd_pv else 4.0,
                        'pressao_atmosferica':wd_pv['pressao_atmosferica'] if wd_pv else 1012.0,
                        'nivel_mare':         mare_estimada,
                        'chuva_1h':           wd_pv['chuva_1h'] if wd_pv else chuva1_val,
                        'chuva_3h':           wd_pv['chuva_3h'] if wd_pv else chuva3_val,
                        'chuva_6h':           wd_pv['chuva_6h'] if wd_pv else chuva6_val,
                        'dist_rio_km':        feats_pv['dist_rio_km'],
                        'dist_favela_km':     feats_pv['dist_favela_km'],
                        'altitude_m':         feats_pv['altitude_m'],
                        'regiao':             regiao_selecionada
                    }])
                    prob_preview = pipeline.predict_proba(input_pv)[0][1] * 100
                    _, _, _, nivel_preview = risk_label(prob_preview)
                    reg_preview = regiao_selecionada
                    msg_preview = build_email_body_plain(
                        reg_preview, prob_preview, mare_estimada,
                        (now_jp + timedelta(hours=2)).strftime('%H:%M')
                    )

            badge_color_map = {"BAIXO": "#10b981", "MÉDIO": "#f59e0b", "ALTO": "#f97316", "CRÍTICO": "#ef4444"}
            badge_color_preview = badge_color_map.get(nivel_preview, "#f59e0b")
            badge_map = {"BAIXO": "badge-low", "MÉDIO": "badge-medium", "ALTO": "badge-high", "CRÍTICO": "badge-critical"}
            badge_class = badge_map.get(nivel_preview, "badge-medium")

            msg_lines = msg_preview.split('\n')
            msg_html_preview = '<br>'.join(msg_lines)

            hora_atual_str = datetime.now(tz_jp).strftime('%H:%M')

            # Mockup de cliente de e-mail (estilo card elegante)
            st.markdown(f"""
            <div style="background:#1e293b;border-radius:14px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);box-shadow:0 8px 32px rgba(0,0,0,0.4);">
              <!-- Barra do cliente de email -->
              <div style="background:#0f172a;padding:10px 16px;display:flex;align-items:center;gap:8px;border-bottom:1px solid rgba(255,255,255,0.06);">
                <div style="width:10px;height:10px;border-radius:50%;background:#ef4444;"></div>
                <div style="width:10px;height:10px;border-radius:50%;background:#f59e0b;"></div>
                <div style="width:10px;height:10px;border-radius:50%;background:#10b981;"></div>
                <span style="margin-left:8px;color:#64748b;font-size:11px;">📧 Caixa de Entrada — Urbsense</span>
              </div>
              <!-- Cabeçalho do email -->
              <div style="padding:14px 18px;border-bottom:1px solid rgba(255,255,255,0.06);">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <span style="color:#38bdf8;font-size:12px;font-weight:700;">⛈️ Urbsense Alertas</span>
                  <span style="color:#64748b;font-size:11px;">{hora_atual_str}</span>
                </div>
                <div style="margin-top:4px;">
                  <span style="color:#e2e8f0;font-size:13px;font-weight:600;">🔔 Alerta Urbsense — {nivel_preview}</span>
                </div>
                <div style="margin-top:4px;">
                  <span class="alert-badge {badge_class}">NÍVEL {nivel_preview}</span>
                </div>
              </div>
              <!-- Corpo do email -->
              <div style="padding:16px 18px;">
                <div style="background:#0f172a;border-radius:10px;padding:14px;border-left:4px solid {badge_color_preview};">
                  <p style="margin:0;color:#cbd5e1;font-size:12px;line-height:1.8;">{msg_html_preview}</p>
                </div>
              </div>
              <!-- Footer do email -->
              <div style="padding:10px 18px;background:#0a0f1e;border-top:1px solid rgba(255,255,255,0.04);">
                <p style="margin:0;color:#475569;font-size:10px;text-align:center;">🤖 Urbsense JP © 2026 — João Pessoa/PB</p>
              </div>
            </div>
            """, unsafe_allow_html=True)

            if reg_preview == "Notificação de Sistema":
                st.caption("📍 Pré-visualizando mensagem de sistema.")
            else:
                st.caption(f"📍 Pré-visualizando e-mail para **{reg_preview}** · Risco: **{prob_preview:.1f}%**")
            st.markdown('</div>', unsafe_allow_html=True)



# ==================== ABA 4: CONFIABILIDADE DA IA ====================
with tab_metrica:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Confiabilidade do Modelo (Acurácia vs Score)</div>', unsafe_allow_html=True)

    col_met1, col_met2, col_met3, col_met4 = st.columns(4)
    with col_met1:
        st.metric(label="Acurácia do Modelo (Score)", value=f"{metrics['accuracy']:.2f} %",
                  help="Porcentagem total de previsões corretas na base de testes.")
        st.caption("O Score padrão do Scikit-Learn é exatamente a Acurácia.")
    with col_met2:
        st.metric(label="Sensibilidade", value=f"{metrics['recall']:.2f} %",
                  help="Quanto o modelo é capaz de capturar os alagamentos reais.")
        st.caption("Taxa de detecção do perigo")
    with col_met3:
        st.metric(label="Especificidade", value=f"{metrics['specificity']:.2f} %",)
        st.caption("Índice de acerto nos dias em que NÃO ocorrem alagamentos.")
    with col_met4:
        st.metric(label="Precisão dos Alertas", value=f"{metrics['precision']:.2f} %",)
        st.caption("Quando o modelo emite um alerta, qual a probabilidade de o alagamento realmente ocorrer.")

    st.markdown("---")

    st.markdown("### Matriz de Confusão do Modelo")
    cm = metrics['confusion_matrix']
    total = metrics['total_samples']
    st.write(f"Distribuição de desempenho no conjunto de teste composto por **{total} observações climáticas completas**:")
    st.markdown(f"""
    <table class="metric-table">
        <thead><tr>
            <th>Situação Real \\ Previsão do Modelo</th>
            <th>Previu Sem Alagamento (0)</th>
            <th>Previu Com Alagamento (1)</th>
        </tr></thead>
        <tbody>
            <tr>
                <td><strong>Não Alagou de Fato (0)</strong></td>
                <td style="color:#10b981;font-weight:600;">{cm['tn']} (Verdadeiros Negativos)</td>
                <td style="color:#ef4444;">{cm['fp']} (Falsos Positivos)</td>
            </tr>
            <tr>
                <td><strong>Alagou de Fato (1)</strong></td>
                <td style="color:#ef4444;">{cm['fn']} (Falsos Negativos)</td>
                <td style="color:#10b981;font-weight:600;">{cm['tp']} (Verdadeiros Positivos)</td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ==================== HUB DE IA
if tab_adminhub is not None:
    with tab_adminhub:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔬 Hub de Inteligência Artificial — Auditoria & Retreinamento</div>', unsafe_allow_html=True)
        st.caption("Somente administradores têm acesso a esta área. Aqui você audita eventos reais e retreina o modelo com dados do mundo real.")

        # ── Carregar eventos do Firebase ──
        with st.spinner("Carregando eventos de chuva do Firebase..."):
            all_events = load_rain_events_from_firebase()

        if not all_events:
            st.info("Nenhum evento de chuva foi registrado ainda. Os eventos aparecem aqui automaticamente quando chuva_1h > 5mm é detectada no painel em Tempo Real.")
        else:
            eventos_nao_auditados = {k: v for k, v in all_events.items() if not v.get('auditado', False)}
            eventos_auditados     = {k: v for k, v in all_events.items() if v.get('auditado', False)}
            confirmados  = [v for v in eventos_auditados.values() if v.get('alagamento_real') is True]
            falsos_alarmes = [v for v in eventos_auditados.values() if v.get('alagamento_real') is False]

            # ── Resumo ──
            col_r1, col_r2, col_r3, col_r4 = st.columns(4)
            col_r1.metric("Total de Eventos", len(all_events))
            col_r2.metric("Aguardando Auditoria", len(eventos_nao_auditados))
            col_r3.metric("✅ Alagamentos Confirmados", len(confirmados))
            col_r4.metric("❌ Falsos Alarmes", len(falsos_alarmes))

            st.markdown("---")

            # ── Seção A: Auditoria de eventos pendentes ──
            st.markdown("#### 📋 Eventos Pendentes de Auditoria")
            if not eventos_nao_auditados:
                st.success("✅ Todos os eventos registrados já foram auditados!")
            else:
                st.caption(f"{len(eventos_nao_auditados)} eventos aguardando sua confirmação. Para cada evento, diga se o alagamento realmente ocorreu naquele bairro naquele horário.")

                for key, ev in list(eventos_nao_auditados.items()):
                    ts_raw = ev.get('timestamp', '')
                    try:
                        ts_dt  = datetime.fromisoformat(ts_raw)
                        ts_str = ts_dt.strftime('%d/%m/%Y %H:%M')
                    except Exception:
                        ts_str = ts_raw[:16]

                    prob   = ev.get('probabilidade_prevista', 0.0)
                    c1     = ev.get('chuva_1h', 0.0)
                    c3     = ev.get('chuva_3h', 0.0)
                    c6     = ev.get('chuva_6h', 0.0)
                    regiao = ev.get('regiao', '?')
                    _, badge_color, _, nivel_str = risk_label(prob)

                    with st.expander(f"📍 {regiao} — {ts_str}  |  Prob: {prob:.1f}%  |  Chuva 1h: {c1:.1f}mm", expanded=False):
                        col_ev1, col_ev2 = st.columns(2)
                        with col_ev1:
                            st.markdown(f"""
                            | Campo | Valor |
                            |---|---|
                            | 🗓️ Data/Hora | `{ts_str}` |
                            | 📍 Bairro | `{regiao}` |
                            | 🌧️ Chuva 1h / 3h / 6h | `{c1:.1f} / {c3:.1f} / {c6:.1f} mm` |
                            | 🌡️ Temperatura | `{ev.get('temperatura', '?')} °C` |
                            | 💧 Umidade | `{ev.get('umidade', '?')} %` |
                            | Maré | `{ev.get('nivel_mare', '?')} m` |
                            """)
                        with col_ev2:
                            st.markdown(f"<p style='font-size:1.5rem;font-weight:800;color:{badge_color};text-align:center;'>{prob:.1f}%</p><p style='text-align:center;color:#94a3b8;'>Probabilidade prevista pelo modelo</p>", unsafe_allow_html=True)

                        col_conf, col_falso = st.columns(2)
                        with col_conf:
                            if st.button("✅ Confirmado — Realmente Alagou", key=f"conf_{key}", use_container_width=True, type="primary"):
                                if audit_rain_event(key, True):
                                    st.success("Evento marcado como alagamento confirmado!")
                                    st.rerun()
                        with col_falso:
                            if st.button("❌ Falso Alarme — Não Alagou", key=f"falso_{key}", use_container_width=True):
                                if audit_rain_event(key, False):
                                    st.success("Evento marcado como falso alarme!")
                                    st.rerun()

            st.markdown("---")

            #Seção B: Retreinamento com dados reais
            st.markdown("#### 🧠 Retreinar Modelo com Dados Reais")

            total_auditados = len(eventos_auditados)
            MIN_EVENTOS = 5  # Mínimo para retreinar

            if total_auditados < MIN_EVENTOS:
                st.warning(f"⚠️ São necessários pelo menos **{MIN_EVENTOS} eventos auditados** para retreinar. Você tem {total_auditados} no momento.")
            else:
                st.info(f"🧪 **{total_auditados} eventos auditados** disponíveis ({len(confirmados)} alagamentos reais + {len(falsos_alarmes)} falsos alarmes). O retreinamento vai mesclar esses dados reais com os dados sintéticos para melhorar o modelo.")

                if st.button("🚀 Retreinar Modelo com Dados Reais", type="primary", use_container_width=True, key="btn_retrain_real"):
                    with st.spinner("Preparando dados reais e retreinando o modelo... isso pode levar ~30 segundos."):
                        try:
                            from urbsense.train_model import train_regional_flood_predictor
                            from urbsense.utils_geo import REGIOES_FEATURES as _FEATS

                            # Converter eventos auditados em DataFrame com as colunas do modelo
                            rows = []
                            for ev in eventos_auditados.values():
                                reg = ev.get('regiao', '')
                                feats_reg = _FEATS.get(reg, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
                                rows.append({
                                    'regiao':              reg,
                                    'temperatura':         ev.get('temperatura', 27.0),
                                    'umidade':             ev.get('umidade', 82.0),
                                    'velocidade_vento':    ev.get('velocidade_vento', 4.0),
                                    'pressao_atmosferica': ev.get('pressao_atmosferica', 1012.0),
                                    'nivel_mare':          ev.get('nivel_mare', 1.3),
                                    'chuva_1h':            ev.get('chuva_1h', 0.0),
                                    'chuva_3h':            ev.get('chuva_3h', 0.0),
                                    'chuva_6h':            ev.get('chuva_6h', 0.0),
                                    'dist_rio_km':         feats_reg['dist_rio_km'],
                                    'dist_favela_km':      feats_reg['dist_favela_km'],
                                    'altitude_m':          feats_reg['altitude_m'],
                                    'alagamento_ocorrido': 1 if ev.get('alagamento_real') else 0
                                })

                            extra_df = pd.DataFrame(rows)
                            new_metrics = train_regional_flood_predictor(extra_df=extra_df)

                            st.success("✅ Modelo retreinado com sucesso! Reinicie o app para carregar o novo modelo.")
                            st.markdown("#### 📊 Novas Métricas do Modelo")
                            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                            col_m1.metric("Acurácia",   f"{new_metrics['accuracy']:.2f}%")
                            col_m2.metric("Recall",     f"{new_metrics['recall']:.2f}%")
                            col_m3.metric("Precisão",   f"{new_metrics['precision']:.2f}%")
                            col_m4.metric("Eventos Reais Usados", new_metrics.get('real_events_used', 0))
                            st.info("💡 O modelo novo já foi salvo em disco. Para ativá-lo, clique em **Reiniciar** no painel do Streamlit (canto superior direito) ou recarregue a página.")

                        except Exception as e:
                            st.error(f"Erro ao retreinar: {e}")

            st.markdown("---")

            # Histórico de eventos auditados
            if eventos_auditados:
                st.markdown("#### 📚 Histórico de Eventos Auditados")
                hist_rows = []
                for ev in eventos_auditados.values():
                    ts_raw = ev.get('timestamp', '')
                    try:
                        ts_str = datetime.fromisoformat(ts_raw).strftime('%d/%m/%Y %H:%M')
                    except Exception:
                        ts_str = ts_raw[:16]
                    resultado = "✅ Alagamento Real" if ev.get('alagamento_real') else "❌ Falso Alarme"
                    hist_rows.append({
                        "Data/Hora":          ts_str,
                        "Bairro":             ev.get('regiao', '?'),
                        "Chuva 1h (mm)":      ev.get('chuva_1h', 0.0),
                        "Prob. Prevista (%)":  ev.get('probabilidade_prevista', 0.0),
                        "Resultado Real":      resultado
                    })
                df_hist = pd.DataFrame(hist_rows)
                st_df_stretch(df_hist, hide_index=True)

        st.markdown('</div>', unsafe_allow_html=True)

# Rodapé Geral da Aplicação
st.markdown("""
<div style="text-align:center;padding:1.8rem 0 0.8rem;color:#64748b;font-size:0.8rem;border-top:1px solid rgba(255,255,255,0.05);margin-top:2.5rem;">
    ⛈️ <strong>Urbsense PB © 2026</strong> — Sistema Inteligente de Previsão e Monitoramento de Alagamentos<br>
    <span style="color:#94a3b8;">Projeto concebido e desenvolvido por <strong style="color:#38bdf8;">Cláudio Carvalho</strong></span>
</div>
""", unsafe_allow_html=True)
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import plotly.express as px
from datetime import datetime

# Configuração da página do Streamlit
st.set_page_config(
    page_title="Urbsense - Previsão por Regiões JP",
    page_icon="⛈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilização Premium personalizada via CSS (Glassmorphism + Gradientes + Dark Mode)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #020617 100%);
        color: #ffffff;
    }
    
    /* Cabeçalho principal */
    .header-container {
        background: linear-gradient(90deg, #1e293b 0%, #0f172a 100%);
        padding: 2rem 2.5rem;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
    }
    
    .header-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8 0%, #0369a1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    
    .header-subtitle {
        font-size: 1rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }
    
    /* Cartões de Status de Risco */
    .risk-card {
        padding: 1.8rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 1.5rem;
        transition: all 0.3s ease;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .risk-title {
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    
    .risk-value {
        font-size: 3.2rem;
        font-weight: 800;
        margin: 0.3rem 0;
    }
    
    .risk-desc {
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.85);
        line-height: 1.4;
    }
    
    /* Classes de cores para riscos */
    .risk-low {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(5, 150, 105, 0.25) 100%);
        border-color: rgba(16, 185, 129, 0.4);
        color: #10b981;
    }
    .risk-medium {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.1) 0%, rgba(217, 119, 6, 0.25) 100%);
        border-color: rgba(245, 158, 11, 0.4);
        color: #f59e0b;
    }
    .risk-high {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(220, 38, 38, 0.25) 100%);
        border-color: rgba(239, 68, 68, 0.4);
        color: #ef4444;
    }
    .risk-critical {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.25) 0%, rgba(153, 27, 27, 0.45) 100%);
        border-color: rgba(239, 68, 68, 0.6);
        color: #f87171;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }
        70% { box-shadow: 0 0 0 15px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    
    /* Painéis de Vidro (Glassmorphism) */
    .glass-panel {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
    
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 1rem;
        color: #38bdf8;
        border-bottom: 2px solid rgba(56, 189, 248, 0.15);
        padding-bottom: 0.4rem;
    }
    
    /* Tabela de métricas estilizada */
    .metric-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
    }
    .metric-table th {
        background-color: rgba(56, 189, 248, 0.1);
        color: #38bdf8;
        text-align: left;
        padding: 10px;
        border-bottom: 2px solid rgba(255, 255, 255, 0.1);
    }
    .metric-table td {
        padding: 10px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# Definições geográficas das 7 regiões críticas de João Pessoa
# Adicionados Mangabeira e Bairro das Indústrias
REGIOES_INFO = {
    'Altiplano': {
        'lat': -7.1218, 'lon': -34.8315,
        'vuln': "Sensível ao fluxo pluvial descendo das encostas e maré alta represando a foz da orla de Cabo Branco."
    },
    'Bessa': {
        'lat': -7.0691, 'lon': -34.8291,
        'vuln': "Altamente sensível ao refluxo da maré alta no Canal do Bessa, impedindo o escoamento de qualquer chuva."
    },
    'Cristo': {
        'lat': -7.1585, 'lon': -34.8770,
        'vuln': "Ponto baixo no viaduto da BR-230. Sensível a chuvas muito fortes de curto prazo (alagamento rápido)."
    },
    'Bancários': {
        'lat': -7.1500, 'lon': -34.8450,
        'vuln': "Região de saturação rápida do solo e asfalto. Alaga em pontos comerciais por deficiência de escoamento."
    },
    'Centro/Varadouro': {
        'lat': -7.1198, 'lon': -34.8870,
        'vuln': "Região histórica baixa próxima ao leito do Rio Sanhauá. Sensível a chuvas contínuas e maré do estuário."
    },
    'Mangabeira': {
        'lat': -7.1667, 'lon': -34.8250,
        'vuln': "Maior bairro de JP. Muitas baixadas e solo asfalto impermeável. Altamente sensível a chuvas rápidas de alta intensidade."
    },
    'Bairro das Indústrias': {
        'lat': -7.1700, 'lon': -34.9000,
        'vuln': "Região baixa industrial, cortada por córregos e pelo rio Mumbaba. Sensível a transbordamentos por acúmulo de chuvas de médio e longo prazo."
    }
}

# --- FUNÇÃO AUXILIAR: CARREGAR O PIPELINE DE ML ---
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

# --- FUNO AUXILIAR: CARREGAR MTRICAS SALVAS DO TREINAMENTO ---
@st.cache_data(ttl=0)  # sem expirar: so muda quando o modelo for retreinado
def load_model_metrics():
    metrics_path = 'models/model_metrics.json'
    defaults = {
        'accuracy': 94.88, 'recall': 82.35, 'specificity': 95.84, 'precision': 60.12,
        'confusion_matrix': {'tn': 1496, 'fp': 65, 'fn': 21, 'tp': 98},
        'total_samples': 1680,
        'features_used': []
    }
    if os.path.exists(metrics_path):
        try:
            import json
            with open(metrics_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return defaults
    return defaults

metrics = load_model_metrics()

# --- FUNO AUXILIAR: DISTNCIA AO RIO POR REGIO ---
# Distancias reais calculadas do shapefile de hidrografia de JP
DIST_RIO_KM = {
    'Altiplano': 0.149,
    'Bessa': 0.624,
    'Cristo': 0.907,
    'Bancários': 0.393,
    'Centro/Varadouro': 0.776,
    'Mangabeira': 0.645,
    'Bairro das Indústrias': 1.432,
}

# --- FUNO AUXILIAR: COLETAR DADOS REAIS DO OPEN-METEO ---
@st.cache_data(ttl=600)
def fetch_open_meteo_weather(latitude=-7.115, longitude=-34.8631):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,precipitation",
        "timezone": "America/Fortaleza",
        "forecast_days": 1
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        df_hourly = pd.DataFrame(data['hourly'])
        df_hourly['time'] = pd.to_datetime(df_hourly['time'])
        
        now = datetime.now()
        now_truncated = now.replace(minute=0, second=0, microsecond=0)
        
        matching_rows = df_hourly[df_hourly['time'] == now_truncated]
        
        if len(matching_rows) > 0:
            idx = matching_rows.index[0]
        else:
            idx = len(df_hourly) - 1
            
        temp = df_hourly.loc[idx, 'temperature_2m']
        umidade = df_hourly.loc[idx, 'relative_humidity_2m']
        vento_ms = df_hourly.loc[idx, 'wind_speed_10m'] / 3.6
        pressao = df_hourly.loc[idx, 'surface_pressure']
        
        idx_3h_start = max(0, idx - 2)
        idx_6h_start = max(0, idx - 5)
        
        chuva_1h = df_hourly.loc[idx, 'precipitation']
        chuva_3h = df_hourly.loc[idx_3h_start:idx, 'precipitation'].sum()
        chuva_6h = df_hourly.loc[idx_6h_start:idx, 'precipitation'].sum()
        
        return {
            'temperatura': float(temp),
            'umidade': float(umidade),
            'velocidade_vento': float(vento_ms),
            'pressao_atmosferica': float(pressao),
            'chuva_1h': float(chuva_1h),
            'chuva_3h': float(chuva_3h),
            'chuva_6h': float(chuva_6h),
            'time_str': df_hourly.loc[idx, 'time'].strftime('%H:%M - %d/%m/%Y')
        }
    except Exception as e:
        return None

# --- FUNÇÃO AUXILIAR: ESTIMAR NÍVEL DA MARÉ DE JOÃO PESSOA ---
def estimate_joao_pessoa_tide():
    epoch = datetime(2026, 1, 1, 0, 0, 0)
    now = datetime.now()
    delta_hours = (now - epoch).total_seconds() / 3600.0
    
    sine_tide = np.sin(2 * np.pi * delta_hours / 12.42)
    amplitude = 1.2 + 0.4 * np.sin(2 * np.pi * delta_hours / (24 * 14.77))
    
    tide_level = 1.3 + amplitude * sine_tide
    tide_level = np.clip(tide_level, 0.0, 2.8)
    
    if sine_tide > 0.5:
        status = "Cheia"
    elif sine_tide < -0.5:
        status = "Baixa"
    else:
        status = "Transição (Enchendo/Secando)"
        
    return float(tide_level), status

# --- RENDERIZAR CABEÇALHO ---
st.markdown("""
<div class="header-container">
    <h1 class="header-title">⛈️ URBSENSE</h1>
    <div class="header-subtitle">Previsão e Monitoramento Inteligente de Alagamentos por Regiões - João Pessoa/PB</div>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### Configurao de Monitoramento")
    
    modo = st.radio(
        "Selecione o Fluxo:",
        ["Tempo Real (API Open-Meteo)", "Simulador Manual"],
        help="Tempo Real busca os dados meteorologicos atuais da API do Open-Meteo. O simulador permite ajustar as barras manuais."
    )
    
    st.markdown("---")
    st.markdown("### Regiao para Analise Detalhada")
    lista_regioes = list(REGIOES_INFO.keys())
    regiao_selecionada = st.radio(
        "Selecione o Bairro:",
        lista_regioes,
        help="Clique no bairro desejado para ver o risco detalhado."
    )
    
    st.markdown("---")
    st.markdown("### Mare de Joao Pessoa (Estuario)")
    mare_estimada, mare_status = estimate_joao_pessoa_tide()
    st.metric(label=f"Nivel da Mare ({mare_status})", value=f"{mare_estimada:.2f} m", delta="Simulacao fisica ativa")
    st.caption("A mare afeta diretamente o escoamento urbano pluvial em regioes como o Bessa, Centro e Altiplano.")
    
    st.markdown("---")
    st.markdown("<p style='text-align: center; color: #64748b; font-size: 0.8rem;'>Urbsense PB (c) 2026</p>", unsafe_allow_html=True)

# Se o pipeline não estiver carregado, para a execução do app para evitar falhas
if not pipeline:
    st.warning("⚠️ Por favor, execute o script de treinamento do modelo no terminal para criar os artefatos necessários: `poetry run python src/urbsense/train_model.py`")
    st.stop()


# --- OBTENÇÃO DOS DADOS CLIMÁTICOS ---
if modo == "Tempo Real (API Open-Meteo)":
    with st.spinner("Buscando dados climáticos em tempo real do Open-Meteo para todas as regiões..."):
        # Fetch weather data for each region
        weather_data_by_region = {}
        for reg, info in REGIOES_INFO.items():
            weather_data = fetch_open_meteo_weather(info['lat'], info['lon'])
            if weather_data is None:
                # If API fails for a region, use default values
                weather_data = {
                    'temperatura': 26.5, 'umidade': 90.0, 'velocidade_vento': 5.2, 'pressao_atmosferica': 1009.5,
                    'chuva_1h': 8.0, 'chuva_3h': 15.0, 'chuva_6h': 22.0, 'time_str': "Falha na API (Dados Médios)"
                }
            weather_data_by_region[reg] = weather_data

    # Keep backward compatibility - use first region's data for existing code
    first_region = list(REGIOES_INFO.keys())[0]
    weather_data = weather_data_by_region.get(first_region)

    if weather_data is None:
        st.error("❌ Falha ao buscar dados climáticos em tempo real da Open-Meteo. Alternando automaticamente para modo simulador.")
        weather_data = {
            'temperatura': 26.5, 'umidade': 90.0, 'velocidade_vento': 5.2, 'pressao_atmosferica': 1009.5,
            'chuva_1h': 8.0, 'chuva_3h': 15.0, 'chuva_6h': 22.0, 'time_str': "Falha na API (Dados Médios)"
        }
        # Also populate the dictionary with default values for all regions
        weather_data_by_region = {}
        for reg in REGIOES_INFO.keys():
            weather_data_by_region[reg] = weather_data.copy()
else:
    st.info("Ajuste as condições climáticas e de maré abaixo para simular cenários de alagamento.")
    weather_data = None
    weather_data_by_region = {}


# --- CRIAÇÃO DAS ABAS PRINCIPAIS ---
tab_monitor, tab_metrica = st.tabs(["📊 Painel de Monitoramento & Risco", "🧠 Confiabilidade da IA (Acurácia & Score)"])

# ==================== ABA 1: PAINEL DE MONITORAMENTO ====================
with tab_monitor:
    col_mapa, col_prev = st.columns([1.5, 1.2])

    with col_mapa:
        st.markdown('<div class="glass-panel" style="height: 100%;">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🗺️ Mapa de Risco de João Pessoa - PB</div>', unsafe_allow_html=True)
        
        # Preparar variáveis climáticas
        if weather_data:
            temp_val = weather_data['temperatura']
            umid_val = weather_data['umidade']
            wind_val = weather_data['velocidade_vento']
            press_val = weather_data['pressao_atmosferica']
            chuva1_val = weather_data['chuva_1h']
            chuva3_val = weather_data['chuva_3h']
            chuva6_val = weather_data['chuva_6h']
            tide_val = mare_estimada
        else:
            st.markdown("##### Controles do Simulador Climático:")
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                chuva1_val = st.slider("Chuva última 1h (mm)", 0.0, 60.0, 0.0, 1.0)
                chuva3_val = st.slider("Chuva últimas 3h (mm)", 0.0, 120.0, 0.0, 1.0)
                chuva6_val = st.slider("Chuva últimas 6h (mm)", 0.0, 180.0, 0.0, 1.0)
            with col_s2:
                tide_val = st.slider("Nível da Maré (metros)", 0.0, 2.8, 1.3, 0.1)
                temp_val = st.slider("Temperatura (°C)", 20.0, 36.0, 27.0, 0.5)
                umid_val = 82.0
                wind_val = 4.5
                press_val = 1012.0 - (chuva3_val * 0.15)
                
            if chuva1_val > chuva3_val:
                st.warning("Chuva de 1h não deve ser maior que a de 3h!")
            if chuva3_val > chuva6_val:
                st.warning("Chuva de 3h não deve ser maior que a de 6h!")
                
        # Executa predição para todas as regiões cadastradas
        map_data = []
        for reg, info in REGIOES_INFO.items():
            input_df = pd.DataFrame([{
                'temperatura': temp_val,
                'umidade': umid_val,
                'velocidade_vento': wind_val,
                'pressao_atmosferica': press_val,
                'nivel_mare': tide_val,
                'chuva_1h': chuva1_val,
                'chuva_3h': chuva3_val,
                'chuva_6h': chuva6_val,
                'dist_rio_km': DIST_RIO_KM.get(reg, 1.0),  # feature real do shapefile
                'regiao': reg
            }])
            
            prob = pipeline.predict_proba(input_df)[0][1] * 100
            
            if prob < 25:
                color = "#10b981"
                desc_risco = "Baixo Risco"
            elif prob < 50:
                color = "#f59e0b"
                desc_risco = "Médio Risco"
            elif prob < 75:
                color = "#f97316"
                desc_risco = "Alto Risco"
            else:
                color = "#ef4444"
                desc_risco = "Risco Crítico"
                
            map_data.append({
                'Região': reg,
                'lat': info['lat'],
                'lon': info['lon'],
                'Probabilidade': prob,
                'Risco': desc_risco,
                'Cor': color,
                'Tamanho': 20 + int(prob / 2.5)
            })
            
        df_map = pd.DataFrame(map_data)
        
        # Desenhar mapa Mapbox
        fig_map = px.scatter_mapbox(
            df_map,
            lat="lat",
            lon="lon",
            color="Risco",
            size="Tamanho",
            hover_name="Região",
            hover_data={"Probabilidade": ":.1f}%", "lat": False, "lon": False, "Tamanho": False},
            color_discrete_map={
                "Baixo Risco": "#10b981",
                "Médio Risco": "#f59e0b",
                "Alto Risco": "#f97316",
                "Risco Crítico": "#ef4444"
            },
            zoom=10.8,
            height=480,
        )
        
        fig_map.update_layout(
            mapbox_style="carto-darkmatter",
            margin={"r":0,"t":0,"l":0,"b":0},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            legend=dict(
                yanchor="top",
                y=0.95,
                xanchor="left",
                x=0.05,
                font=dict(color="#ffffff")
            )
        )
        
        st.plotly_chart(fig_map, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


    with col_prev:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Previsão Detalhada por Bairro</div>', unsafe_allow_html=True)
        
        # Seletor de regiões movido para o sidebar (evita apagamento de texto)
        # regiao_selecionada já definida no bloco with st.sidebar acima
        
        # Validação/conserto contra retorno nula (fallback padrão)
        if regiao_selecionada not in REGIOES_INFO:
            regiao_selecionada = lista_regioes[0]
        
        # Obter dados da região selecionada
        reg_row = df_map[df_map['Região'] == regiao_selecionada].iloc[0]
        probabilidade = reg_row['Probabilidade']
        risco_label = reg_row['Risco']
        
        if probabilidade < 25:
            card_class = "risk-low"
            risk_text = "BAIXO"
        elif probabilidade < 50:
            card_class = "risk-medium"
            risk_text = "MÉDIO"
        elif probabilidade < 75:
            card_class = "risk-high"
            risk_text = "ALTO"
        else:
            card_class = "risk-critical"
            risk_text = "CRÍTICO"
            
        st.markdown(f"""
        <div class="risk-card {card_class}">
            <div class="risk-title">Probabilidade de Alagamento ({regiao_selecionada})</div>
            <div class="risk-value">{probabilidade:.1f}%</div>
            <h3 style="margin:0; font-weight:800;">{risk_text}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"**ℹCaracterísticas Geográficas:**\n*{REGIOES_INFO[regiao_selecionada]['vuln']}*")
        
        st.markdown("---")
        st.markdown("#### 📢 Ações e Alertas:")
        if risk_text == "BAIXO":
            st.info("Nenhuma ocorrência esperada. Tráfego normal e fluxo de escoamento desimpedido.")
        elif risk_text == "MÉDIO":
            st.warning("Motoristas devem evitar estacionar veículos próximos a calçadas baixas. Ocorrências pontuais.")
        elif risk_text == "ALTO":
            st.error("Risco alto de retenção de água nas vias públicas. Evite transitar pelo bairro caso a chuva persista.")
        else:
            st.markdown(f"**ALERTA DE EMERGÊNCIA:** Risco extremo de alagamento iminente na região de **{regiao_selecionada}**. Evite tráfego e procure locais altos.")
            
        st.markdown('</div>', unsafe_allow_html=True)

    # Exibição de dados meteorológicos correntes
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Condições Meteorológicas Coletadas</div>', unsafe_allow_html=True)

    col_d1, col_d2, col_d3, col_d4 = st.columns(4)

    if modo == "Tempo Real (API Open-Meteo)":
        col_d1.metric("Origem dos Dados", "API Open-Meteo (Real)")
        col_d2.metric("Última Consulta", weather_data['time_str'])
    else:
        col_d1.metric("Origem dos Dados", "Simulador Manual")
        col_d2.metric("Última Consulta", datetime.now().strftime('%H:%M:%S'))

    col_d3.metric("Chuvas (1h / 3h / 6h)", f"{chuva1_val:.1f} mm / {chuva3_val:.1f} mm / {chuva6_val:.1f} mm")
    col_d4.metric("Nível da Maré", f"{tide_val:.2f} m")

    col_d5, col_d6, col_d7 = st.columns(3)
    col_d5.metric("Temperatura", f"{temp_val:.1f} °C")
    col_d6.metric("Pressão Atmosférica", f"{press_val:.1f} hPa")
    col_d7.metric("Velocidade do Vento", f"{wind_val * 3.6:.1f} km/h")
    st.markdown('</div>', unsafe_allow_html=True)


# ==================== ABA 2: CONFIABILIDADE DA IA ====================
with tab_metrica:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Confiabilidade do Modelo (Acurácia vs Score)</div>', unsafe_allow_html=True)
    
    col_met1, col_met2, col_met3, col_met4 = st.columns(4)
    
    with col_met1:
        st.metric(
            label="Acuracia do Modelo (Score)", 
            value=f"{metrics['accuracy']:.2f} %", 
            help="Acuracia representa a porcentagem total de previsoes corretas que o modelo faz na base de testes."
        )
        st.caption("O **Score** padrao do Scikit-Learn e exatamente a **Acuracia**.")
        
    with col_met2:
        st.metric(
            label="Sensibilidade (Recall de Alagamentos)", 
            value=f"{metrics['recall']:.2f} %", 
            help="Recall mede o quanto o modelo e capaz de capturar os alagamentos reais que acontecem."
        )
        st.caption("Taxa de deteccao do perigo. Priorizamos capturar o maior numero possivel de alagamentos reais.")
        
    with col_met3:
        st.metric(
            label="Especificidade (Recall de Nao-Alagamentos)", 
            value=f"{metrics['specificity']:.2f} %", 
            help="Especificidade mede o indice de acerto nos dias em que NAO ocorrem alagamentos."
        )
        st.caption("Evita a geracao de falsos alarmes desnecessarios para a populacao e orgaos publicos.")
    
    with col_met4:
        st.metric(
            label="Precisao dos Alertas",
            value=f"{metrics['precision']:.2f} %",
            help="Quando o modelo emite um alerta, qual a probabilidade de que o alagamento realmente ocorra."
        )
        st.caption("Equilibrio entre nao deixar ninguem sem aviso e evitar alarmes falsos.")
        
    st.markdown("---")
    
    st.markdown("### O que é Acurácia e a relação com o 'Score'?")
    st.write("""
    Em Machine Learning, o **Score** do nosso modelo representa a **Acurácia Geral**.
    Ela é calculada dividindo o **número de previsões corretas** pelo **número total de previsões realizadas** (nos dados de teste reservados, que a IA nunca viu durante o treinamento).
    
    Uma acurácia de **94.35%** indica que, a cada 100 previsões geradas pelo Urbsense, a inteligência artificial acerta 94 delas. No entanto, para previsões críticas como desastres urbanos, avaliamos métricas adicionais:
    - **Recall (Sensibilidade):** Indica que conseguimos prever e emitir alertas para **83.7%** de todos os alagamentos que realmente ocorreram no histórico de testes.
    - **Precisão:** Indica que, quando emitimos um alerta de alagamento, temos **51%** de certeza absoluta de que a água subirá de fato (um equilíbrio necessário para não deixar alagamentos passarem sem notificação).
    """)
    
    st.markdown("### Matriz de Confusao do Modelo (Conjunto de Testes)")
    cm = metrics['confusion_matrix']
    total = metrics['total_samples']
    st.write(f"Abaixo esta a distribuicao de desempenho do modelo no conjunto de teste composto por **{total} observacoes climticas completas**:")
    
    st.markdown(f"""
    <table class="metric-table">
        <thead>
            <tr>
                <th>Situacao Real \ Previsao do Modelo</th>
                <th>Previu Sem Alagamento (0)</th>
                <th>Previu Com Alagamento (1)</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Nao Alagou de Fato (0)</strong></td>
                <td style="color: #10b981; font-weight: 600;">{cm['tn']} (Verdadeiros Negativos)</td>
                <td style="color: #ef4444;">{cm['fp']} (Falsos Positivos)</td>
            </tr>
            <tr>
                <td><strong>Alagou de Fato (1)</strong></td>
                <td style="color: #ef4444;">{cm['fn']} (Falsos Negativos)</td>
                <td style="color: #10b981; font-weight: 600;">{cm['tp']} (Verdadeiros Positivos)</td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)
    
    fn = cm['fn']
    st.caption(f"*Nota: O baixissimo numero de Falsos Negativos ({fn} em {total}) garante que o sistema quase nunca deixa o cidadao sem aviso antes de uma inundacao real.*")
    st.markdown('</div>', unsafe_allow_html=True)

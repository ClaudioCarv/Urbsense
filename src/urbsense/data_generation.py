import os
import sys
import glob
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Importar utilitários de geoprocessamento (features espaciais reais)
try:
    from urbsense.utils_geo import REGIOES_FEATURES
    _GEO_AVAILABLE = True
except Exception as e:
    print(f"[AVISO] utils_geo indisponível: {e}")
    _GEO_AVAILABLE = False

# Cálculo astronômico de fase lunar
try:
    import ephem
    _EPHEM_AVAILABLE = True
except ImportError:
    print("[AVISO] ephem indisponível. Usando fallback de maré simplificada.")
    _EPHEM_AVAILABLE = False

# Definição das 13 regiões críticas monitoradas em João Pessoa/PB
REGIOES = {
    'Altiplano': {'lat': -7.135093, 'lon': -34.828689},
    'Bessa': {'lat': -7.067171, 'lon': -34.843464},
    'Cristo': {'lat': -7.160496, 'lon': -34.876962},
    'Bancários': {'lat': -7.14616, 'lon': -34.836107},
    'Centro/Varadouro': {'lat': -7.116757, 'lon': -34.888832},
    'Mangabeira': {'lat': -7.176024, 'lon': -34.834046},
    'Bairro das Indústrias': {'lat': -7.183436, 'lon': -34.921617},
    'Cabo Branco': {'lat': -7.132125, 'lon': -34.820958},
    'Torre': {'lat': -7.126307, 'lon': -34.861586},
    'Geisel': {'lat': -7.178227, 'lon': -34.869372},
    'Manaíra': {'lat': -7.105051, 'lon': -34.835136},
    'Valentina': {'lat': -7.198319, 'lon': -34.847311},
    'Cruz das Armas': {'lat': -7.14456, 'lon': -34.888181}
}


def get_moon_phase_factor(dt: datetime) -> float:
    """Calcula o fator de amplitude da maré baseado na fase astronômica real da lua."""
    if _EPHEM_AVAILABLE:
        moon = ephem.Moon(dt)
        phase_pct = moon.phase  # 0 a 100
        phase_rad = (phase_pct / 100.0) * np.pi
        factor = 0.6 + 0.4 * abs(np.cos(phase_rad))
    else:
        # Fallback sinódico
        ref_new_moon = datetime(2026, 6, 25, 1, 32, 0)
        synodic_period = 29.530588
        elapsed_days = (dt - ref_new_moon).total_seconds() / 86400.0
        phase_frac = (elapsed_days % synodic_period) / synodic_period
        factor = 0.6 + 0.4 * abs(np.cos(np.pi * ((1.0 - np.cos(2 * np.pi * phase_frac)) / 2.0)))
    return float(factor)


def estimate_tide_at(dt: datetime) -> float:
    """Estima o nível da maré em Cabedelo/João Pessoa no timestamp fornecido."""
    epoch = datetime(2026, 1, 1, 0, 0, 0)
    delta_hours = (dt - epoch).total_seconds() / 3600.0
    sine_tide = np.sin(2 * np.pi * delta_hours / 12.42)
    moon_factor = get_moon_phase_factor(dt)
    amplitude = moon_factor * 1.5
    tide = 1.3 + amplitude * sine_tide
    return float(np.clip(tide, 0.0, 2.8))


def clean_hour(h):
    """Normaliza o formato da hora do INMET para HH:MM."""
    h_str = str(h).upper().replace('UTC', '').replace(':', '').strip()
    if len(h_str) == 4:
        return f"{h_str[0:2]}:{h_str[2:4]}"
    elif len(h_str) == 2:
        return f"{h_str}:00"
    elif len(h_str) == 1:
        return f"0{h_str}:00"
    return "00:00"


def clean_float_col(series):
    """Converte uma coluna inteira do pandas para float de forma vetorizada ultra-rápida."""
    # Substituir ',' por '.' e remover espaços
    cleaned = series.astype(str).str.replace(',', '.', regex=False).str.strip()
    # Substituir marcadores de nulo comuns por NaN
    cleaned = cleaned.replace({
        '-9999': np.nan, '-9999.0': np.nan, '-9999,0': np.nan, 
        'nan': np.nan, '': np.nan, 'None': np.nan
    })
    return pd.to_numeric(cleaned, errors='coerce')


def load_inmet_weather_data(historico_dir='data/historico_JP'):
    """Carrega, unifica e limpa os arquivos históricos do INMET de 2010 a 2024."""
    csv_pattern = os.path.join(historico_dir, "*.CSV")
    csv_files = glob.glob(csv_pattern)
    
    if not csv_files:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em: {historico_dir}")
        
    print(f"Encontrados {len(csv_files)} arquivos CSV de histórico do INMET.")
    all_dfs = []
    
    for filepath in csv_files:
        print(f"  Lendo: {os.path.basename(filepath)}...")
        # Ignora as 8 primeiras linhas de metadados
        df = pd.read_csv(filepath, sep=';', skiprows=8, encoding='latin1')
        
        # Filtrar apenas as colunas que nos interessam baseadas no índice posicional
        # 0: Data, 1: Hora, 2: Precipitação, 3: Pressão, 7: Temperatura, 15: Umidade, 18: Velocidade Vento
        df_clean = df.iloc[:, [0, 1, 2, 3, 7, 15, 18]].copy()
        df_clean.columns = ['data_raw', 'hora_raw', 'chuva_1h', 'pressao_atmosferica', 'temperatura', 'umidade', 'velocidade_vento']
        
        all_dfs.append(df_clean)
        
    df_merged = pd.concat(all_dfs, ignore_index=True)
    
    # Processar Data e Hora para criar o timestamp datetime
    df_merged['data_clean'] = df_merged['data_raw'].astype(str).str.replace('/', '-', regex=False)
    
    # Limpeza da hora de forma vetorizada rápida
    # Como as horas são poucas variações distintas, podemos mapear de forma eficiente
    unique_hours = df_merged['hora_raw'].dropna().unique()
    hour_mapping = {h: clean_hour(h) for h in unique_hours}
    df_merged['hora_clean'] = df_merged['hora_raw'].map(hour_mapping)
    
    df_merged['timestamp'] = pd.to_datetime(df_merged['data_clean'] + ' ' + df_merged['hora_clean'], errors='coerce')
    df_merged = df_merged.dropna(subset=['timestamp'])
    
    # Limpar as colunas numéricas de forma vetorizada rápida
    cols_to_clean = ['chuva_1h', 'pressao_atmosferica', 'temperatura', 'umidade', 'velocidade_vento']
    for col in cols_to_clean:
        df_merged[col] = clean_float_col(df_merged[col])
        
    # Ordenar por tempo para calcular as médias acumuladas corretamente
    df_merged = df_merged.sort_values('timestamp').reset_index(drop=True)
    
    # Imputar dados faltantes usando interpolação para variáveis continuas
    # Chuva: assume-se 0.0 na ausência de dados
    df_merged['chuva_1h'] = df_merged['chuva_1h'].fillna(0.0)
    
    # Outras colunas: interpolação linear limitada a 3 horas consecutivas (ou forward/backward fill)
    for col in ['pressao_atmosferica', 'temperatura', 'umidade', 'velocidade_vento']:
        df_merged[col] = df_merged[col].interpolate(method='linear', limit=3)
        # Preencher NaNs residuais nas pontas
        df_merged[col] = df_merged[col].ffill().bfill()
        
    # Calcular chuva acumulada de 3h e 6h usando rolling window de série temporal real
    # Como a série temporal pode ter furos ou múltiplos registros em um mesmo timestamp,
    # agrupamos/reamostramos de hora em hora primeiro para ter certeza do rolling window de 1h
    df_merged = df_merged.drop_duplicates(subset=['timestamp']).set_index('timestamp')
    
    # Reindexar para garantir série contínua com passo de 1 hora
    all_hours = pd.date_range(start=df_merged.index.min(), end=df_merged.index.max(), freq='h')
    df_merged = df_merged.reindex(all_hours)
    
    # Limpar eventuais NaNs pós-reindexação
    df_merged['chuva_1h'] = df_merged['chuva_1h'].fillna(0.0)
    for col in ['pressao_atmosferica', 'temperatura', 'umidade', 'velocidade_vento']:
        df_merged[col] = df_merged[col].interpolate(method='linear').ffill().bfill()
        
    # Agora calcular os acumulados reais com janela deslizante temporal de 3h e 6h
    df_merged['chuva_3h'] = df_merged['chuva_1h'].rolling(3, min_periods=1).sum()
    df_merged['chuva_6h'] = df_merged['chuva_1h'].rolling(6, min_periods=1).sum()
    
    df_merged = df_merged.reset_index().rename(columns={'index': 'timestamp'})
    print(f"Processados {len(df_merged)} registros horários contínuos de 2010 a 2024.")
    return df_merged


def generate_historical_data_for_regions(seed=42):
    """
    Usa o clima real de João Pessoa do INMET para simular alagamentos baseando-se nas regras físicas
    locais de cada bairro e estimativa astronômica precisa da maré com o ephem.
    """
    np.random.seed(seed)
    
    # 1. Carregar dados reais consolidados do INMET
    df_weather = load_inmet_weather_data()
    
    # 2. Carregar as características geográficas de cada bairro
    features_map = REGIOES_FEATURES if _GEO_AVAILABLE else {
        'Altiplano': {'dist_rio_km': 0.6807, 'dist_favela_km': 0.3185, 'altitude_m': 33.0},
        'Bessa': {'dist_rio_km': 0.5236, 'dist_favela_km': 0.5101, 'altitude_m': 5.5},
        'Cristo': {'dist_rio_km': 0.9025, 'dist_favela_km': 0.0042, 'altitude_m': 46.0},
        'Bancários': {'dist_rio_km': 0.3130, 'dist_favela_km': 0.2616, 'altitude_m': 30.5},
        'Centro/Varadouro': {'dist_rio_km': 0.4956, 'dist_favela_km': 0.2740, 'altitude_m': 16.0},
        'Mangabeira': {'dist_rio_km': 0.4943, 'dist_favela_km': 0.2986, 'altitude_m': 35.5},
        'Bairro das Indústrias': {'dist_rio_km': 1.3212, 'dist_favela_km': 0.1124, 'altitude_m': 49.5},
        'Cabo Branco': {'dist_rio_km': 1.3102, 'dist_favela_km': 0.5528, 'altitude_m': 3.5},
        'Torre': {'dist_rio_km': 1.0093, 'dist_favela_km': 0.7095, 'altitude_m': 36.5},
        'Geisel': {'dist_rio_km': 0.7135, 'dist_favela_km': 0.7196, 'altitude_m': 46.0},
        'Manaíra': {'dist_rio_km': 0.5843, 'dist_favela_km': 0.5177, 'altitude_m': 4.5},
        'Valentina': {'dist_rio_km': 0.0593, 'dist_favela_km': 0.0, 'altitude_m': 31.5},
        'Cruz das Armas': {'dist_rio_km': 0.4570, 'dist_favela_km': 0.2376, 'altitude_m': 37.0}
    }
    
    # 3. Amostragem inteligente de timestamps (foco nos períodos de chuva + controle de secos)
    # Seleciona todos os timestamps onde houve alguma chuva nas últimas 6h
    chuva_idx = df_weather[df_weather['chuva_6h'] > 0.0].index.tolist()
    seco_idx = df_weather[df_weather['chuva_6h'] == 0.0].index.tolist()
    
    # Pegamos todas as horas chuvosas (para maximizar exemplos positivos), limitadas a 20.000 para performance
    n_chuva = min(len(chuva_idx), 20000)
    selected_chuva = np.random.choice(chuva_idx, size=n_chuva, replace=False)
    
    # Selecionamos a mesma quantidade de horas secas para controle
    n_seco = min(len(seco_idx), n_chuva)
    selected_seco = np.random.choice(seco_idx, size=n_seco, replace=False)
    
    selected_indices = np.concatenate([selected_chuva, selected_seco])
    df_sampled = df_weather.iloc[selected_indices].copy()
    
    # Calcular o nível da maré astronômica para cada timestamp selecionado
    print("Calculando níveis de maré com ancoragem lunar real astronômica...")
    df_sampled['nivel_mare'] = df_sampled['timestamp'].apply(estimate_tide_at)
    
    # Otimização crucial: convertemos o DataFrame amostrado para uma lista de dicionários.
    # Iterar sobre registros em dicionários é ordens de grandeza mais rápido do que .iterrows().
    records = df_sampled.to_dict('records')
    print(f"Iniciando simulações regionais para {len(records)} instâncias climáticas selecionadas...")
    
    all_data = []
    
    for regiao, coords in REGIOES.items():
        print(f"Simulando alagamentos históricos para o bairro: {regiao}...")
        
        feats = features_map.get(regiao, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
        dist_rio = feats['dist_rio_km']
        dist_favela = feats['dist_favela_km']
        altitude = feats['altitude_m']
        
        hidro_factor = max(0.7, 1.6 - (dist_rio * 0.4))
        altitude_factor = max(0.6, 1.4 - (altitude / 40.0))
        favela_factor = max(1.0, 1.5 - (dist_favela * 0.8))
        
        for row in records:
            c1 = row['chuva_1h']
            c3 = row['chuva_3h']
            c6 = row['chuva_6h']
            mare = row['nivel_mare']
            
            if c6 < 2.0:
                prob = 0.0
            else:
                prob = 0.02 # risco basal residual
                
                if regiao == 'Altiplano':
                    if mare > 2.0:
                        prob += 0.20
                        if c1 > 15: prob += 0.40
                        if c3 > 30: prob += 0.30
                    else:
                        if c1 > 25: prob += 0.45
                        if c3 > 40: prob += 0.35
                    if c1 > 35: prob += 0.40
                    
                elif regiao == 'Bessa':
                    if mare > 2.2:
                        prob += 0.45
                        if c1 > 8: prob += 0.40
                        if c3 > 18: prob += 0.30
                    elif mare > 1.7:
                        prob += 0.15
                        if c1 > 15: prob += 0.35
                    else:
                        if c1 > 35: prob += 0.35
                        if c3 > 50: prob += 0.20
                        
                elif regiao == 'Cristo':
                    if c1 > 22:
                        prob += 0.70
                    elif c1 > 12:
                        prob += 0.35
                    if c3 > 35:
                        prob += 0.20
                        
                elif regiao == 'Bancários':
                    if c3 > 38:
                        prob += 0.55
                    elif c3 > 20:
                        prob += 0.20
                    if c1 > 25:
                        prob += 0.35
                    if c6 > 60:
                        prob += 0.15
                        
                elif regiao == 'Centro/Varadouro':
                    mare_factor = 0.15 if mare > 2.0 else 0.0
                    prob += mare_factor
                    if c6 > 55:
                        prob += 0.50
                    elif c6 > 30:
                        prob += 0.25
                    if c3 > 30:
                        prob += 0.25
                        
                elif regiao == 'Mangabeira':
                    if c1 > 24:
                        prob += 0.50
                    elif c1 > 15:
                        prob += 0.25
                    if c3 > 42:
                        prob += 0.40
                    elif c3 > 25:
                        prob += 0.15
                        
                elif regiao == 'Bairro das Indústrias':
                    if c6 > 52:
                        prob += 0.55
                    elif c6 > 32:
                        prob += 0.25
                    if c3 > 35:
                        prob += 0.25
                    if c1 > 25:
                        prob += 0.20
                        
                elif regiao == 'Cabo Branco':
                    if mare > 2.0:
                        prob += 0.35
                        if c1 > 12: prob += 0.40
                        if c3 > 22: prob += 0.20
                    else:
                        if c1 > 25: prob += 0.40
                        if c3 > 45: prob += 0.25
                    if c1 > 35: prob += 0.30
                    
                elif regiao == 'Torre':
                    if c6 > 48:
                        prob += 0.50
                    elif c6 > 28:
                        prob += 0.25
                    if c3 > 30:
                        prob += 0.25
                    if c1 > 25:
                        prob += 0.15
                        
                elif regiao == 'Geisel':
                    if c1 > 20:
                        prob += 0.50
                    elif c1 > 12:
                        prob += 0.25
                    if c3 > 38:
                        prob += 0.35
                    elif c3 > 22:
                        prob += 0.15
 
                elif regiao == 'Manaíra':
                    if mare > 2.0:
                        prob += 0.25
                        if c3 > 25: prob += 0.30
                        if c6 > 40: prob += 0.20
                    else:
                        if c1 > 20: prob += 0.20
                        if c3 > 35: prob += 0.15
 
                elif regiao == 'Valentina':
                    if c1 > 25:
                        prob += 0.35
                    elif c1 > 15:
                        prob += 0.15
                    if c3 > 45:
                        prob += 0.25
                    if c6 > 60:
                        prob += 0.10
 
                elif regiao == 'Cruz das Armas':
                    if mare > 2.0:
                        prob += 0.35
                        if c1 > 10: prob += 0.40
                        if c3 > 20: prob += 0.30
                        if c6 > 40: prob += 0.20
                    else:
                        if c1 > 15: prob += 0.30
                        if c3 > 30: prob += 0.20
                        if c6 > 50: prob += 0.15
 
            p = np.clip(prob * hidro_factor * altitude_factor * favela_factor, 0.0, 1.0)
            flood_occurred = int(np.random.uniform(0, 1) < p)
            
            all_data.append({
                'timestamp': row['timestamp'],
                'regiao': regiao,
                'latitude': coords['lat'],
                'longitude': coords['lon'],
                'temperatura': np.round(row['temperatura'], 1),
                'umidade': np.round(row['umidade'], 1),
                'velocidade_vento': np.round(row['velocidade_vento'], 1),
                'pressao_atmosferica': np.round(row['pressao_atmosferica'], 1),
                'nivel_mare': np.round(mare, 2),
                'chuva_1h': np.round(c1, 1),
                'chuva_3h': np.round(c3, 1),
                'chuva_6h': np.round(c6, 1),
                'dist_rio_km': dist_rio,
                'dist_favela_km': dist_favela,
                'altitude_m': altitude,
                'alagamento_ocorrido': flood_occurred
            })
            
    df = pd.DataFrame(all_data)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


if __name__ == "__main__":
    print("Iniciando geração de dados baseada em dados reais de João Pessoa (INMET)...")
    try:
        df = generate_historical_data_for_regions()
        
        os.makedirs('data', exist_ok=True)
        output_path = 'data/historical_flood_data.csv'
        df.to_csv(output_path, index=False)
        
        print("\n" + "="*45)
        print("DADOS HISTÓRICOS REGIONAIS INMET GERADOS COM SUCESSO!")
        print("="*45)
        print(f"Salvo em: {output_path}")
        print(f"Total de registros: {len(df)}")
        print(f"Total de casos com alagamento: {df['alagamento_ocorrido'].sum()} ({df['alagamento_ocorrido'].mean()*100:.2f}%)")
        
        print("\nCasos de alagamento por região:")
        for reg in df['regiao'].unique():
            reg_df = df[df['regiao'] == reg]
            alag = reg_df['alagamento_ocorrido'].sum()
            pct = reg_df['alagamento_ocorrido'].mean() * 100
            print(f"- {reg:<25}: {alag} casos ({pct:.1f}%)")
        print("="*45)
    except Exception as e:
        print(f"\n[ERRO CRÍTICO] Falha na geração dos dados: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Importar utilitário de geoprocessamento (distância à rede hídrica real)
try:
    from urbsense.utils_geo import build_region_distances
    _GEO_AVAILABLE = True
except Exception as e:
    print(f"[AVISO] utils_geo indisponível: {e}")
    _GEO_AVAILABLE = False

# Definição das regiões com suas respectivas coordenadas geográficas aproximadas
# Adicionados Mangabeira e Bairro das Indústrias
REGIOES = {
    'Altiplano': {'lat': -7.1218, 'lon': -34.8315},
    'Bessa': {'lat': -7.0691, 'lon': -34.8291},
    'Cristo': {'lat': -7.1585, 'lon': -34.8770},
    'Bancários': {'lat': -7.1500, 'lon': -34.8450},
    'Centro/Varadouro': {'lat': -7.1198, 'lon': -34.8870},
    'Mangabeira': {'lat': -7.1667, 'lon': -34.8250},
    'Bairro das Indústrias': {'lat': -7.1700, 'lon': -34.9000}
}

def generate_historical_data_for_regions(n_samples_per_region=1000, seed=42):
    """
    Gera um dataset fictício e realista de condições climáticas e marés
    para prever alagamentos de forma segmentada por regiões críticas em João Pessoa/PB.
    Inclui a feature 'dist_rio_km' calculada a partir do shapefile real de hidrografia.
    """
    np.random.seed(seed)
    
    all_data = []
    
    # Calcular distâncias reais de cada bairro à rede hídrica via shapefile
    print("Calculando distancias reais a rede hidrica (shapefile)...")
    if _GEO_AVAILABLE:
        dist_rio_map = build_region_distances(REGIOES)
    else:
        # Fallback com estimativas manuais caso o shapefile não esteja disponível
        dist_rio_map = {
            'Altiplano': 2.1, 'Bessa': 0.3, 'Cristo': 1.8,
            'Bancarios': 2.4, 'Centro/Varadouro': 0.8,
            'Mangabeira': 3.1, 'Bairro das Industrias': 0.6
        }
    print("Distancias calculadas com sucesso!\n")
    
    # Gerar timestamps históricos nos últimos 2 anos
    start_date = datetime(2024, 1, 1)
    
    for regiao, coords in REGIOES.items():
        print(f"Gerando dados históricos para a região: {regiao}...")
        
        # Gerar timestamps únicos para a região para simular observações independentes
        timestamps = [start_date + timedelta(hours=i*8 + np.random.randint(-2, 3)) for i in range(n_samples_per_region)]
        
        # 1. Gerar variáveis meteorológicas básicas (comportamento similar para a cidade)
        temperatures = np.random.normal(loc=27.5, scale=1.8, size=n_samples_per_region)
        temperatures = np.clip(temperatures, 22.0, 33.5)
        
        humidity = np.random.normal(loc=82, scale=8, size=n_samples_per_region)
        humidity = np.clip(humidity, 55, 100)
        
        wind_speed = np.random.exponential(scale=3.2, size=n_samples_per_region)
        wind_speed = np.clip(wind_speed, 0.5, 14.0)
        
        pressure = np.random.normal(loc=1012, scale=2.5, size=n_samples_per_region)
        
        # 2. Gerar nível da maré (comportamento senoidal natural do Porto de Cabedelo)
        time_hours = np.array([(t - start_date).total_seconds() / 3600.0 for t in timestamps])
        base_tide = 1.3 + 1.0 * np.sin(2 * np.pi * time_hours / 12.42)
        tide_amplitude_modifier = 0.4 * np.sin(2 * np.pi * time_hours / (24 * 14)) # ciclo de maré de sizígia/quadratura
        tide_level = base_tide + tide_amplitude_modifier * np.sin(2 * np.pi * time_hours / 12.42)
        tide_level = np.clip(tide_level, 0.0, 2.8)
        
        # 3. Gerar dados de chuva acumulada (em mm)
        rain_probability = 0.26 # 26% de chance de chuva
        has_rain = np.random.binomial(1, rain_probability, n_samples_per_region)
        
        chuva_1h = has_rain * np.random.exponential(scale=7.5, size=n_samples_per_region)
        # Eventos extremos ocasionais
        extreme_rain_idx = np.random.choice(n_samples_per_region, size=int(n_samples_per_region * 0.025), replace=False)
        chuva_1h[extreme_rain_idx] = np.random.uniform(22.0, 58.0, len(extreme_rain_idx))
        
        chuva_3h = chuva_1h + has_rain * np.random.exponential(scale=11.0, size=n_samples_per_region)
        chuva_6h = chuva_3h + has_rain * np.random.exponential(scale=14.0, size=n_samples_per_region)
        
        # Correlação da pressão com tempestade
        pressure = pressure - (chuva_3h * 0.12)
        
        # 4. Lógica de Alagamento Específica para Cada Região (Regras Físicas Locais)
        # A distância real ao rio (dist_rio_km) potencializa o risco:
        # bairros mais próximos de rios têm maior chance de alagamento com menos chuva.
        dist_rio = dist_rio_map.get(regiao, 2.0)
        # Fator de amplificação hídrica: quanto mais próximo do rio, maior o peso (máx 1.5x, mín 0.8x)
        hidro_factor = max(0.8, 1.5 - (dist_rio * 0.3))
        
        flood_occurred = np.zeros(n_samples_per_region, dtype=int)
        
        for i in range(n_samples_per_region):
            c1 = chuva_1h[i]
            c3 = chuva_3h[i]
            c6 = chuva_6h[i]
            mare = tide_level[i]
            
            if c6 < 2.0:
                # Se quase não choveu nas últimas 6h, a chance de alagamento é nula
                prob = 0.0
            else:
                prob = 0.02 # risco basal residual
                
                if regiao == 'Altiplano':
                    # Sensível ao fluxo pluvial descendo da encosta e à maré alta
                    if mare > 2.0:
                        prob += 0.20
                        if c1 > 15: prob += 0.40
                        if c3 > 30: prob += 0.30
                    else:
                        if c1 > 25: prob += 0.45
                        if c3 > 40: prob += 0.35
                    if c1 > 35: prob += 0.40
                    
                elif regiao == 'Bessa':
                    # Altamente influenciado pelo refluxo da maré alta no canal do Bessa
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
                    # Baixada do viaduto da BR-230. Sensível a chuvas muito rápidas e intensas (chuva_1h)
                    if c1 > 22:
                        prob += 0.70
                    elif c1 > 12:
                        prob += 0.35
                    if c3 > 35:
                        prob += 0.20
                        
                elif regiao == 'Bancários':
                    # Saturação do asfalto/sistema de bueiros. Sem influência de maré.
                    if c3 > 38:
                        prob += 0.55
                    elif c3 > 20:
                        prob += 0.20
                    if c1 > 25:
                        prob += 0.35
                    if c6 > 60:
                        prob += 0.15
                        
                elif regiao == 'Centro/Varadouro':
                    # Região baixa próxima ao rio Sanhauá (alagamentos por chuva persistente longo prazo)
                    mare_factor = 0.15 if mare > 2.0 else 0.0
                    prob += mare_factor
                    if c6 > 55:
                        prob += 0.50
                    elif c6 > 30:
                        prob += 0.25
                    if c3 > 30:
                        prob += 0.25
                        
                elif regiao == 'Mangabeira':
                    # Maior bairro de JP. Muitas baixadas e solo asfalto impermeável.
                    # Sensível a chuvas rápidas (chuva 1h e 3h). Maré tem impacto zero.
                    if c1 > 24:
                        prob += 0.50
                    elif c1 > 15:
                        prob += 0.25
                    if c3 > 42:
                        prob += 0.40
                    elif c3 > 25:
                        prob += 0.15
                        
                elif regiao == 'Bairro das Indústrias':
                    # Região baixa de indústrias, cortada por córregos e pelo rio Mumbaba.
                    # Acúmulo de chuvas de médio e longo prazo (chuva 3h e 6h).
                    if c6 > 52:
                        prob += 0.55
                    elif c6 > 32:
                        prob += 0.25
                    if c3 > 35:
                        prob += 0.25
                    if c1 > 25:
                        prob += 0.20
                        
                elif regiao == 'Cabo Branco':
                    # Orla e rotatória. Fortemente influenciado por maré alta e enxurrada da encosta.
                    if mare > 2.0:
                        prob += 0.35
                        if c1 > 12: prob += 0.40
                        if c3 > 22: prob += 0.20
                    else:
                        if c1 > 25: prob += 0.40
                        if c3 > 45: prob += 0.25
                    if c1 > 35: prob += 0.30
                    
                elif regiao == 'Torre':
                    # Beira Rio. Região baixa próxima a calha fluvial. Sensível a chuvas persistentes (3h e 6h).
                    if c6 > 48:
                        prob += 0.50
                    elif c6 > 28:
                        prob += 0.25
                    if c3 > 30:
                        prob += 0.25
                    if c1 > 25:
                        prob += 0.15
                        
                elif regiao == 'Geisel':
                    # Cruzamento de avenidas com escoamento rápido na baixada. Sensível a chuvas rápidas (1h e 3h).
                    if c1 > 20:
                        prob += 0.50
                    elif c1 > 12:
                        prob += 0.25
                    if c3 > 38:
                        prob += 0.35
                    elif c3 > 22:
                        prob += 0.15
            
            p = np.clip(prob * hidro_factor, 0.0, 1.0)
            flood_occurred[i] = int(np.random.uniform(0, 1) < p)
            
        for i in range(n_samples_per_region):
            all_data.append({
                'timestamp': timestamps[i],
                'regiao': regiao,
                'latitude': coords['lat'],
                'longitude': coords['lon'],
                'temperatura': np.round(temperatures[i], 1),
                'umidade': np.round(humidity[i], 1),
                'velocidade_vento': np.round(wind_speed[i], 1),
                'pressao_atmosferica': np.round(pressure[i], 1),
                'nivel_mare': np.round(tide_level[i], 2),
                'chuva_1h': np.round(chuva_1h[i], 1),
                'chuva_3h': np.round(chuva_3h[i], 1),
                'chuva_6h': np.round(chuva_6h[i], 1),
                'dist_rio_km': dist_rio,
                'alagamento_ocorrido': flood_occurred[i]
            })
            
    df = pd.DataFrame(all_data)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df

if __name__ == "__main__":
    print("Iniciando geração de dados sintéticos para 7 regiões de João Pessoa/PB...")
    df = generate_historical_data_for_regions(n_samples_per_region=1200)
    
    os.makedirs('data', exist_ok=True)
    output_path = 'data/historical_flood_data.csv'
    df.to_csv(output_path, index=False)
    
    print("\n" + "="*45)
    print("DADOS HISTÓRICOS REGIONAIS GERADOS COM SUCESSO!")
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

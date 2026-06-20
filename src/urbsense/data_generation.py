import os
import sys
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

def generate_historical_data_for_regions(n_samples_per_region=1000, seed=42):
    """
    Gera um dataset histórico e realista de condições climáticas e marés
    para prever alagamentos de forma segmentada por regiões críticas em João Pessoa/PB.
    Inclui as features reais 'dist_rio_km', 'dist_favela_km' e 'altitude_m'
    calculadas a partir dos shapefiles da Prefeitura de João Pessoa.
    """
    np.random.seed(seed)
    
    all_data = []
    
    # Obter features espaciais de cada bairro (R-Tree ou Fallback manual coerente)
    print("Carregando feições espaciais de João Pessoa...")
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
    
    print("Características espaciais carregadas com sucesso!\n")
    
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
        chuva_1h = np.random.exponential(scale=5.0, size=n_samples_per_region)
        chuva_3h = chuva_1h + np.random.exponential(scale=6.0, size=n_samples_per_region)
        chuva_6h = chuva_3h + np.random.exponential(scale=8.0, size=n_samples_per_region)
        # NOTA: tide_level já foi calculado corretamente no passo 2 (modelo harmônico
        # senoidal com ciclo semi-diurno + sizígia/quadratura). Antes havia uma linha
        # aqui que sobrescrevia esse cálculo com ruído uniforme aleatório
        # (np.random.uniform(0.1, 2.8, ...)), descartando toda a física da maré e
        # quebrando a correlação tempo→maré para as 6 regiões que dependem dela
        # (Bessa, Cabo Branco, Cruz das Armas, Altiplano, Manaíra, Centro/Varadouro).
        
        
        # 4. Lógica de Alagamento Específica para Cada Região (Regras Físicas Locais)
        feats = features_map.get(regiao, {'dist_rio_km': 1.0, 'dist_favela_km': 1.0, 'altitude_m': 20.0})
        dist_rio = feats['dist_rio_km']
        dist_favela = feats['dist_favela_km']
        altitude = feats['altitude_m']
        
        # Fator de amplificação hídrica (proximidade ao rio): mais próximo -> maior risco
        hidro_factor = max(0.7, 1.6 - (dist_rio * 0.4))
        
        # Fator de altitude: altitudes menores aumentam o risco de alagamento por acúmulo de água
        altitude_factor = max(0.6, 1.4 - (altitude / 40.0))
        
        # Fator favela: proximidade com comunidades (drenagem pluvial frágil) amplia o risco
        favela_factor = max(1.0, 1.5 - (dist_favela * 0.8))
        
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

                elif regiao == 'Manaíra':
                    # Litoral sul. Sensível a maré alta e chuvas moderadas.
                    if mare > 2.0:
                        prob += 0.25
                        if c3 > 25: prob += 0.30
                        if c6 > 40: prob += 0.20
                    else:
                        if c1 > 20: prob += 0.20
                        if c3 > 35: prob += 0.15

                elif regiao == 'Valentina':
                    # Região elevada (50m). Menos sensível a alagamentos, mas vulnerável a chuvas intensas.
                    if c1 > 25:
                        prob += 0.35
                    elif c1 > 15:
                        prob += 0.15
                    if c3 > 45:
                        prob += 0.25
                    if c6 > 60:
                        prob += 0.10

                elif regiao == 'Cruz das Armas':
                    # Próximo ao rio Sanhauá (0.2km) e favelas (0.1km). Muito sensível a maré e chuva.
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
                'dist_favela_km': dist_favela,
                'altitude_m': altitude,
                'alagamento_ocorrido': flood_occurred[i]
            })
            
    df = pd.DataFrame(all_data)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df

if __name__ == "__main__":
    print("Iniciando geração de dados sintéticos para 13 regiões de João Pessoa/PB...")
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

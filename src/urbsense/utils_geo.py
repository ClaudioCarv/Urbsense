"""
utils_geo.py
------------
Utilitários de geoprocessamento para o Urbsense.
Lê os shapefiles de hidrografia, favelas e curvas de nível de João Pessoa
e calcula as features geoespaciais reais para cada bairro monitorado.
"""

import os
import geopandas as gpd
from shapely.geometry import Point
from functools import lru_cache

# Caminhos padrões para os shapefiles
SHAPEFILE_HYDRO_PATH = "shapefiles/hidro/hidrografia.shp"
SHAPEFILE_FAVELAS_PATH = "shapefiles/favela_comunidade_urbana/favela_comunidade_urbana.shp"
SHAPEFILE_CURVAS_PATH = "shapefiles/curvas_nivel/Curvas_João_Pessoa_2022.shp"

# CRS métrico adequado para João Pessoa (SIRGAS 2000 / UTM zone 25S)
# Garante que as distâncias sejam calculadas em metros
CRS_METRIC = "EPSG:31985"

# Tabela estática de features geoespaciais reais pré-calculadas para os 10 bairros monitorados.
# Isso evita o carregamento de shapefiles pesados (como o de curvas de nível de 522MB)
# na nuvem do Streamlit, prevenindo falhas de memória (Out Of Memory).
REGIOES_FEATURES = {
    'Altiplano': {
        'dist_rio_km': 0.6807,
        'dist_favela_km': 0.3185,
        'altitude_m': 33.0
    },
    'Bessa': {
        'dist_rio_km': 0.5236,
        'dist_favela_km': 0.5101,
        'altitude_m': 5.5
    },
    'Cristo': {
        'dist_rio_km': 0.9025,
        'dist_favela_km': 0.0042,
        'altitude_m': 46.0
    },
    'Bancários': {
        'dist_rio_km': 0.313,
        'dist_favela_km': 0.2616,
        'altitude_m': 30.5
    },
    'Centro/Varadouro': {
        'dist_rio_km': 0.4956,
        'dist_favela_km': 0.274,
        'altitude_m': 16.0
    },
    'Mangabeira': {
        'dist_rio_km': 0.4943,
        'dist_favela_km': 0.2986,
        'altitude_m': 35.5
    },
    'Bairro das Indústrias': {
        'dist_rio_km': 1.3212,
        'dist_favela_km': 0.1124,
        'altitude_m': 49.5
    },
    'Cabo Branco': {
        'dist_rio_km': 1.3102,
        'dist_favela_km': 0.5528,
        'altitude_m': 3.5
    },
    'Torre': {
        'dist_rio_km': 1.0093,
        'dist_favela_km': 0.7095,
        'altitude_m': 36.5
    },
    'Geisel': {
        'dist_rio_km': 0.7135,
        'dist_favela_km': 0.7196,
        'altitude_m': 46.0
    },
    'Manaíra': {
        'dist_rio_km': 0.5843,
        'dist_favela_km': 0.5177,
        'altitude_m': 4.5
    },
    'Valentina': {
        'dist_rio_km': 0.0593,
        'dist_favela_km': 0.0,
        'altitude_m': 31.5
    },
    'Cruz das Armas': {
        'dist_rio_km': 0.457,
        'dist_favela_km': 0.2376,
        'altitude_m': 37.0
    }
}


@lru_cache(maxsize=1)
def load_gdfs():
    """
    Carrega e projeta os shapefiles de hidrografia, favelas e curvas de nível.
    Lança FileNotFoundError se algum arquivo crucial não existir.
    """
    for p in [SHAPEFILE_HYDRO_PATH, SHAPEFILE_FAVELAS_PATH, SHAPEFILE_CURVAS_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Arquivo shapefile não encontrado em: '{p}'")

    print("[utils_geo] Carregando hidrografia...")
    hydro = gpd.read_file(SHAPEFILE_HYDRO_PATH)
    print("[utils_geo] Carregando favelas...")
    favelas = gpd.read_file(SHAPEFILE_FAVELAS_PATH)
    print("[utils_geo] Carregando curvas de nível (522MB)...")
    curvas = gpd.read_file(SHAPEFILE_CURVAS_PATH)

    # Reprojetar todos para o CRS métrico
    for name, gdf in [("hydro", hydro), ("favelas", favelas), ("curvas", curvas)]:
        if gdf.crs is None or gdf.crs.to_epsg() != 31985:
            gdf.to_crs(epsg=31985, inplace=True)

    return hydro, favelas, curvas


def get_spatial_features(lat: float, lon: float) -> dict:
    """
    Calcula dinamicamente as features espaciais (dist_rio_km, dist_favela_km e altitude_m)
    para qualquer par de coordenadas (lat, lon) usando os shapefiles e indexação R-Tree.
    
    Retorna um dicionário com as chaves correspondentes.
    """
    try:
        hydro, favelas, curvas = load_gdfs()

        # Criar ponto projetado
        pt_wgs84 = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")
        pt_metric = pt_wgs84.to_crs(epsg=31985).iloc[0]

        # 1. Distância ao rio
        nearest_hydro_idx = hydro.sindex.nearest(pt_metric, return_all=False)[1][0]
        dist_rio = pt_metric.distance(hydro.geometry.iloc[nearest_hydro_idx]) / 1000.0

        # 2. Distância à favela
        nearest_favela_idx = favelas.sindex.nearest(pt_metric, return_all=False)[1][0]
        dist_favela = pt_metric.distance(favelas.geometry.iloc[nearest_favela_idx]) / 1000.0

        # 3. Altitude (Curva de nível mais próxima)
        nearest_curva_idx = curvas.sindex.nearest(pt_metric, return_all=False)[1][0]
        altitude = float(curvas.iloc[nearest_curva_idx]['cota'])

        return {
            'dist_rio_km': round(dist_rio, 4),
            'dist_favela_km': round(dist_favela, 4),
            'altitude_m': altitude
        }
    except FileNotFoundError as e:
        print(f"[utils_geo] AVISO: Shapefiles indisponíveis ({e}). Retornando valores nulos.")
        return {'dist_rio_km': -1.0, 'dist_favela_km': -1.0, 'altitude_m': -1.0}
    except Exception as e:
        print(f"[utils_geo] Erro ao calcular feições espaciais: {e}")
        return {'dist_rio_km': -1.0, 'dist_favela_km': -1.0, 'altitude_m': -1.0}


def build_region_distances(regioes: dict) -> dict[str, float]:
    """
    Mantido por compatibilidade com scripts antigos. Retorna dist_rio_km.
    """
    distancias = {}
    for nome, coords in regioes.items():
        if nome in REGIOES_FEATURES:
            distancias[nome] = REGIOES_FEATURES[nome]['dist_rio_km']
        else:
            feat = get_spatial_features(coords['lat'], coords['lon'])
            distancias[nome] = feat['dist_rio_km']
    return distancias


if __name__ == "__main__":
    print("Testando utilitários de geoprocessamento...")
    for reg, feat in REGIOES_FEATURES.items():
        print(f"{reg} -> Rio: {feat['dist_rio_km']} km | Favela: {feat['dist_favela_km']} km | Altitude: {feat['altitude_m']} m")

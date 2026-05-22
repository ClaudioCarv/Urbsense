"""
utils_geo.py
------------
Utilitários de geoprocessamento para o Urbsense.
Lê o shapefile de hidrografia de João Pessoa e calcula a distância
de cada ponto (bairro) à rede hídrica mais próxima.
"""

import os
import geopandas as gpd
from shapely.geometry import Point
from functools import lru_cache

# Caminho padrão para o shapefile de hidrografia
SHAPEFILE_PATH = "shapefile(hidro)/hidrografia.shp"

# CRS métrico adequado para João Pessoa (SIRGAS 2000 / UTM zone 25S)
# Garante que a distância seja calculada em metros e não em graus
CRS_METRIC = "EPSG:31985"


@lru_cache(maxsize=1)
def load_hydrography() -> gpd.GeoDataFrame:
    """
    Carrega o shapefile de hidrografia de João Pessoa e reprojecta para
    um sistema de coordenadas métrico (SIRGAS 2000 / UTM zone 25S),
    necessário para calcular distâncias em metros.

    Retorna um GeoDataFrame com a rede hídrica reprojectada.
    Lança FileNotFoundError se o shapefile não for encontrado.
    """
    if not os.path.exists(SHAPEFILE_PATH):
        raise FileNotFoundError(
            f"Shapefile de hidrografia não encontrado em: '{SHAPEFILE_PATH}'\n"
            "Certifique-se de que a pasta 'shapefile(hidro)' existe na raiz do projeto."
        )

    hydro = gpd.read_file(SHAPEFILE_PATH)

    # Reprojectar para métrico, se necessário
    if hydro.crs is None or hydro.crs.to_epsg() != 31985:
        hydro = hydro.to_crs(epsg=31985)

    return hydro


def get_distance_to_nearest_river(lat: float, lon: float) -> float:
    """
    Calcula a distância (em km) entre um ponto (lat, lon em WGS84)
    e a linha hídrica mais próxima no shapefile de hidrografia de JP.

    Parâmetros
    ----------
    lat : float  — Latitude em graus decimais (WGS84)
    lon : float  — Longitude em graus decimais (WGS84)

    Retorna
    -------
    float — Distância em quilômetros até o trecho hídrico mais próximo.
            Retorna -1.0 se o shapefile não estiver disponível.
    """
    try:
        hydro = load_hydrography()

        # Criar o ponto de interesse em WGS84 e reprojectar para métrico
        point_wgs84 = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")
        point_metric = point_wgs84.to_crs(epsg=31985).iloc[0]

        # Calcular distância ao trecho mais próximo (em metros) e converter para km
        min_dist_m = hydro.geometry.distance(point_metric).min()
        return round(min_dist_m / 1000.0, 4)

    except FileNotFoundError as e:
        print(f"[utils_geo] AVISO: {e}")
        return -1.0
    except Exception as e:
        print(f"[utils_geo] Erro ao calcular distância hídrica: {e}")
        return -1.0


# Tabela pré-calculada das distâncias para as regiões do Urbsense
# Gerada chamando get_distance_to_nearest_river para cada bairro.
# Usada em data_generation.py para injetar a feature sem recalcular a cada amostra.
REGIOES_DIST_RIO: dict[str, float] = {}


def build_region_distances(regioes: dict) -> dict[str, float]:
    """
    Recebe o dicionário de regiões no formato:
        {'NomeBairro': {'lat': float, 'lon': float}, ...}
    e retorna um dicionário com a distância (km) de cada bairro ao rio mais próximo.

    Exemplo de retorno:
        {'Altiplano': 1.23, 'Bessa': 0.45, ...}
    """
    distancias = {}
    for nome, coords in regioes.items():
        dist = get_distance_to_nearest_river(coords['lat'], coords['lon'])
        distancias[nome] = dist
        print(f"  Região '{nome}': {dist:.3f} km do trecho hídrico mais próximo")
    return distancias


if __name__ == "__main__":
    # Teste rápido: calcular distância do Centro/Varadouro ao rio
    print("Testando utilitário de geoprocessamento...")
    dist = get_distance_to_nearest_river(-7.1198, -34.8870)
    if dist >= 0:
        print(f"Centro/Varadouro -> Rio mais proximo: {dist:.3f} km")
    else:
        print("Shapefile não disponível. Verifique a pasta shapefile(hidro)/.")

# Urbsense - Sistema de Previsão de Alagamentos para João Pessoa/PB

## Visão Geral

Urbsense é um sistema inteligente de previsão e monitoramento de alagamentos urbano desenvolvido especificamente para João Pessoa, Paraíba. O aplicativo combina machine learning com dados meteorológicos em tempo real e simulação de maré estuarina para prever a probabilidade de alagamento em 7 regiões críticas da cidade.

## Como Funciona

### Fontes de Dados

1. **Dados Meteorológicos em Tempo Real** (via API Open-Meteo):
   - Temperatura
   - Umidade relativa
   - Velocidade do vento
   - Pressão atmosférica
   - Precipitação (últimas 1h, 3h, 6h)

2. **Simulação de Maré Estuarina**:
   - Como a API Open-Meteo não fornece dados de maré, implementamos um modelo físico baseado em componentes harmônicos
   - Simula o padrão semi-diurno da maré de João Pessoa (período de ~12,42 horas)
   - Inclui variações de amplitude relacionadas ao ciclo lunar (~14,77 dias)
   - Limitado entre 0,0m e 2,8m (faixa observada historicamente para JP)

3. **Dados Geográficos e Vulnerabilidade**:
   - Distâncias reais ao rio calculadas a partir de shapefile de hidrografia de João Pessoa
   - Informações de vulnerabilidade específicas para cada região crítica

### Modelo de Machine Learning

- Utiliza um pipeline de ML treinado com dados históricos de clima e ocorrências de alagamento
- Features de entrada:
  - Temperatura (°C)
  - Umidade (%)
  - Velocidade do vento (m/s)
  - Pressão atmosférica (hPa)
  - Nível da maré (m)
  - Chuva dos últimos 1h, 3h, 6h (mm)
  - Distância ao rio (km)
  - Região (variável categórica)
- Saída: Probabilidade de alagamento (0-100%)

### Regiões Monitoradas

O sistema analisa 7 regiões historicamente vulneráveis a alagamentos em João Pessoa:

1. **Altiplano** - Sensível ao fluxo pluvial descendo das encostas e maré alta represando a foz de Cabo Branco
2. **Bessa** - Altamente sensível ao refluxo da maré alta no Canal do Bessa
3. **Cristo** - Ponto baixo no viaduto da BR-230, sensível a chuvas fortes de curto prazo
4. **Bancários** - Saturação rápida do solo e asfalto, alaga por deficiência de escoamento
5. **Centro/Varadouro** - Baixa histórica próxima ao leito do Rio Sanhauá
6. **Mangabeira** - Maior bairro de JP, muitas baixadas e solo impermeável
7. **Bairro das Indústrias** - Região baixa industrial, sensível a transbordamentos por acúmulo de chuvas

## Funcionalidades Principais

### Painel de Monitoramento & Risco
- Mapa interativo de risco com cores probabilísticas (Baixo, Médio, Alto, Crítico)
- Previsão detalhada por bairro selecionado
- Exibição das condições meteorológicas correntes
- Controles para alternar entre modo Tempo Real (API Open-Meteo) e Simulador Manual

### Confiabilidade da IA
- Métricas de desempenho do modelo:
  - Acurácia (Score)
  - Sensibilidade (Recall de Alagamentos)
  - Especificidade (Recall de Não-Alagamentos)
  - Precisão dos Alertas
- Matriz de confusão do conjunto de teste
- Explicação sobre o significado das métricas no contexto de previsão de desastres

## Estrutura do Projeto

```
urbsense/
├── src/
│   └── urbsense/
│       ├── app.py                 # Aplicação principal Streamlit
│       └── train_model.py         # Script para treinar o modelo de ML
├── models/
│   ├── flood_model_pipeline.pkl   # Pipeline de ML treinado
│   └── model_metrics.json         # Métricas de desempenho do modelo
├── data/                          # Diretório para dados (shapefiles, etc.)
├── tests/                         # Testes unitários
├── .venv                          # Ambiente virtual Python
├── pyproject.toml                 # Dependências do projeto
├── poetry.lock                    # Lock file do Poetry
└── README.md
```

## Como Executar

### Pré-requisitos
- Python 3.11+
- Poetry (para gerenciamento de dependências)

### Instalação
```bash
# Clone o repositório
git clone <url-do-repositorio>
cd urbsense

# Instale as dependências
poetry install

# Ative o ambiente virtual
poetry shell

# Treine o modelo (necessário na primeira execução)
poetry run python src/urbsense/train_model.py

# Execute a aplicação
poetry run streamlit run src/urbsense/app.py
```

### Modos de Operação
1. **Tempo Real (API Open-Meteo)**: Busca dados meteorológicos atuais da API
2. **Simulador Manual**: Permite ajustar manualmente todos os parâmetros para cenários de teste

## Explicação da Simulação de Maré

A função `estimate_joao_pessoa_tide()` implementa um modelo harmônico simplificado:

```
nível_da_maré = 1,3 + amplitude * seno(2π * tempo / período)
```

Onde:
- **1,3m**: Nível médio da maré em João Pessoa
- **amplitude**: Varia entre 1,2m e 1,6m (baseada no ciclo de 14,77 dias)
- **período**: 12,42 horas (ciclo semi-diurno lunar)
- **tempo**: Horas decorridas desde 1º de janeiro de 2026

O resultado é limitado entre 0,0m e 2,8m, representando a faixaobservada historicamente para o estuário de João Pessoa.

Esta simulação é crucial porque a maré afeta diretamente o escoamento pluvial urbano em regiões como Bessa, Centro e Altiplano, onde a maré alta pode impedir o escoamento da água da chuva para o mar.

## Métricas do Modelo

O modelo atualmente apresenta:
- **Acurácia**: ~94,88% (porcentagem total de previsões corretas)
- **Sensibilidade (Recall)**: ~82,35% (capacidade de capturar alagamentos reais)
- **Especificidade**: ~95,84% (capacidade de identificar corretamente dias sem alagamento)
- **Precisão**: ~60,12% (quando o modelo alerta, probabilidade real de alagamento)

Estas métricas refletem um equilíbrio intencional priorizando a sensibilidade (minimizar falsos negativos) para garantir que poucos alagamentos passem despercebidos, mesmo ao custo de alguns falsos alarmes.

## Tecnologias Utilizadas

- **Streamlit**: Framework para criação da interface web
- **Scikit-learn**: Biblioteca de machine learning
- **Joblib**: Serialização do modelo treinado
- **Pandas/Numpy**: Manipulação e processamento de dados
- **Requests**: Consumo da API Open-Meteo
- **Plotly**: Visualizações interativas (mapa de risco)
- **Poetry**: Gerenciamento de dependências e ambiente virtual
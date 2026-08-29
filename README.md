# ⛈️ Urbsense — Sistema Inteligente de Previsão de Alagamentos

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-1.4%2B-F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"/>
  <img src="https://img.shields.io/badge/Plotly-5.18%2B-3F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"/>
  <img src="https://img.shields.io/badge/Firebase-Realtime%20DB-FFA611.svg?style=for-the-badge&logo=firebase&logoColor=white" alt="Firebase"/>
</p>

> **Plataforma web avançada de monitoramento preditivo, nowcasting meteorológico e disparo de alertas automáticos para mitigação de riscos de alagamentos em João Pessoa/PB.**

---

## 🗺️ Visão Geral

O **Urbsense** é uma solução de inteligência climática e urbana desenvolvida em **Python + Streamlit**, projetada para antecipar eventos de cheia e retenção hídrica em áreas de alta vulnerabilidade topográfica e estuarina em João Pessoa. 

### Principais Pilares do Sistema:
1. **Inteligência Artificial (Machine Learning):** Pipeline supervisionado (`RandomForestClassifier`) calibrado com features meteorológicas, geoespaciais e hidrodinâmicas locais.
2. **Nowcasting Meteorológico (24h):** Integração horária contínua com a API Open-Meteo (temperatura, umidade, velocidade do vento, pressão barométrica e precipitação acumulada em 1h, 3h e 6h).
3. **Modelagem Harmônica de Marés Estuarinas:** Simulação física contínua do ciclo semi-diurno (12,42h) integrado ao ciclo sinódico lunar (sizígia e quadratura com biblioteca `ephem`).
4. **Central de Alertas & Notificações:** Sistema automatizado de mensageria SMTP com templates HTML responsivos por bairro e nível de criticidade.
5. **Hub de IA & Auditoria Ativa:** Registro automático de eventos de chuva forte no Firebase RTDB, auditoria manual (humana) e retreinamento contínuo do modelo com ponderação de dados reais.

---

## 🏙️ Matriz de Risco e Regiões Monitoradas (13 Bairros)

O sistema classifica o risco probabilístico de alagamento em 4 níveis operacionais:

| Nível de Risco | Faixa de Probabilidade | Ação Recomendada | Indicador Visual |
| :--- | :---: | :--- | :---: |
| 🟢 **Baixo Risco** | `< 15%` | Tráfego normal e escoamento desimpedido | `#10b981` |
| 🟡 **Médio Risco** | `15% – 40%` | Atenção em pontos baixos e calçadas rebaixadas | `#f59e0b` |
| 🟠 **Alto Risco** | `40% – 70%` | Risco de retenção hídrica; evitar vias vulneráveis | `#f97316` |
| 🔴 **Risco Crítico** | `≥ 70%` | Alerta de emergência; risco iminente de inundação | `#ef4444` |

### Bairros Mapeados e Fatores de Vulnerabilidade

| Bairro | Altitude Média | Dist. Rio (km) | Dist. Comunidades (km) | Vulnerabilidade Crítica |
| :--- | :---: | :---: | :---: | :--- |
| **Altiplano** | 42.0 m | 2.10 km | 0.85 km | Escoamento superficial vindo da encosta somado à maré alta |
| **Bessa** | 3.5 m | 0.80 km | 1.20 km | Refluxo e represamento da maré no Canal do Bessa |
| **Cristo** | 28.0 m | 1.50 km | 0.60 km | Ponto baixo crítico no viaduto da BR-230 durante chuvas intensas |
| **Bancários** | 35.0 m | 1.90 km | 0.70 km | Saturação de vias por deficiência de microdrenagem |
| **Centro/Varadouro** | 5.0 m | 0.35 km | 0.40 km | Cota topográfica muito baixa próxima à calha do Rio Sanhauá |
| **Mangabeira** | 45.0 m | 2.80 km | 0.90 km | Grande densidade urbana, baixadas naturais e alta impermeabilização |
| **Bairro das Indústrias** | 12.0 m | 0.60 km | 0.50 km | Vales urbanos cortados por córregos e bacia do Rio Mumbaba |
| **Cabo Branco** | 4.0 m | 1.40 km | 1.10 km | Faixa litorânea baixa com retenção por maré alta |
| **Torre** | 18.0 m | 0.75 km | 0.65 km | Baixada lindeira ao canal da Av. Beira Rio |
| **Geisel** | 32.0 m | 1.70 km | 0.80 km | Cruzamentos viários situados em fundos de vale |
| **Manaíra** | 3.8 m | 0.95 km | 1.05 km | Litoral rebaixado com suscetibilidade a marés de sizígia |
| **Valentina** | 38.0 m | 1.20 km | 0.45 km | Proximidade à bacia do Rio Gramame e encostas habitadas |
| **Cruz das Armas** | 15.0 m | 0.45 km | 0.55 km | Bairro de baixada fortemente influenciado pelo refluxo do Sanhauá |

---

## 🧠 Arquitetura do Modelo de Machine Learning

```
  ┌─────────────────────────┐     ┌────────────────────────┐     ┌─────────────────────────┐
  │  Variáveis Meteorológicas│     │  Física Hidrodinâmica  │     │ Feições Geoespaciais JP │
  │  (Temp, Umid, Vento,    │  +  │  (Nível da Maré,       │  +  │ (Altitude, Dist. Rios,  │
  │   Pressão, Chuva 1/3/6h)│     │   Fase Lunar Sizígia)  │     │  Dist. Vulnerabilidade) │
  └────────────┬────────────┘     └───────────┬────────────┘     └────────────┬────────────┘
               │                              │                               │
               └──────────────────────────────┼───────────────────────────────┘
                                              ▼
                        ┌───────────────────────────────────────────┐
                        │ Pipeline Scikit-Learn:                    │
                        │ - ColumnTransformer                       │
                        │ - StandardScaler (variáveis contínuas)    │
                        │ - OneHotEncoder (codificação das regiões) │
                        │ - RandomForestClassifier (n=150, depth=10)│
                        └─────────────────────┬─────────────────────┘
                                              ▼
                        ┌───────────────────────────────────────────┐
                        │   Probabilidade de Alagamento (0–100%)    │
                        │   + Diagnóstico de Risco por Bairro       │
                        └───────────────────────────────────────────┘
```

### Desempenho do Modelo Calibrado:
- **Acurácia Global:** `~94,25%`
- **Recall (Sensibilidade aos Alagamentos):** `~89,31%` *(Prioridade de segurança pública: minimização estrita de falsos negativos)*
- **Especificidade:** `~94,60%`
- **Técnica de Retreinamento:** Balanceamento adaptativo de classes (`class_weight='balanced'`) e integração de dados reais auditados com peso amostral ampliado.

---

## 📂 Estrutura do Repositório

```
urbsense/
├── .streamlit/
│   ├── config.toml               # Configurações do servidor Streamlit
│   └── secrets.toml              # ⚠️ Credenciais locais (ignorado no git)
├── data/
│   ├── historical_flood_data.csv # Base de dados histórica sintética
│   └── subscribers.json          # Fallback local de assinantes
├── models/
│   ├── flood_model.pkl           # Pipeline treinado (joblib)
│   └── model_metrics.json        # Métricas estatísticas de avaliação
├── shapefiles/                   # Dados vetoriais e polígonos de João Pessoa
├── src/
│   └── urbsense/
│       ├── __init__.py
│       ├── app.py                # Núcleo da interface Streamlit e fluxos
│       ├── data_generation.py    # Geração física de dados sintéticos
│       ├── train_model.py        # Treinamento e avaliação da IA
│       └── utils_geo.py          # Topologia e distâncias geográficas
├── pyproject.toml                # Configuração do projeto (Poetry/Pip)
├── requirements.txt              # Dependências compiladas para Deploy na Nuvem
├── streamlit_app.py              # Ponto de entrada padrão para a Nuvem
└── README.md
```

---

## 🚀 Instalação e Execução Local

### 1. Pré-requisitos
- **Python 3.11** ou superior instalado.
- Ambiente virtual (`venv` ou `poetry`).

### 2. Clonagem e Configuração do Ambiente

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/urbsense.git
cd urbsense

# Crie e ative o ambiente virtual
python -m venv .venv

# No Windows (PowerShell):
.venv\Scripts\Activate.ps1

# No Linux/macOS:
source .venv/bin/activate

# Instale as dependências
pip install -r requirements.txt
```

### 3. Configuração das Chaves (`.streamlit/secrets.toml`)

Crie o arquivo `.streamlit/secrets.toml` na raiz do projeto com o seguinte modelo:

```toml
# --- Administrador do Sistema ---
ADMIN_EMAIL = "admin@urbsense.com"
ADMIN_PASSWORD = "sua_senha_admin_aqui"

# --- Firebase Realtime Database ---
FIREBASE_DB_URL = "https://seu-projeto-default-rtdb.firebaseio.com/"
FIREBASE_SECRET = "seu_database_secret_aqui"

# --- Servidor SMTP de E-mail (Opcional - Modo Demo disponível) ---
EMAIL_SMTP_HOST = "smtp.gmail.com"
EMAIL_SMTP_PORT = 465
EMAIL_SMTP_USER = "seu_email@gmail.com"
EMAIL_SMTP_PASS = "sua_senha_de_app_16_digitos"
```

### 4. Treinamento do Modelo e Inicialização

```bash
# 1. Gerar dados sintéticos baseados nas regras físicas (se necessário)
python src/urbsense/data_generation.py

# 2. Treinar e salvar o pipeline da IA
python src/urbsense/train_model.py

# 3. Executar o dashboard
streamlit run streamlit_app.py
```

O aplicativo estará acessível em `http://localhost:8501`.

---

## 🛡️ Segurança e Privacidade

- **Zero Credenciais Expostas:** Nenhuma senha, token de API ou e-mail institucional está fixado no código-fonte.
- **Autenticação Segura:** Senhas criptografadas com hash SHA-256 e salting lógico.
- **Isolamento de Segredos:** Arquivos `.streamlit/secrets.toml`, `.env` e bancos locais (`users.json`, `subscribers.json`) protegidos via `.gitignore`.
- **Prevenção de Data Leakage:** Separação estratificada rigorosa entre conjuntos de treino e teste durante o retreinamento com eventos auditados.

---

<p align="center">
  <b>Urbsense PB © 2026</b> — <i>Tecnologia e Inteligência Artificial aplicadas à Resiliência Urbana de João Pessoa/PB</i>
</p>
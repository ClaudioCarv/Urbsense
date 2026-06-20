# ⛈️ Urbsense — Sistema de Previsão de Alagamentos para João Pessoa/PB

> **Sistema inteligente de monitoramento e previsão de alagamentos urbanos com IA, nowcasting meteorológico e alertas automáticos por e-mail.**

---

## 🗺️ Visão Geral

O **Urbsense** é uma plataforma web desenvolvida em Python + Streamlit que combina:

- **Machine Learning** (Random Forest) treinado com dados históricos e geoespaciais reais de João Pessoa
- **Dados meteorológicos em tempo real** via API Open-Meteo
- **Simulação física de marés estuarinas** (ciclo semi-diurno de 12,42h + ciclo lunar de 14,77 dias)
- **Sistema de alertas por e-mail** com gerenciamento de assinantes e auditoria humana dos resultados

O sistema monitora **13 regiões críticas** da cidade, classificando o risco de alagamento em 4 níveis:

| Nível | Limiar | Cor |
|-------|--------|-----|
| 🟢 Baixo Risco | < 15% | Verde |
| 🟡 Médio Risco | 15% – 40% | Amarelo |
| 🟠 Alto Risco | 40% – 70% | Laranja |
| 🔴 Risco Crítico | ≥ 70% | Vermelho |

> **Nota:** O limiar de alerta foi calibrado intencionalmente em 15% (em vez dos tradicionais 25%) para garantir que ~90% dos alagamentos reais sejam capturados, priorizando a segurança sobre os falsos positivos.

---

## 🏙️ Regiões Monitoradas (13 bairros)

| Bairro | Vulnerabilidade Principal |
|--------|--------------------------|
| **Altiplano** | Escoamento pluvial descendo da encosta + maré alta |
| **Bessa** | Refluxo da maré alta no Canal do Bessa |
| **Cristo** | Ponto baixo no viaduto da BR-230 — chuvas rápidas e intensas |
| **Bancários** | Saturação do asfalto por deficiência de microdrenagem |
| **Centro/Varadouro** | Região histórica baixa próxima ao Rio Sanhauá |
| **Mangabeira** | Maior bairro de JP — baixadas e asfalto impermeável |
| **Bairro das Indústrias** | Região baixa cortada por córregos e rio Mumbaba |
| **Cabo Branco** | Orla + encosta — represamento pela maré alta |
| **Torre** | Baixada junto ao canal Beira Rio |
| **Geisel** | Cruzamento de avenidas em baixada natural |
| **Manaíra** | Litoral baixo sensível a maré alta moderada |
| **Valentina** | Próximo ao Rio Gramame e comunidades |
| **Cruz das Armas** | 0,45 km do Rio Sanhauá — fortemente influenciado pela maré |

---

## ⚙️ Como Funciona

### Fluxo de Dados

```
API Open-Meteo (temperatura, umidade, vento, pressão, chuva 1h/3h/6h)
        +
Modelo Físico de Maré (seno semi-diurno + ciclo lunar)
        +
Feições Geoespaciais (altitude, distância ao rio, distância à favela)
        ↓
Pipeline ML (StandardScaler + OneHotEncoder + RandomForestClassifier)
        ↓
Probabilidade de Alagamento (0–100%) por região
```

### Modelo de Machine Learning

- **Algoritmo:** `RandomForestClassifier` com `n_estimators=150`, `max_depth=10`, `class_weight='balanced'`
- **Preprocessamento:** `ColumnTransformer` com `StandardScaler` (numérico) + `OneHotEncoder` (região)
- **Features de entrada (11):**
  - `temperatura`, `umidade`, `velocidade_vento`, `pressao_atmosferica`
  - `nivel_mare`, `chuva_1h`, `chuva_3h`, `chuva_6h`
  - `dist_rio_km`, `dist_favela_km`, `altitude_m`, `regiao`
- **Dados de treino:** ~15.600 amostras sintéticas geradas com regras físicas locais por bairro

### Métricas de Desempenho Atuais

| Métrica | Valor | Significado |
|---------|-------|-------------|
| **Acurácia** | 94,25% | Porcentagem de previsões corretas no conjunto de teste |
| **Recall (Sensibilidade)** | 89,31% | Percentual de alagamentos reais detectados |
| **Especificidade** | 94,60% | Acerto em dias sem alagamento |
| **Precisão** | 53,99% | Quando o modelo alerta, a chance real de alagamento |

---

## 🔑 Funcionalidades Implementadas

### 📊 Painel de Monitoramento & Risco
- Mapa interativo de risco com marcadores coloridos por nível (Plotly + Mapbox)
- Card de previsão detalhada para o bairro selecionado
- Tabela meteorológica em tempo real com status de todos os 13 bairros
- Tabela dos últimos eventos de chuva registrados no Firebase

### 📈 Nowcasting (Próximas 24h)
- Gráfico de área interativo com probabilidade de alagamento hora a hora
- Curva de maré sobreposta (eixo secundário)
- Identificação automática da hora de pico de risco (marcador estrela)
- Bandas de fundo coloridas por nível de risco (Baixo / Médio / Alto / Crítico)
- Tabela horária expansível com chuva, maré e risco percentual

### 📧 Central de Alertas por E-mail
- Cadastro de assinantes com escolha de bairros e nível mínimo para alerta
- Templates HTML premium responsivos com dados meteorológicos e recomendações
- Mockup de caixa de entrada para pré-visualização do e-mail
- Painel administrativo com: busca, edição, exclusão de assinantes e exportação CSV
- Disparo de alertas de teste por assinante

### 🧠 Confiabilidade da IA
- Exibição de acurácia, recall, especificidade e precisão
- Matriz de confusão do conjunto de teste
- Explicação contextualizada das métricas para alertas de emergência

### 🔬 Hub de IA (Admin)
- Visualização de eventos de chuva detectados automaticamente (chuva > 2mm)
- Auditoria manual de eventos: confirmação se alagamento ocorreu de fato
- **Retreinamento do modelo** com dados reais auditados (mescla com dados sintéticos)
- Ponderação inteligente dos dados reais (até 10× no treino, sem duplicação no teste)
- Histórico de eventos auditados

### 🔐 Autenticação
- Login diferenciado por papel: `admin` e `user`
- Cadastro com verificação por código de 6 dígitos enviado por e-mail
- Modo demonstração (exibe o código em tela se o SMTP não estiver configurado)
- Senhas armazenadas como hash SHA-256
- Login automático após verificação do código de cadastro
- Notificações visuais flutuantes (`st.toast`)

---

## 📁 Estrutura do Projeto

```
urbsense/
├── src/
│   └── urbsense/
│       ├── app.py                # Aplicação principal Streamlit
│       ├── train_model.py        # Pipeline de treino do modelo ML
│       ├── data_generation.py    # Geração dos dados históricos sintéticos
│       └── utils_geo.py          # Features geoespaciais pré-calculadas por bairro
├── models/
│   └── model_metrics.json        # Métricas do modelo em JSON
├── data/
│   └── historical_flood_data.csv # Dataset sintético de treino (gerado pelo código)
├── tests/                        # Testes unitários
├── .streamlit/
│   └── secrets.toml              # ⚠️ NÃO commitado — credenciais locais
├── pyproject.toml                # Dependências do projeto (Poetry)
├── poetry.lock                   # Lock file das dependências
└── README.md
```

---

## 🚀 Como Executar

### Pré-requisitos
- Python 3.11+
- [Poetry](https://python-poetry.org/) para gerenciamento de dependências

### Instalação

```bash
# 1. Clone o repositório
git clone <url-do-repositorio>
cd urbsense

# 2. Instale as dependências
poetry install

# 3. Configure as credenciais (copie e preencha)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

### Configuração do `.streamlit/secrets.toml`

```toml
# Firebase Realtime Database
FIREBASE_DB_URL = "https://seu-projeto.firebaseio.com/"

# Administrador do sistema
ADMIN_EMAIL    = "admin@seudominio.com"
ADMIN_PASSWORD = "senha-segura"

# SMTP para envio de e-mails (opcional — modo demo sem isso)
EMAIL_SMTP_HOST = "smtp.gmail.com"
EMAIL_SMTP_PORT = 465
EMAIL_SMTP_USER = "seuemail@gmail.com"
EMAIL_SMTP_PASS = "sua-senha-de-app"
```

### Execução

```bash
# Gere o dataset sintético de treino
poetry run python src/urbsense/data_generation.py

# Treine o modelo (necessário na primeira execução)
poetry run python src/urbsense/train_model.py

# Execute a aplicação
poetry run streamlit run src/urbsense/app.py
```

---

## 🌊 Modelagem de Maré

A função `estimate_joao_pessoa_tide()` implementa um modelo harmônico físico simplificado:

```
nível = 1,3 + amplitude × sin(2π × t / 12,42)
```

Onde:
- **1,3 m** → nível médio da maré no estuário de João Pessoa
- **amplitude** → varia entre 1,2 m e 1,6 m conforme o ciclo de sizígia/quadratura (14,77 dias)
- **12,42 h** → período do ciclo semi-diurno lunar
- Resultado clipado entre **0,0 m** e **2,8 m**

Esta simulação é essencial porque a maré alta pode **impedir o escoamento pluvial para o mar**, agravando alagamentos nas regiões estuarinas (Bessa, Cruz das Armas, Centro/Varadouro, Cabo Branco).

---

## 📦 Tecnologias Utilizadas

| Tecnologia | Uso |
|------------|-----|
| **Streamlit** | Framework da interface web |
| **Scikit-learn** | Pipeline de ML (Random Forest) |
| **Pandas / NumPy** | Manipulação e processamento de dados |
| **Plotly** | Mapa interativo e gráficos de nowcasting |
| **Geopandas / Shapely** | Processamento de dados geoespaciais (shapefiles) |
| **Firebase Realtime DB** | Persistência de usuários, assinantes e eventos de chuva |
| **Open-Meteo API** | Dados meteorológicos em tempo real (gratuita) |
| **smtplib** | Envio de e-mails (biblioteca nativa Python) |
| **Joblib** | Serialização do pipeline de ML |
| **Poetry** | Gerenciamento de dependências |

---

## 📝 Histórico de Versões

| Versão | Data | Principais Mudanças |
|--------|------|---------------------|
| **v1.0** | Mai/2026 | MVP: previsão para 7 bairros, modelo inicial, mapa de risco básico |
| **v1.1** | Mai/2026 | Alertas via WhatsApp (Twilio), simulador manual de cenários |
| **v1.2** | Mai/2026 | +3 bairros (Cabo Branco, Torre, Geisel), integração de shapefiles geoespaciais, nowcasting 24h, correção de fuso horário para deploy em nuvem |
| **v1.3** | Jun/2026 | Tabela meteorológica geral de todos os bairros, migração de alertas para SMS com código de verificação |
| **v1.4** | Jun/2026 | Tela de login repaginada (SaaS Style + glassmorphism), verificação de e-mail com código, controle de acesso admin vs. usuário |
| **v1.5** | Jun/2026 | Remoção da barra do Streamlit na tela de login, sistema de código de verificação robusto, login automático pós-cadastro, notificações flutuantes |
| **v1.6 (atual)** | Jun/2026 | +3 bairros (Manaíra, Valentina, Cruz das Armas = 13 total), Hub de IA Admin com auditoria e retreinamento do modelo, migração de WhatsApp/SMS para **e-mail SMTP**, segurança para o GitHub (credenciais em secrets, dados de usuário fora do git) |

---

## 🔒 Segurança e Privacidade

- Senhas de usuários armazenadas como **hash SHA-256** (nunca em texto puro)
- Credenciais (Firebase, SMTP, admin) isoladas em `.streamlit/secrets.toml` — **nunca commitadas**
- Dados de usuários (`users.json`, `subscribers.json`) fora do controle de versão (`.gitignore`)
- Retreinamento do modelo com dados auditados usa **separação rigorosa de treino/teste** para evitar data leakage

---

*Urbsense PB © 2026 — Sistema Inteligente de Previsão de Alagamentos para João Pessoa/PB*
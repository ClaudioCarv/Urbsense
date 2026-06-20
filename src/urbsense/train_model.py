import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score, precision_score
import joblib


def train_regional_flood_predictor(extra_df: pd.DataFrame = None) -> dict:
    """
    Carrega os dados regionais gerados, opcionalmente mescla com dados reais auditados
    (extra_df), configura o pipeline de preprocessamento e treina o modelo.

    Parâmetros:
        extra_df: DataFrame opcional com eventos reais auditados do Firebase.
                  Deve conter as mesmas colunas do CSV sintético.

    Retorna:
        dict com as métricas do modelo treinado.
    """
    data_path = 'data/historical_flood_data.csv'

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"O arquivo {data_path} não existe. Execute o script 'data_generation.py' primeiro!"
        )

    # 1. Carregar dados sintéticos base
    print(f"Lendo dados históricos regionais de {data_path}...")
    df_synthetic = pd.read_csv(data_path)

    numeric_features = [
        'temperatura',
        'umidade',
        'velocidade_vento',
        'pressao_atmosferica',
        'nivel_mare',
        'chuva_1h',
        'chuva_3h',
        'chuva_6h',
        'dist_rio_km',
        'dist_favela_km',
        'altitude_m'
    ]
    categorical_features = ['regiao']
    available_cols = [c for c in numeric_features if c in df_synthetic.columns]

    # ------------------------------------------------------------------
    # CORREÇÃO: split ANTES de duplicar/ponderar os dados reais (extra_df)
    # ------------------------------------------------------------------
    # Antes, o código duplicava extra_df várias vezes e só DEPOIS chamava
    # train_test_split no conjunto já mesclado. Como as cópias são
    # idênticas, a mesma linha real auditada podia acabar tanto no treino
    # quanto no teste — o que infla as métricas exibidas no painel
    # "Confiabilidade da IA", já que o modelo está sendo parcialmente
    # avaliado em dados que ele literalmente viu (ou uma cópia exata
    # deles) durante o treino.
    #
    # Agora: dividimos o conjunto sintético e o conjunto real SEPARADAMENTE
    # em treino/teste, e só then aplicamos a ponderação — garantindo que
    # nenhuma linha real apareça nos dois lados ao mesmo tempo.
    # ------------------------------------------------------------------
    X_synth = df_synthetic[available_cols + categorical_features]
    y_synth = df_synthetic['alagamento_ocorrido']

    Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        X_synth, y_synth, test_size=0.2, random_state=42, stratify=y_synth
    )

    has_real_data = extra_df is not None and len(extra_df) > 0

    if has_real_data:
        print(f"Incorporando {len(extra_df)} eventos reais auditados do Firebase...")
        X_real = extra_df[available_cols + categorical_features]
        y_real = extra_df['alagamento_ocorrido']

        # Com poucos eventos auditados (ex.: os 5 mínimos exigidos pelo app)
        # não dá para estratificar de forma confiável — split simples nesse caso.
        can_stratify = len(extra_df) >= 10 and y_real.nunique() > 1
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            X_real, y_real, test_size=0.2, random_state=42,
            stratify=y_real if can_stratify else None
        )

        # Damos mais peso aos dados reais SOMENTE no treino (nunca no
        # teste, que precisa refletir a distribuição real sem duplicação).
        # Peso limitado a 10x para não fazer o modelo decorar os poucos
        # exemplos reais em vez de generalizar (especialmente relevante
        # logo após o app liberar o retreino com só 5 eventos auditados).
        MAX_WEIGHT = 10
        weight = min(MAX_WEIGHT, max(1, len(Xs_train) // (len(Xr_train) * 20 + 1)))
        print(f"Peso aplicado aos dados reais no treino: {weight}x "
              f"(limitado a {MAX_WEIGHT}x para evitar overfitting)")

        Xr_train_weighted = pd.concat([Xr_train] * weight, ignore_index=True)
        yr_train_weighted = pd.concat([yr_train] * weight, ignore_index=True)

        X_train = pd.concat([Xs_train, Xr_train_weighted], ignore_index=True)
        y_train = pd.concat([ys_train, yr_train_weighted], ignore_index=True)

        # Teste = sintético de teste + real de teste, SEM duplicação,
        # para que as métricas exibidas no painel reflitam desempenho
        # honesto em dados nunca vistos pelo modelo.
        X_test = pd.concat([Xs_test, Xr_test], ignore_index=True)
        y_test = pd.concat([ys_test, yr_test], ignore_index=True)

        print(f"Treino final: {len(X_train)} amostras "
              f"({len(Xs_train)} sintéticas + {len(Xr_train_weighted)} reais ponderadas)")
        print(f"Teste final: {len(X_test)} amostras "
              f"({len(Xs_test)} sintéticas + {len(Xr_test)} reais, sem duplicação)")
    else:
        X_train, y_train = Xs_train, ys_train
        X_test, y_test = Xs_test, ys_test
        print(f"Dados de treinamento: {X_train.shape[0]} amostras")
        print(f"Dados de teste: {X_test.shape[0]} amostras")

    # 5. Criar o Preprocessador do Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), available_cols),
            ('cat', OneHotEncoder(drop=None, handle_unknown='ignore'), categorical_features)
        ]
    )

    # 6. Criar e treinar o Pipeline Completo
    print("\nConfigurando e treinando o pipeline (RandomForestClassifier)...")
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=4,
            random_state=42,
            class_weight='balanced'
        ))
    ])

    pipeline.fit(X_train, y_train)

    # 7. Avaliar o Modelo
    y_pred = pipeline.predict(X_test)

    accuracy    = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)

    tn, fp, fn, tp = conf_matrix.ravel()
    recall      = recall_score(y_test, y_pred, zero_division=0)
    precision   = precision_score(y_test, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print("\n" + "="*50)
    print("METRICAS DE AVALIACAO DO MODELO MULTI-REGIAO")
    print("="*50)
    print(f"Acuracia Geral: {accuracy*100:.2f}%")
    print(f"Recall (Sensibilidade): {recall*100:.2f}%")
    print(f"Especificidade: {specificity*100:.2f}%")
    print(f"Precisao: {precision*100:.2f}%")
    print("\nMatriz de Confusao:")
    print(conf_matrix)
    print("\nRelatorio de Classificacao:")
    print(class_report)

    # 8. Salvar métricas em JSON
    metrics_data = {
        'accuracy':    round(float(accuracy) * 100, 2),
        'recall':      round(float(recall) * 100, 2),
        'specificity': round(float(specificity) * 100, 2),
        'precision':   round(float(precision) * 100, 2),
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp),
            'fn': int(fn), 'tp': int(tp)
        },
        'total_samples': int(len(y_test)),
        'real_events_used': int(len(extra_df)) if has_real_data else 0,
        'features_used': available_cols + categorical_features
    }
    metrics_path = 'models/model_metrics.json'
    os.makedirs('models', exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_data, f, indent=2, ensure_ascii=False)
    print(f"\nMetricas salvas em: {metrics_path}")

    # 9. Mostrar importância das variáveis
    ohe_categories = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = available_cols + list(ohe_categories)
    importances = pipeline.named_steps['classifier'].feature_importances_
    indices = np.argsort(importances)[::-1]

    print("\nImportância das Variáveis no Modelo Geral:")
    for f in range(len(all_feature_names)):
        print(f"{f + 1}. {all_feature_names[indices[f]]:<28} : {importances[indices[f]]*100:.2f}%")
    print("="*50)

    # 10. Salvar o Pipeline Inteiro
    pipeline_path = 'models/flood_model_pipeline.pkl'
    joblib.dump(pipeline, pipeline_path)
    print(f"\nPipeline do Modelo salvo com sucesso em: {pipeline_path}")
    print("Ele já está pronto para receber DataFrames com colunas originais no Streamlit!")

    return metrics_data


if __name__ == "__main__":
    train_regional_flood_predictor()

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

def train_regional_flood_predictor():
    """
    Carrega os dados regionais gerados, configura o pipeline de preprocessamento
    (One-Hot Encoding para a Região + StandardScaler para variáveis numéricas),
    treina o modelo de ML RandomForestClassifier e o salva como um pipeline completo.
    """
    data_path = 'data/historical_flood_data.csv'
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"O arquivo {data_path} não existe. Execute o script 'data_generation.py' primeiro!"
        )
        
    # 1. Carregar dados
    print(f"Lendo dados históricos regionais de {data_path}...")
    df = pd.read_csv(data_path)
    
    # 2. Definir Features e Target
    # Regiao é categórica, dist_rio_km e as demais são numéricas
    numeric_features = [
        'temperatura', 
        'umidade', 
        'velocidade_vento', 
        'pressao_atmosferica', 
        'nivel_mare', 
        'chuva_1h', 
        'chuva_3h', 
        'chuva_6h',
        'dist_rio_km'   # Feature real de proximidade à rede hídrica de JP
    ]
    categorical_features = ['regiao']
    
    X = df[numeric_features + categorical_features]
    y = df['alagamento_ocorrido']
    
    # 3. Dividir em Treino e Teste (80% treino, 20% teste)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Dados de treinamento: {X_train.shape[0]} amostras")
    print(f"Dados de teste: {X_test.shape[0]} amostras")
    
    # 4. Criar o Preprocessador do Pipeline
    # StandardScaler para numéricas, OneHotEncoder para categóricas
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop=None, handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # 5. Criar o Pipeline Completo (Preprocessamento + Classificador)
    # Ajustamos um Random Forest um pouco mais profundo para lidar com a segmentação regional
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
    
    # Treinar o pipeline
    pipeline.fit(X_train, y_train)
    
    # 6. Avaliar o Modelo
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    # Calcular métricas adicionais para exportação
    tn, fp, fn, tp = conf_matrix.ravel()
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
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
    
    # Salvar métricas reais em JSON para uso dinâmico no dashboard
    metrics_data = {
        'accuracy': round(float(accuracy) * 100, 2),
        'recall': round(float(recall) * 100, 2),
        'specificity': round(float(specificity) * 100, 2),
        'precision': round(float(precision) * 100, 2),
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp),
            'fn': int(fn), 'tp': int(tp)
        },
        'total_samples': int(len(y_test)),
        'features_used': numeric_features + categorical_features
    }
    metrics_path = 'models/model_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_data, f, indent=2, ensure_ascii=False)
    print(f"\nMetricas salvas em: {metrics_path}")
    # Como as categóricas viraram One-Hot, precisamos recuperar os novos nomes das colunas
    ohe_categories = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = numeric_features + list(ohe_categories)
    
    importances = pipeline.named_steps['classifier'].feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nImportância das Variáveis no Modelo Geral:")
    for f in range(len(all_feature_names)):
        print(f"{f + 1}. {all_feature_names[indices[f]]:<28} : {importances[indices[f]]*100:.2f}%")
    print("="*50)
    
    # 7. Salvar o Pipeline Inteiro
    # Isso engloba o StandardScaler, OneHotEncoder e o RandomForest em um único arquivo
    os.makedirs('models', exist_ok=True)
    
    pipeline_path = 'models/flood_model_pipeline.pkl'
    joblib.dump(pipeline, pipeline_path)
    
    print(f"\nPipeline do Modelo salvo com sucesso em: {pipeline_path}")
    print("Ele já está pronto para receber DataFrames com colunas originais no Streamlit!")

if __name__ == "__main__":
    train_regional_flood_predictor()

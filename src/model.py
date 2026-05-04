"""
Módulo de treinamento e avaliação de modelos de ML para detecção de fraudes.

Implementa múltiplos classificadores com foco em métricas relevantes
para problemas de fraude (Precision, Recall, F1, AUC-ROC, PR-AUC).
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, auc, f1_score, precision_score, recall_score,
    average_precision_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def treinar_modelos(X_train, y_train, X_test, y_test, feature_names: list = None):
    """
    Treina múltiplos modelos e retorna comparação de performance.

    Args:
        X_train, y_train: Dados de treino
        X_test, y_test: Dados de teste
        feature_names: Nomes das features

    Returns:
        resultados: Dict com métricas de cada modelo
        melhor_modelo: Modelo com melhor performance
        nome_melhor: Nome do melhor modelo
    """
    modelos = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=len(y_train[y_train == 0]) / max(len(y_train[y_train == 1]), 1),
            random_state=42,
            eval_metric="aucpr",
            use_label_encoder=False
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    }

    resultados = {}
    melhor_f1 = 0
    melhor_modelo = None
    nome_melhor = None

    print("=" * 60)
    print("TREINAMENTO DE MODELOS - DETECÇÃO DE FRAUDE")
    print("=" * 60)
    print(f"Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")
    print(f"Fraudes no treino: {y_train.sum()} ({y_train.mean():.2%})")
    print(f"Fraudes no teste: {y_test.sum()} ({y_test.mean():.2%})")
    print("=" * 60)

    for nome, modelo in modelos.items():
        print(f"\n🔄 Treinando {nome}...")

        modelo.fit(X_train, y_train)

        # Predições
        y_pred = modelo.predict(X_test)
        y_prob = modelo.predict_proba(X_test)[:, 1]

        # Métricas
        metricas = calcular_metricas(y_test, y_pred, y_prob)
        resultados[nome] = metricas

        print(f"  ✓ AUC-ROC: {metricas['auc_roc']:.4f}")
        print(f"  ✓ PR-AUC: {metricas['pr_auc']:.4f}")
        print(f"  ✓ F1 (fraude): {metricas['f1_fraude']:.4f}")
        print(f"  ✓ Precision: {metricas['precision_fraude']:.4f}")
        print(f"  ✓ Recall: {metricas['recall_fraude']:.4f}")

        if metricas["f1_fraude"] > melhor_f1:
            melhor_f1 = metricas["f1_fraude"]
            melhor_modelo = modelo
            nome_melhor = nome

    print(f"\n{'=' * 60}")
    print(f"🏆 MELHOR MODELO: {nome_melhor} (F1={melhor_f1:.4f})")
    print(f"{'=' * 60}")

    # Feature importance do melhor modelo
    if hasattr(melhor_modelo, "feature_importances_") and feature_names:
        importances = melhor_modelo.feature_importances_
        feature_imp = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1], reverse=True
        )
        print(f"\nTop 10 features mais importantes:")
        for feat, imp in feature_imp[:10]:
            print(f"  {feat}: {imp:.4f}")

        resultados["feature_importance"] = {f: float(i) for f, i in feature_imp}

    return resultados, melhor_modelo, nome_melhor


def treinar_com_smote(X_train, y_train, X_test, y_test, feature_names: list = None):
    """
    Treina XGBoost com SMOTE para balanceamento de classes.

    Returns:
        metricas: Dict com métricas
        modelo: Modelo treinado
    """
    print("\n🔄 Treinando XGBoost com SMOTE...")

    smote = SMOTE(random_state=42, sampling_strategy=0.5)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"  Antes SMOTE: {len(X_train)} amostras ({y_train.sum()} fraudes)")
    print(f"  Após SMOTE: {len(X_resampled)} amostras ({y_resampled.sum()} fraudes)")

    modelo = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        random_state=42,
        eval_metric="aucpr",
        use_label_encoder=False
    )

    modelo.fit(X_resampled, y_resampled)

    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]

    metricas = calcular_metricas(y_test, y_pred, y_prob)

    print(f"  ✓ AUC-ROC: {metricas['auc_roc']:.4f}")
    print(f"  ✓ PR-AUC: {metricas['pr_auc']:.4f}")
    print(f"  ✓ F1 (fraude): {metricas['f1_fraude']:.4f}")

    return metricas, modelo


def calcular_metricas(y_true, y_pred, y_prob) -> dict:
    """Calcula métricas completas para avaliação do modelo."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc_score = auc(recall, precision)

    return {
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(pr_auc_score),
        "f1_fraude": float(f1_score(y_true, y_pred, pos_label=1)),
        "precision_fraude": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall_fraude": float(recall_score(y_true, y_pred, pos_label=1)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
        "taxa_falso_positivo": float(fp / (fp + tn)) if (fp + tn) > 0 else 0,
        "taxa_falso_negativo": float(fn / (fn + tp)) if (fn + tp) > 0 else 0,
        "total_amostras": int(len(y_true)),
        "total_fraudes_reais": int(y_true.sum()),
        "total_fraudes_detectadas": int(y_pred.sum()),
    }


def salvar_modelo(modelo, label_encoders, scaler, feature_names, metricas, caminho: str = "models/"):
    """
    Salva o modelo treinado e artefatos associados.

    Args:
        modelo: Modelo treinado
        label_encoders: Encoders categóricos
        scaler: Scaler de normalização
        feature_names: Nomes das features
        metricas: Métricas do modelo
        caminho: Pasta de destino
    """
    os.makedirs(caminho, exist_ok=True)

    # Salvar modelo
    joblib.dump(modelo, os.path.join(caminho, "modelo_fraude.joblib"))

    # Salvar artefatos de preprocessamento
    joblib.dump(label_encoders, os.path.join(caminho, "label_encoders.joblib"))
    joblib.dump(scaler, os.path.join(caminho, "scaler.joblib"))
    joblib.dump(feature_names, os.path.join(caminho, "feature_names.joblib"))

    # Salvar métricas
    metricas_salvar = {k: v for k, v in metricas.items()}
    metricas_salvar["data_treinamento"] = datetime.now().isoformat()

    with open(os.path.join(caminho, "metricas.json"), "w") as f:
        json.dump(metricas_salvar, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Modelo e artefatos salvos em: {caminho}")


def carregar_modelo(caminho: str = "models/"):
    """
    Carrega modelo treinado e artefatos.

    Returns:
        modelo, label_encoders, scaler, feature_names, metricas
    """
    modelo = joblib.load(os.path.join(caminho, "modelo_fraude.joblib"))
    label_encoders = joblib.load(os.path.join(caminho, "label_encoders.joblib"))
    scaler = joblib.load(os.path.join(caminho, "scaler.joblib"))
    feature_names = joblib.load(os.path.join(caminho, "feature_names.joblib"))

    with open(os.path.join(caminho, "metricas.json"), "r") as f:
        metricas = json.load(f)

    return modelo, label_encoders, scaler, feature_names, metricas

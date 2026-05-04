"""
Módulo de Feature Engineering para detecção de fraudes.

Transforma variáveis brutas em features otimizadas para o modelo de ML.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


FEATURES_NUMERICAS = [
    "valor", "hora", "dia_semana", "num_transacoes_ultima_hora",
    "num_transacoes_ultimo_dia", "distancia_ultima_transacao_km",
    "is_internacional", "tentativas_senha_errada", "dispositivo_conhecido"
]

FEATURES_CATEGORICAS = ["categoria", "tipo_cartao"]


def criar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria features derivadas a partir dos dados brutos de transações.

    Args:
        df: DataFrame com transações brutas

    Returns:
        DataFrame com features adicionais
    """
    df = df.copy()

    # Features temporais
    df["hora_sin"] = np.sin(2 * np.pi * df["hora"] / 24)
    df["hora_cos"] = np.cos(2 * np.pi * df["hora"] / 24)
    df["dia_semana_sin"] = np.sin(2 * np.pi * df["dia_semana"] / 7)
    df["dia_semana_cos"] = np.cos(2 * np.pi * df["dia_semana"] / 7)
    df["is_fim_semana"] = (df["dia_semana"] >= 5).astype(int)
    df["is_madrugada"] = ((df["hora"] >= 0) & (df["hora"] <= 5)).astype(int)
    df["is_horario_comercial"] = ((df["hora"] >= 8) & (df["hora"] <= 18)).astype(int)

    # Features de valor
    df["log_valor"] = np.log1p(df["valor"])
    df["valor_alto"] = (df["valor"] > 5000).astype(int)
    df["valor_muito_alto"] = (df["valor"] > 10000).astype(int)

    # Features de velocidade/frequência
    df["razao_transacoes_hora_dia"] = (
        df["num_transacoes_ultima_hora"] / (df["num_transacoes_ultimo_dia"] + 1)
    )
    df["transacoes_rapidas"] = (df["num_transacoes_ultima_hora"] > 4).astype(int)

    # Features de risco combinadas
    df["score_risco_basico"] = (
        df["is_internacional"] * 2 +
        df["tentativas_senha_errada"] * 3 +
        (1 - df["dispositivo_conhecido"]) * 2 +
        df["is_madrugada"] * 1 +
        (df["distancia_ultima_transacao_km"] > 100).astype(int) * 2
    )

    # Feature de distância anômala
    df["distancia_anomala"] = (df["distancia_ultima_transacao_km"] > 100).astype(int)

    # Interações
    df["valor_x_internacional"] = df["valor"] * df["is_internacional"]
    df["valor_x_madrugada"] = df["valor"] * df["is_madrugada"]
    df["distancia_x_transacoes_rapidas"] = (
        df["distancia_ultima_transacao_km"] * df["transacoes_rapidas"]
    )

    return df


def preparar_features_modelo(df: pd.DataFrame, label_encoders: dict = None, scaler: StandardScaler = None, fit: bool = True):
    """
    Prepara features para o modelo: encoding categórico + normalização.

    Args:
        df: DataFrame com features criadas
        label_encoders: Dict de LabelEncoders já ajustados (None para criar novos)
        scaler: StandardScaler já ajustado (None para criar novo)
        fit: Se True, ajusta encoders/scaler nos dados

    Returns:
        X: Array de features prontas para o modelo
        y: Array de labels (se coluna 'fraude' existir)
        label_encoders: Dict de LabelEncoders
        scaler: StandardScaler
        feature_names: Lista com nomes das features
    """
    df = criar_features(df)

    # Encoding categórico
    if label_encoders is None:
        label_encoders = {}

    for col in FEATURES_CATEGORICAS:
        if col in df.columns:
            if fit:
                le = LabelEncoder()
                df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
                label_encoders[col] = le
            else:
                le = label_encoders[col]
                # Handle unseen categories
                df[f"{col}_encoded"] = df[col].astype(str).map(
                    {label: idx for idx, label in enumerate(le.classes_)}
                ).fillna(-1).astype(int)

    # Selecionar features para o modelo
    feature_cols = FEATURES_NUMERICAS + [
        "hora_sin", "hora_cos", "dia_semana_sin", "dia_semana_cos",
        "is_fim_semana", "is_madrugada", "is_horario_comercial",
        "log_valor", "valor_alto", "valor_muito_alto",
        "razao_transacoes_hora_dia", "transacoes_rapidas",
        "score_risco_basico", "distancia_anomala",
        "valor_x_internacional", "valor_x_madrugada",
        "distancia_x_transacoes_rapidas"
    ] + [f"{col}_encoded" for col in FEATURES_CATEGORICAS]

    X = df[feature_cols].values

    # Normalização
    if scaler is None:
        scaler = StandardScaler()

    if fit:
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    # Labels
    y = df["fraude"].values if "fraude" in df.columns else None

    return X, y, label_encoders, scaler, feature_cols


def get_feature_importance_names() -> list:
    """Retorna nomes das features na ordem usada pelo modelo."""
    return FEATURES_NUMERICAS + [
        "hora_sin", "hora_cos", "dia_semana_sin", "dia_semana_cos",
        "is_fim_semana", "is_madrugada", "is_horario_comercial",
        "log_valor", "valor_alto", "valor_muito_alto",
        "razao_transacoes_hora_dia", "transacoes_rapidas",
        "score_risco_basico", "distancia_anomala",
        "valor_x_internacional", "valor_x_madrugada",
        "distancia_x_transacoes_rapidas",
        "categoria_encoded", "tipo_cartao_encoded"
    ]

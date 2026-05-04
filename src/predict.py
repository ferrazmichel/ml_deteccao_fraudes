"""
Serviço de predição para classificação de transações em tempo real.
"""

import numpy as np
import pandas as pd
from typing import Union

from src.model import carregar_modelo
from src.feature_engineering import criar_features, preparar_features_modelo


class PreditorFraude:
    """Classe para realizar predições de fraude em transações."""

    def __init__(self, caminho_modelo: str = "models/"):
        """Carrega modelo e artefatos."""
        self.modelo, self.label_encoders, self.scaler, self.feature_names, self.metricas = \
            carregar_modelo(caminho_modelo)
        self.threshold = 0.5  # Pode ser ajustado

    def prever(self, transacao: Union[dict, pd.DataFrame]) -> dict:
        """
        Realiza predição para uma ou mais transações.

        Args:
            transacao: Dict com dados de uma transação ou DataFrame com múltiplas

        Returns:
            Dict com predição, probabilidade e nível de risco
        """
        if isinstance(transacao, dict):
            df = pd.DataFrame([transacao])
        else:
            df = transacao.copy()

        # Preparar features
        X, _, _, _, _ = preparar_features_modelo(
            df,
            label_encoders=self.label_encoders,
            scaler=self.scaler,
            fit=False
        )

        # Predição
        probabilidade = self.modelo.predict_proba(X)[:, 1]
        predicao = (probabilidade >= self.threshold).astype(int)

        # Classificar nível de risco
        niveis_risco = []
        for prob in probabilidade:
            if prob < 0.2:
                niveis_risco.append("baixo")
            elif prob < 0.5:
                niveis_risco.append("medio")
            elif prob < 0.8:
                niveis_risco.append("alto")
            else:
                niveis_risco.append("critico")

        if isinstance(transacao, dict):
            return {
                "fraude": bool(predicao[0]),
                "probabilidade_fraude": float(probabilidade[0]),
                "nivel_risco": niveis_risco[0],
                "transaction_id": transacao.get("transaction_id", "N/A")
            }
        else:
            df["fraude_predita"] = predicao
            df["probabilidade_fraude"] = probabilidade
            df["nivel_risco"] = niveis_risco
            return df

    def ajustar_threshold(self, novo_threshold: float):
        """Ajusta o threshold de decisão."""
        self.threshold = novo_threshold

    def get_metricas_modelo(self) -> dict:
        """Retorna métricas do modelo carregado."""
        return self.metricas

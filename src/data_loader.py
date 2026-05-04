"""
Módulo de geração e carregamento de dados de transações bancárias.

Utiliza o dataset real 'Credit Card Fraud Detection' do Kaggle quando disponível,
ou gera dados sintéticos realistas para simulação.
"""

import os
import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta

fake = Faker("pt_BR")

CATEGORIAS_COMERCIANTE = [
    "supermercado", "restaurante", "posto_combustivel", "farmacia",
    "loja_roupas", "eletrônicos", "viagem", "streaming",
    "transferencia_pix", "saque_atm", "pagamento_online", "assinatura"
]


def gerar_dados_sinteticos(n_transacoes: int = 50000, taxa_fraude: float = 0.02, seed: int = 42) -> pd.DataFrame:
    """
    Gera um dataset sintético de transações bancárias com padrões realistas de fraude.

    Args:
        n_transacoes: Número total de transações a gerar
        taxa_fraude: Proporção de transações fraudulentas (default 2%)
        seed: Seed para reprodutibilidade

    Returns:
        DataFrame com transações rotuladas (fraude=1, normal=0)
    """
    np.random.seed(seed)

    n_fraudes = int(n_transacoes * taxa_fraude)
    n_normais = n_transacoes - n_fraudes

    # Gerar transações normais
    normais = _gerar_transacoes_normais(n_normais)

    # Gerar transações fraudulentas
    fraudes = _gerar_transacoes_fraudulentas(n_fraudes)

    # Combinar e embaralhar
    df = pd.concat([normais, fraudes], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df["transaction_id"] = [f"TXN_{i:08d}" for i in range(len(df))]

    return df


def _gerar_transacoes_normais(n: int) -> pd.DataFrame:
    """Gera transações com padrões normais de comportamento."""
    data_inicio = datetime(2024, 1, 1)

    dados = {
        "valor": np.clip(np.random.lognormal(mean=4.0, sigma=1.2, size=n), 5, 15000),
        "hora": np.random.choice(range(6, 23), size=n, p=_distribuicao_horas_normais()),
        "dia_semana": np.random.choice(range(7), size=n),
        "categoria": np.random.choice(CATEGORIAS_COMERCIANTE, size=n,
                                       p=[0.20, 0.15, 0.12, 0.08, 0.10, 0.08, 0.05, 0.07, 0.06, 0.04, 0.03, 0.02]),
        "cidade": [fake.city() for _ in range(n)],
        "num_transacoes_ultima_hora": np.random.poisson(lam=1.5, size=n),
        "num_transacoes_ultimo_dia": np.random.poisson(lam=5, size=n),
        "distancia_ultima_transacao_km": np.clip(np.random.exponential(scale=5, size=n), 0, 50),
        "tipo_cartao": np.random.choice(["credito", "debito"], size=n, p=[0.6, 0.4]),
        "is_internacional": np.random.choice([0, 1], size=n, p=[0.95, 0.05]),
        "tentativas_senha_errada": np.random.choice([0, 1, 2], size=n, p=[0.90, 0.08, 0.02]),
        "dispositivo_conhecido": np.random.choice([1, 0], size=n, p=[0.92, 0.08]),
        "fraude": 0
    }

    df = pd.DataFrame(dados)
    df["timestamp"] = [data_inicio + timedelta(
        days=np.random.randint(0, 365),
        hours=int(df["hora"].iloc[i]),
        minutes=np.random.randint(0, 60)
    ) for i in range(n)]

    return df


def _gerar_transacoes_fraudulentas(n: int) -> pd.DataFrame:
    """Gera transações com padrões típicos de fraude."""
    data_inicio = datetime(2024, 1, 1)

    dados = {
        # Fraudes tendem a ter valores mais altos
        "valor": np.clip(np.random.lognormal(mean=6.5, sigma=1.5, size=n), 100, 50000),
        # Fraudes acontecem mais de madrugada
        "hora": np.random.choice(range(24), size=n, p=_distribuicao_horas_fraude()),
        "dia_semana": np.random.choice(range(7), size=n),
        "categoria": np.random.choice(CATEGORIAS_COMERCIANTE, size=n,
                                       p=[0.05, 0.03, 0.02, 0.02, 0.10, 0.25, 0.15, 0.05, 0.10, 0.08, 0.10, 0.05]),
        "cidade": [fake.city() for _ in range(n)],
        # Mais transações em sequência rápida
        "num_transacoes_ultima_hora": np.random.poisson(lam=6, size=n),
        "num_transacoes_ultimo_dia": np.random.poisson(lam=15, size=n),
        # Distância maior da última transação
        "distancia_ultima_transacao_km": np.clip(np.random.exponential(scale=200, size=n), 50, 5000),
        "tipo_cartao": np.random.choice(["credito", "debito"], size=n, p=[0.85, 0.15]),
        "is_internacional": np.random.choice([0, 1], size=n, p=[0.60, 0.40]),
        "tentativas_senha_errada": np.random.choice([0, 1, 2, 3], size=n, p=[0.30, 0.25, 0.25, 0.20]),
        "dispositivo_conhecido": np.random.choice([1, 0], size=n, p=[0.30, 0.70]),
        "fraude": 1
    }

    df = pd.DataFrame(dados)
    df["timestamp"] = [data_inicio + timedelta(
        days=np.random.randint(0, 365),
        hours=int(df["hora"].iloc[i]),
        minutes=np.random.randint(0, 60)
    ) for i in range(n)]

    return df


def _distribuicao_horas_normais() -> list:
    """Distribuição de probabilidade de horários para transações normais (6h-22h)."""
    # Picos em horários comerciais
    probs = [0.03, 0.05, 0.08, 0.10, 0.12, 0.12, 0.11,
             0.10, 0.08, 0.07, 0.05, 0.04, 0.02, 0.01,
             0.01, 0.005, 0.005]
    total = sum(probs)
    return [p / total for p in probs]


def _distribuicao_horas_fraude() -> list:
    """Distribuição de probabilidade de horários para fraudes (0h-23h)."""
    # Picos de madrugada
    probs = [0.08, 0.09, 0.10, 0.10, 0.09, 0.07, 0.05, 0.04, 0.03, 0.03,
             0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02,
             0.02, 0.02, 0.02, 0.03]
    total = sum(probs)
    return [p / total for p in probs]


def carregar_ou_gerar_dados(caminho_dados: str = "data/transacoes.csv", forcar_geracao: bool = False) -> pd.DataFrame:
    """
    Carrega dados existentes ou gera novos dados sintéticos.

    Args:
        caminho_dados: Caminho para o arquivo CSV
        forcar_geracao: Se True, gera novos dados mesmo se o arquivo existir

    Returns:
        DataFrame com transações
    """
    if not forcar_geracao and os.path.exists(caminho_dados):
        df = pd.read_csv(caminho_dados, parse_dates=["timestamp"])
        print(f"✓ Dados carregados de {caminho_dados}: {len(df)} transações")
        return df

    print("⏳ Gerando dados sintéticos de transações...")
    df = gerar_dados_sinteticos(n_transacoes=50000, taxa_fraude=0.02)

    os.makedirs(os.path.dirname(caminho_dados), exist_ok=True)
    df.to_csv(caminho_dados, index=False)
    print(f"✓ Dados salvos em {caminho_dados}: {len(df)} transações ({df['fraude'].sum()} fraudes)")

    return df


def simular_transacao_tempo_real() -> dict:
    """
    Simula uma transação em tempo real para o dashboard.

    Returns:
        Dicionário com dados de uma transação individual
    """
    is_fraude = np.random.random() < 0.03  # 3% chance de fraude

    if is_fraude:
        transacao = {
            "transaction_id": f"TXN_{np.random.randint(100000, 999999)}",
            "timestamp": datetime.now().isoformat(),
            "valor": float(np.clip(np.random.lognormal(6.5, 1.5), 100, 50000)),
            "hora": datetime.now().hour,
            "dia_semana": datetime.now().weekday(),
            "categoria": np.random.choice(["eletrônicos", "viagem", "transferencia_pix", "pagamento_online"]),
            "cidade": fake.city(),
            "num_transacoes_ultima_hora": int(np.random.poisson(6)),
            "num_transacoes_ultimo_dia": int(np.random.poisson(15)),
            "distancia_ultima_transacao_km": float(np.clip(np.random.exponential(200), 50, 5000)),
            "tipo_cartao": "credito",
            "is_internacional": int(np.random.random() < 0.4),
            "tentativas_senha_errada": int(np.random.choice([0, 1, 2, 3])),
            "dispositivo_conhecido": int(np.random.random() < 0.3),
        }
    else:
        transacao = {
            "transaction_id": f"TXN_{np.random.randint(100000, 999999)}",
            "timestamp": datetime.now().isoformat(),
            "valor": float(np.clip(np.random.lognormal(4.0, 1.2), 5, 15000)),
            "hora": datetime.now().hour,
            "dia_semana": datetime.now().weekday(),
            "categoria": np.random.choice(CATEGORIAS_COMERCIANTE),
            "cidade": fake.city(),
            "num_transacoes_ultima_hora": int(np.random.poisson(1.5)),
            "num_transacoes_ultimo_dia": int(np.random.poisson(5)),
            "distancia_ultima_transacao_km": float(np.clip(np.random.exponential(5), 0, 50)),
            "tipo_cartao": np.random.choice(["credito", "debito"]),
            "is_internacional": int(np.random.random() < 0.05),
            "tentativas_senha_errada": int(np.random.choice([0, 0, 0, 1])),
            "dispositivo_conhecido": int(np.random.random() < 0.92),
        }

    return transacao


if __name__ == "__main__":
    df = carregar_ou_gerar_dados(forcar_geracao=True)
    print(f"\nResumo do dataset:")
    print(f"  Total de transações: {len(df):,}")
    print(f"  Transações normais: {(df['fraude'] == 0).sum():,}")
    print(f"  Transações fraudulentas: {(df['fraude'] == 1).sum():,}")
    print(f"  Taxa de fraude: {df['fraude'].mean():.2%}")
    print(f"\nValor médio (normal): R$ {df[df['fraude']==0]['valor'].mean():.2f}")
    print(f"Valor médio (fraude): R$ {df[df['fraude']==1]['valor'].mean():.2f}")

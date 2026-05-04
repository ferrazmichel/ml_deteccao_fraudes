# 🛡️ ML Análise de Fraude - Detecção de Fraudes em Transações Bancárias

Sistema de Machine Learning para detecção de fraudes em transações bancárias (cartão de crédito, PIX, débito) com dashboard de monitoramento em tempo real.

## 📋 Visão Geral

Este projeto implementa um pipeline completo de ML para classificar transações como **fraudulentas** ou **legítimas**, incluindo:

- **Geração de dados sintéticos** com padrões realistas de fraude
- **Feature Engineering** avançado (25+ features derivadas)
- **Múltiplos modelos** (XGBoost, Random Forest, Gradient Boosting, Logistic Regression)
- **Tratamento de desbalanceamento** com SMOTE
- **Dashboard interativo** em Streamlit com monitoramento em tempo real

## 🏗️ Estrutura do Projeto

```
ml_analise_fraude/
├── data/                    # Dados de transações (gerados automaticamente)
├── models/                  # Modelos treinados e artefatos
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Geração e carregamento de dados
│   ├── feature_engineering.py  # Criação de features
│   ├── model.py             # Treinamento e avaliação
│   └── predict.py           # Serviço de predição
├── dashboard/
│   └── app.py               # Dashboard Streamlit
├── train.py                 # Script principal de treinamento
├── requirements.txt         # Dependências
└── README.md
```

## 🚀 Como Executar

### 1. Instalar dependências

```bash
cd ml_analise_fraude
pip install -r requirements.txt
```

### 2. Treinar o modelo

```bash
python train.py
```

Isso irá:
- Gerar 50.000 transações sintéticas (2% fraudes)
- Criar features avançadas
- Treinar e comparar 5 modelos
- Salvar o melhor modelo em `models/`

### 3. Executar o Dashboard

```bash
streamlit run dashboard/app.py
```

O dashboard estará disponível em `http://localhost:8501`

## 📊 Dashboard

O dashboard possui 4 páginas:

1. **Visão Geral** - KPIs, matriz de confusão, comparação de modelos, feature importance
2. **Monitor Tempo Real** - Simulação de transações em tempo real com alertas de fraude
3. **Performance do Modelo** - Métricas detalhadas, trade-off precision/recall, radar chart
4. **Análise Exploratória** - Distribuições, correlações, estatísticas por classe

## 🧠 Features do Modelo

| Categoria | Features |
|-----------|----------|
| **Valor** | valor, log_valor, valor_alto, valor_muito_alto |
| **Temporal** | hora_sin/cos, dia_semana_sin/cos, is_madrugada, is_horario_comercial |
| **Frequência** | num_transacoes_ultima_hora/dia, razao_transacoes, transacoes_rapidas |
| **Geográfica** | distancia_ultima_transacao_km, distancia_anomala, is_internacional |
| **Segurança** | tentativas_senha_errada, dispositivo_conhecido |
| **Combinadas** | score_risco_basico, valor_x_internacional, valor_x_madrugada |

## 📈 Métricas Típicas

| Modelo | AUC-ROC | F1 (Fraude) | Precision | Recall |
|--------|---------|-------------|-----------|--------|
| XGBoost | ~0.99 | ~0.95 | ~0.93 | ~0.97 |
| Random Forest | ~0.99 | ~0.94 | ~0.91 | ~0.96 |
| XGBoost+SMOTE | ~0.99 | ~0.94 | ~0.90 | ~0.98 |

## 🔑 Padrões de Fraude Simulados

Os dados sintéticos simulam padrões reais de fraude:

- **Valores altos** - Fraudes tendem a ter valores significativamente maiores
- **Horário noturno** - Maior concentração entre 0h-5h
- **Múltiplas transações rápidas** - Burst de transações em curto período
- **Distância geográfica anômala** - Transações em locais distantes da última
- **Dispositivo desconhecido** - Uso de device não cadastrado
- **Transações internacionais** - Maior proporção em fraudes
- **Categorias específicas** - Eletrônicos, viagem, transferências

## 💡 Sobre o Dataset

O projeto gera **dados sintéticos** com distribuições estatísticas realistas baseadas em padrões conhecidos de fraude bancária. Para uso com dados reais, você pode:

1. Substituir o arquivo `data/transacoes.csv` por dados reais com as mesmas colunas
2. Usar o dataset [Credit Card Fraud Detection do Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) adaptando o `data_loader.py`

## 📝 Licença

Projeto educacional - uso livre.

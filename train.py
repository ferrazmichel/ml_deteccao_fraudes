"""
Script principal de treinamento do modelo de detecção de fraudes.

Executa o pipeline completo: carregamento → feature engineering → treino → avaliação → salvamento.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import train_test_split
from src.data_loader import carregar_ou_gerar_dados
from src.feature_engineering import preparar_features_modelo
from src.model import treinar_modelos, treinar_com_smote, salvar_modelo


def main():
    print("🚀 Iniciando pipeline de treinamento - Detecção de Fraudes")
    print("=" * 60)

    # 1. Carregar dados
    df = carregar_ou_gerar_dados(caminho_dados="data/transacoes.csv", forcar_geracao=True)

    # 2. Feature Engineering
    print("\n⚙️  Preparando features...")
    X, y, label_encoders, scaler, feature_names = preparar_features_modelo(df, fit=True)
    print(f"  ✓ {X.shape[1]} features criadas")
    print(f"  ✓ Shape final: {X.shape}")

    # 3. Split treino/teste (estratificado)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Treinar modelos
    resultados, melhor_modelo, nome_melhor = treinar_modelos(
        X_train, y_train, X_test, y_test, feature_names
    )

    # 5. Treinar com SMOTE para comparação
    metricas_smote, modelo_smote = treinar_com_smote(
        X_train, y_train, X_test, y_test, feature_names
    )

    # 6. Escolher modelo final (comparar SMOTE com melhor sem SMOTE)
    if metricas_smote["f1_fraude"] > resultados[nome_melhor]["f1_fraude"]:
        print(f"\n🏆 XGBoost+SMOTE superou {nome_melhor}!")
        modelo_final = modelo_smote
        metricas_final = metricas_smote
        nome_final = "XGBoost+SMOTE"
    else:
        modelo_final = melhor_modelo
        metricas_final = resultados[nome_melhor]
        nome_final = nome_melhor

    # Adicionar feature importance ao resultado final
    if "feature_importance" in resultados:
        metricas_final["feature_importance"] = resultados["feature_importance"]

    metricas_final["nome_modelo"] = nome_final
    metricas_final["comparacao_modelos"] = {
        k: {
            "auc_roc": v["auc_roc"],
            "f1_fraude": v["f1_fraude"],
            "precision_fraude": v["precision_fraude"],
            "recall_fraude": v["recall_fraude"]
        }
        for k, v in resultados.items() if k != "feature_importance"
    }
    metricas_final["comparacao_modelos"]["XGBoost+SMOTE"] = {
        "auc_roc": metricas_smote["auc_roc"],
        "f1_fraude": metricas_smote["f1_fraude"],
        "precision_fraude": metricas_smote["precision_fraude"],
        "recall_fraude": metricas_smote["recall_fraude"]
    }

    # 7. Salvar modelo
    salvar_modelo(
        modelo_final, label_encoders, scaler,
        feature_names, metricas_final, caminho="models/"
    )

    # 8. Resumo final
    print(f"\n{'=' * 60}")
    print("📊 RESUMO FINAL")
    print(f"{'=' * 60}")
    print(f"Modelo selecionado: {nome_final}")
    print(f"AUC-ROC: {metricas_final['auc_roc']:.4f}")
    print(f"PR-AUC: {metricas_final['pr_auc']:.4f}")
    print(f"F1 (fraude): {metricas_final['f1_fraude']:.4f}")
    print(f"Precision (fraude): {metricas_final['precision_fraude']:.4f}")
    print(f"Recall (fraude): {metricas_final['recall_fraude']:.4f}")
    print(f"Taxa Falso Positivo: {metricas_final['taxa_falso_positivo']:.4f}")
    print(f"Taxa Falso Negativo: {metricas_final['taxa_falso_negativo']:.4f}")
    cm = metricas_final["confusion_matrix"]
    print(f"\nMatriz de Confusão:")
    print(f"  TN={cm['tn']:,} | FP={cm['fp']:,}")
    print(f"  FN={cm['fn']:,} | TP={cm['tp']:,}")
    print(f"\n✅ Pipeline concluído! Execute 'streamlit run dashboard/app.py' para o dashboard.")


if __name__ == "__main__":
    main()

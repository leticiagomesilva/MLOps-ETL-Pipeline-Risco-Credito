import argparse

from Extract.RiscoCreditoExtract import RiscoCreditoExtract
from Transform.RiscoCreditoTransform import RiscoCreditoTransform
from Load.RiscoCreditoLoad import RiscoCreditoLoad
from Model.RiscoCreditoModel import RiscoCreditoModel


def main():
    parser = argparse.ArgumentParser(description="Pipeline ETL - Risco de Crédito")
    parser.add_argument(
        "--raw",
        default="data/raw/risco_credito.csv",
        help="Caminho do CSV bruto (raw)."
    )
    parser.add_argument(
        "--out",
        default="data/processed/risco_credito_processed.csv",
        help="Caminho do CSV processado (processed)."
    )
    args = parser.parse_args()

    extractor = RiscoCreditoExtract(args.raw)
    transformer = RiscoCreditoTransform()
    loader = RiscoCreditoLoad(args.out)

    print("[ETL] Extract...")
    df_raw = extractor.extract()
    print(f"[ETL] Linhas: {df_raw.shape[0]} | Colunas: {df_raw.shape[1]}")

    print("[ETL] Transform...")
    df_processed = transformer.transform(df_raw)
    print(f"[ETL] Processado -> Linhas: {df_processed.shape[0]} | Colunas: {df_processed.shape[1]}")

    print("[ETL] Load...")
    loader.load(df_processed)

    print(f"[ETL] Finalizado! Arquivo salvo em: {args.out}")

    print("\n[MODEL] Treino + Predição (Regressão Logística e Decision Tree)...")
    modeler = RiscoCreditoModel(test_size=0.30, random_state=42)
    modeler.run(df_processed, n_show=15)


if __name__ == "__main__":
    main()
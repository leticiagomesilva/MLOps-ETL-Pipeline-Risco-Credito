import numpy as np
import pandas as pd


class RiscoCreditoTransform:
    def __init__(self):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df.replace("?", np.nan, inplace=True)

        if "renda_mensal" in df.columns:
            df["renda_mensal"] = pd.to_numeric(df["renda_mensal"], errors="coerce")

        if "idade" in df.columns:
            df["idade"] = pd.to_numeric(df["idade"], errors="coerce")
            df["idade"] = df["idade"].fillna(df["idade"].median())

        if "renda_mensal" in df.columns:
            df["renda_mensal"] = df["renda_mensal"].fillna(df["renda_mensal"].median())

        if "numero_dependentes" in df.columns:
            df["numero_dependentes"] = pd.to_numeric(df["numero_dependentes"], errors="coerce")
            df["numero_dependentes"] = df["numero_dependentes"].fillna(0)


        if "ultima_compra" in df.columns and "data_cadastro" in df.columns:
            df["ultima_compra"] = pd.to_datetime(df["ultima_compra"], errors="coerce")
            df["data_cadastro"] = pd.to_datetime(df["data_cadastro"], errors="coerce")

            df["sem_ultima_compra"] = (df["data_cadastro"] - df["ultima_compra"]).dt.days

            df["sem_ultima_compra"] = df["sem_ultima_compra"].fillna(df["sem_ultima_compra"].median())

        cols_to_drop = ["nome", "ultima_compra", "cliente_id", "data_cadastro"]
        df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

        if "idade" in df.columns:
            df["idade"] = df["idade"].round().astype(int)

        if "numero_dependentes" in df.columns:
            df["numero_dependentes"] = df["numero_dependentes"].round().astype(int)

        categorical_cols = []
        for c in ["estado_civil", "canal_aquisicao"]:
            if c in df.columns:
                categorical_cols.append(c)

        if categorical_cols:
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

        return df
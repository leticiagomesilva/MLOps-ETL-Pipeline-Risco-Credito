import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


class RiscoCreditoModel:
    def __init__(self, test_size: float = 0.30, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state

    def run(self, df_processed: pd.DataFrame, n_show: int = 15) -> None:
        if "inadimplente" not in df_processed.columns:
            raise ValueError("Coluna target 'inadimplente' não encontrada no DataFrame processado.")

        df_model = df_processed.copy()
        y = df_model["inadimplente"]
        X = df_model.drop(columns=["inadimplente"])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if y.nunique() > 1 else None
        )

        log_reg = Pipeline(steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, solver="liblinear", random_state=self.random_state))
        ])

        tree = DecisionTreeClassifier(random_state=self.random_state)

        modelos = {
            "Regressão Logística": log_reg,
            "Decision Tree": tree
        }

        for nome, modelo in modelos.items():
            modelo.fit(X_train, y_train)
            y_pred = modelo.predict(X_test)

            print(f"\n===== {nome} =====")
            print("Accuracy :", accuracy_score(y_test, y_pred))
            print("Precision:", precision_score(y_test, y_pred, zero_division=0))
            print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
            print("F1-score :", f1_score(y_test, y_pred, zero_division=0))
            print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred))
            print("\nRelatório:\n", classification_report(y_test, y_pred, zero_division=0))

            out = pd.DataFrame({
                "real": y_test.reset_index(drop=True),
                "predito": pd.Series(y_pred)
            })

            if hasattr(modelo, "predict_proba"):
                proba = modelo.predict_proba(X_test)[:, 1]
                out["prob_inadimplente"] = proba

                print("\nAmostra (maiores probabilidades):")
                print(out.sort_values("prob_inadimplente", ascending=False).head(n_show).to_string(index=False))
            else:
                print("\nAmostra (real vs predito):")
                print(out.head(n_show).to_string(index=False))
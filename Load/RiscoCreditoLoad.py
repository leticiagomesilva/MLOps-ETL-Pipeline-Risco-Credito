import os 
import pandas as pd

class RiscoCreditoLoad:
    def __init__(self, output_path: str):
        self.output_path = output_path

    def load(self, df: pd.DataFrame) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        df.to_csv(self.output_path, index=False)
import os
from typing import Dict, List, Any
import numpy as np
import pandas as pd


class DataLoader:

    REQUIRED_COLUMNS = ["Отрасль", "Год", "Q", "K", "L"]

    def __init__(self, filepath: str) -> None:
        self.filepath = filepath

    def load_data(self) -> Dict[str, Dict[str, Any]]:
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"Файл исходных данных не найден: {self.filepath}")

        df = pd.read_excel(self.filepath)
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"В файле отсутствуют обязательные столбцы: {missing_cols}")

        if df.empty:
            raise ValueError("Таблица исходных данных пуста.")

        if df[self.REQUIRED_COLUMNS].isnull().any().any():
            raise ValueError("В таблице исходных данных обнаружены пропущенные значения (NaN).")

        for col in ["Q", "K", "L"]:
            if (df[col] <= 0).any():
                raise ValueError(
                    f"Столбец '{col}' содержит нулевые или отрицательные значения, "
                    "логарифмирование невозможно."
                )

        if df.duplicated(subset=["Отрасль", "Год"]).any():
            raise ValueError("Обнаружены дублирующиеся записи по паре (Отрасль, Год).")

        data_dict: Dict[str, Dict[str, Any]] = {}
        for industry in df["Отрасль"].unique():
            sub_df = df[df["Отрасль"] == industry].sort_values("Год")
            if len(sub_df) < 4:
                raise ValueError(
                    f"Для отрасли '{industry}' недостаточно наблюдений ({len(sub_df)}), "
                    "требуется минимум 4 точки для оценки регрессии с 2 факторами."
                )
            data_dict[str(industry).strip()] = {
                "years": sub_df["Год"].astype(int).tolist(),
                "Q": sub_df["Q"].astype(float).tolist(),
                "K": sub_df["K"].astype(float).tolist(),
                "L": sub_df["L"].astype(float).tolist(),
            }
        return data_dict

    @staticmethod
    def estimate_default_economic_params(
        data: Dict[str, Any], labor_share: float = 0.3, budget_reserve: float = 1.04
    ) -> Dict[str, float]:
        K_arr = np.array(data["K"], dtype=float)
        L_th_arr = np.array(data["L"], dtype=float) * 1000.0  # перевод из млн чел. в тыс. чел.

        p_l_years = (labor_share * K_arr) / L_th_arr
        p_l_mean = float(np.mean(p_l_years))

        total_costs_years = K_arr + p_l_years * L_th_arr
        max_cost = float(np.max(total_costs_years))
        recommended_budget = float(np.ceil((max_cost * budget_reserve) / 10000.0) * 10000.0)

        return {
            "p_k": 1.0,
            "p_l_th": round(p_l_mean, 2),
            "max_fact_cost": round(max_cost, 2),
            "budget": recommended_budget,
        }
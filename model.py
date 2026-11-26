from typing import Dict, Any
import numpy as np
from scipy.stats import f as f_dist
import statsmodels.api as sm


class CobbDouglasModel:

    def __init__(self, data: Dict[str, Any], significance_level: float = 0.05) -> None:
        self.data = data
        self.significance_level = significance_level
        self.A: float = 0.0
        self.alpha: float = 0.0
        self.beta: float = 0.0

    def fit(self) -> Dict[str, Any]:
        Q = np.array(self.data["Q"], dtype=float)
        K = np.array(self.data["K"], dtype=float)
        L = np.array(self.data["L"], dtype=float)

        if np.any(Q <= 0) or np.any(K <= 0) or np.any(L <= 0):
            raise ValueError("Значения Q, K и L должны быть строго положительными.")

        lnQ = np.log(Q)
        lnK = np.log(K)
        lnL = np.log(L)

        X = sm.add_constant(np.column_stack((lnK, lnL)))
        ols_res = sm.OLS(lnQ, X).fit()

        self.A = float(np.exp(ols_res.params[0]))
        self.alpha = float(ols_res.params[1])
        self.beta = float(ols_res.params[2])

        Q_pred = self.A * (K ** self.alpha) * (L ** self.beta)
        mape = float(np.mean(np.abs((Q - Q_pred) / Q)) * 100.0)

        n = len(Q)
        k_factors = 2
        df1 = k_factors
        df2 = n - k_factors - 1
        f_crit = float(f_dist.ppf(1.0 - self.significance_level, dfn=df1, dfd=df2))
        f_stat = float(ols_res.fvalue)
        is_significant = bool(f_stat > f_crit)

        returns_sum = self.alpha + self.beta
        if np.isclose(returns_sum, 1.0, atol=1e-3):
            scale_type = "Постоянная"
        elif returns_sum > 1.0:
            scale_type = "Возрастающая"
        else:
            scale_type = "Убывающая"

        return {
            "A": self.A,
            "alpha": self.alpha,
            "beta": self.beta,
            "returns_to_scale": returns_sum,
            "scale_type": scale_type,
            "R2": float(ols_res.rsquared),
            "Adj_R2": float(ols_res.rsquared_adj),
            "F_stat": f_stat,
            "F_crit": f_crit,
            "p_value": float(ols_res.f_pvalue),
            "is_significant": is_significant,
            "MAPE": mape,
            "Q_pred": Q_pred.tolist(),
        }
from typing import Dict, Any, List
import numpy as np
from scipy.optimize import minimize


class ProductionOptimizer:

    def __init__(self, A: float, alpha: float, beta: float) -> None:
        self.A = float(A)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def _predict_q(self, K_mln: float, L_th: float) -> float:

        L_mln = L_th / 1000.0
        return float(self.A * (K_mln ** self.alpha) * (L_mln ** self.beta))

    def optimize_analytical(
        self, budget: float, p_k: float = 1.0, p_l_th: float = 2700.0
    ) -> Dict[str, float]:
        if p_k <= 0 or p_l_th <= 0:
            raise ZeroDivisionError("Цены ресурсов p_k и p_l должны быть строго больше нуля.")
        if budget <= 0:
            raise ValueError("Бюджет должен быть строго положительным.")
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("Коэффициенты эластичности alpha и beta должны быть положительными.")

        elast_sum = self.alpha + self.beta
        K_opt = (self.alpha / elast_sum) * (budget / p_k)
        L_opt_th = (self.beta / elast_sum) * (budget / p_l_th)
        Q_opt = self._predict_q(K_opt, L_opt_th)

        cap_share = (p_k * K_opt / budget) * 100.0
        lab_share = (p_l_th * L_opt_th / budget) * 100.0

        return {
            "K_opt": float(K_opt),
            "L_opt_th": float(L_opt_th),
            "L_opt_mln": float(L_opt_th / 1000.0),
            "Q_opt": float(Q_opt),
            "total_cost": float(p_k * K_opt + p_l_th * L_opt_th),
            "capital_share_pct": float(cap_share),
            "labor_share_pct": float(lab_share),
        }

    def optimize_numerical(
        self,
        budget: float,
        p_k: float = 1.0,
        p_l_th: float = 2700.0,
        k_init: float = 1000000.0,
        l_init_th: float = 140.0,
    ) -> Dict[str, float]:
        if p_k <= 0 or p_l_th <= 0:
            raise ZeroDivisionError("Цены ресурсов p_k и p_l должны быть строго больше нуля.")
        if budget <= 0:
            raise ValueError("Бюджет должен быть строго положительным.")

        def objective(vars_vec: np.ndarray) -> float:
            k_val, l_th_val = vars_vec
            return -self._predict_q(k_val, l_th_val)

        constraints = [
            {"type": "ineq", "fun": lambda v: budget - (p_k * v[0] + p_l_th * v[1])}
        ]
        bounds = [(1e-3, budget / p_k), (1e-3, budget / p_l_th)]

        res = minimize(
            objective,
            x0=np.array([k_init, l_init_th], dtype=float),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        K_num, L_num_th = float(res.x[0]), float(res.x[1])
        Q_num = self._predict_q(K_num, L_num_th)

        return {
            "K_opt": K_num,
            "L_opt_th": L_num_th,
            "Q_opt": Q_num,
            "success": bool(res.success),
        }

    def run_scenarios(
        self, base_budget: float, p_k: float, p_l_th: float
    ) -> List[Dict[str, Any]]:
        scenarios = [
            ("Базовый сценарий", base_budget, p_k, p_l_th),
            ("Сокращение бюджета (-20%)", base_budget * 0.8, p_k, p_l_th),
            ("Расширение бюджета (+20%)", base_budget * 1.2, p_k, p_l_th),
            ("Снижение стоимости труда (-20%)", base_budget, p_k, p_l_th * 0.8),
            ("Рост стоимости труда (+20%)", base_budget, p_k, p_l_th * 1.2),
            ("Снижение стоимости капитала (-20%)", base_budget, p_k * 0.8, p_l_th),
            ("Рост стоимости капитала (+20%)", base_budget, p_k * 1.2, p_l_th),
        ]
        results: List[Dict[str, Any]] = []
        base_q = self.optimize_analytical(base_budget, p_k, p_l_th)["Q_opt"]

        for name, b_val, pk_val, pl_val in scenarios:
            opt = self.optimize_analytical(b_val, pk_val, pl_val)
            delta_q_pct = ((opt["Q_opt"] - base_q) / base_q) * 100.0
            results.append(
                {
                    "Сценарий": name,
                    "Бюджет B (млн руб.)": round(b_val, 2),
                    "Цена капитала p_k": round(pk_val, 3),
                    "Цена труда p_l (млн руб./тыс. чел.)": round(pl_val, 2),
                    "K* (млн руб.)": round(opt["K_opt"], 2),
                    "L* (тыс. чел.)": round(opt["L_opt_th"], 2),
                    "Q* (млн руб.)": round(opt["Q_opt"], 2),
                    "Изменение Q* к базе (%)": round(delta_q_pct, 2),
                }
            )
        return results
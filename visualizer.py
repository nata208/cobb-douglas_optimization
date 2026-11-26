import matplotlib
matplotlib.use("Agg")
import os
from typing import List
import matplotlib.pyplot as plt


class PlotBuilder:

    @staticmethod
    def _configure_style() -> None:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False

    @classmethod
    def plot_regression(
        cls,
        years: List[int],
        Q_fact: List[float],
        Q_pred: List[float],
        industry_name: str,
        save_path: str,
    ) -> None:
        cls._configure_style()
        plt.figure(figsize=(8.5, 5.0), dpi=300)
        plt.plot(years, Q_fact, marker="o", linewidth=2, label="Фактический выпуск (Q_стат)")
        plt.plot(years, Q_pred, marker="s", linestyle="--", linewidth=2, label="Расчетный выпуск (Q_расч)")
        plt.title(f"Динамика выпуска: {industry_name}", fontsize=12, fontweight="bold")
        plt.xlabel("Год", fontsize=10)
        plt.ylabel("Объем выпуска Q, млн руб.", fontsize=10)
        plt.legend(fontsize=9.5)
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()

    @classmethod
    def plot_scenario(
        cls,
        budgets: List[float],
        q_maxs: List[float],
        base_budget: float,
        base_q: float,
        industry_name: str,
        save_path: str,
    ) -> None:
        cls._configure_style()
        plt.figure(figsize=(8.5, 5.0), dpi=300)
        plt.plot(budgets, q_maxs, color="#2B6CB0", linewidth=2, label="Максимальный выпуск Q*(B)")
        plt.scatter(
            [base_budget],
            [base_q],
            color="#C53030",
            s=90,
            zorder=5,
            label=f"Базовый план (B = {base_budget:,.0f})",
        )
        plt.title(f"Зависимость максимального выпуска от бюджета: {industry_name}", fontsize=12, fontweight="bold")
        plt.xlabel("Бюджет B, млн руб.", fontsize=10)
        plt.ylabel("Максимальный выпуск Q*, млн руб.", fontsize=10)
        plt.legend(fontsize=9.5)
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()

    @classmethod
    def plot_labor_price_sensitivity(
        cls,
        p_l_values: List[float],
        l_opts: List[float],
        q_opts: List[float],
        industry_name: str,
        save_path: str,
    ) -> None:
        cls._configure_style()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=300)

        ax1.plot(p_l_values, l_opts, marker="o", color="#2F855A", linewidth=2)
        ax1.set_title("Оптимальная численность L*", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Цена труда p_L, млн руб./тыс. чел.", fontsize=9.5)
        ax1.set_ylabel("Численность L*, тыс. чел.", fontsize=9.5)
        ax1.grid(True, linestyle=":", alpha=0.7)

        ax2.plot(p_l_values, q_opts, marker="s", color="#805AD5", linewidth=2)
        ax2.set_title("Максимальный выпуск Q*", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Цена труда p_L, млн руб./тыс. чел.", fontsize=9.5)
        ax2.set_ylabel("Выпуск Q*, млн руб.", fontsize=9.5)
        ax2.grid(True, linestyle=":", alpha=0.7)

        fig.suptitle(f"Чувствительность решения к цене труда: {industry_name}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
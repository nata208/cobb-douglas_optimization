import argparse
import os
import sys
import time
from typing import Optional
import numpy as np
import pandas as pd
from data_loader import DataLoader
from model import CobbDouglasModel
from optimizer import ProductionOptimizer
from visualizer import PlotBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Программный комплекс моделирования и оптимизации производства (ПФ Кобба - Дугласа)"
    )
    parser.add_argument("--input", type=str, default=None, help="Путь к входному файлу Excel (.xlsx)")
    parser.add_argument("--output-dir", type=str, default="results", help="Каталог для сохранения отчетов и графиков")
    parser.add_argument("--p-k", type=float, default=None, help="Цена единицы капитала (по умолчанию 1.0)")
    parser.add_argument("--p-l", type=float, default=None, help="Цена труда (млн руб./тыс. чел.)")
    parser.add_argument("--budget", type=float, default=None, help="Общий бюджет предприятия/отрасли (млн руб.)")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Запуск без вопросов в консоли (незаданные параметры рассчитываются автоматически)",
    )
    return parser.parse_args()


def _prompt_float(prompt_text: str) -> Optional[float]:
    raw = input(prompt_text).strip()
    if raw == "":
        return None
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        print("  -> Некорректный ввод! Будет использовано значение по умолчанию.")
        return None


def main() -> None:
    args = parse_args()

    # Определяем режим: если флаги переданы или указан --non-interactive, не спрашиваем ввод
    has_cli_params = any(
        val is not None for val in (args.input, args.p_k, args.p_l, args.budget)
    )
    interactive = not (args.non_interactive or has_cli_params)

    input_file = args.input if args.input is not None else "data.xlsx"
    user_p_k = args.p_k
    user_p_l = args.p_l
    user_budget = args.budget

    if interactive:
        print("=== ЗАПУСК ПРОГРАММНОГО КОМПЛЕКСА ===")
        entered_file = input("Введите имя файла с данными [по умолчанию data.xlsx]: ").strip()
        if entered_file:
            input_file = entered_file

        print("\n--- НАСТРОЙКА ЭКОНОМИЧЕСКОГО СЦЕНАРИЯ ---")
        print("(Нажмите Enter, чтобы рассчитать параметры автоматически по данным отрасли)")
        user_p_k = _prompt_float("Введите цену капитала p_k [по умолчанию 1.0]: ")
        user_p_l = _prompt_float("Введите цену труда p_l, млн руб./тыс. чел. [Enter — авторасчет]: ")
        user_budget = _prompt_float("Введите общий бюджет B, млн руб. [Enter — авторасчет]: ")

    t_start = time.perf_counter()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nЗагрузка и проверка данных из '{input_file}'...")
    try:
        loader = DataLoader(input_file)
        data_dict = loader.load_data()
    except Exception as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        sys.exit(1)

    summary_rows = []
    dynamics_rows = []
    optimization_rows = []
    scenarios_rows = []

    for industry, data in data_dict.items():
        print(f"\n--- Анализ отрасли: {industry} ---")
        model = CobbDouglasModel(data)
        metrics = model.fit()

        print(
            f"Модель: Q = {metrics['A']:.4f} * K^{metrics['alpha']:.4f} * L^{metrics['beta']:.4f} "
            f"(отдача от масштаба: {metrics['returns_to_scale']:.4f} — {metrics['scale_type']})"
        )
        print(
            f"Качество: R2 = {metrics['R2']:.4f}, F = {metrics['F_stat']:.2f} "
            f"(F_крит = {metrics['F_crit']:.2f}, значима: {'Да' if metrics['is_significant'] else 'Нет'}), "
            f"MAPE = {metrics['MAPE']:.2f}%"
        )

        # График регрессии
        safe_name = industry.replace(" ", "_").replace(",", "")
        reg_plot_path = os.path.join(args.output_dir, f"{safe_name}_регрессия.png")
        PlotBuilder.plot_regression(data["years"], data["Q"], metrics["Q_pred"], industry, reg_plot_path)

        summary_rows.append(
            {
                "Отрасль": industry,
                "A": round(metrics["A"], 6),
                "Alpha (капитал)": round(metrics["alpha"], 5),
                "Beta (труд)": round(metrics["beta"], 5),
                "Сумма эластичностей": round(metrics["returns_to_scale"], 5),
                "Отдача от масштаба": metrics["scale_type"],
                "R2": round(metrics["R2"], 4),
                "Скорр. R2": round(metrics["Adj_R2"], 4),
                "F-статистика": round(metrics["F_stat"], 2),
                "F-критическое (0.05)": round(metrics["F_crit"], 2),
                "p-value": round(metrics["p_value"], 5),
                "Стат. значимость": "Значима" if metrics["is_significant"] else "Не значима",
                "MAPE (%)": round(metrics["MAPE"], 2),
            }
        )

        for yr, q_f, q_p, k_v, l_v in zip(
            data["years"], data["Q"], metrics["Q_pred"], data["K"], data["L"]
        ):
            rel_err = abs(q_f - q_p) / q_f * 100.0
            dynamics_rows.append(
                {
                    "Отрасль": industry,
                    "Год": yr,
                    "K (млн руб.)": k_v,
                    "L (млн чел.)": l_v,
                    "Q факт (млн руб.)": round(q_f, 2),
                    "Q расчет (млн руб.)": round(q_p, 2),
                    "Отклонение (%)": round(rel_err, 2),
                }
            )

        # Экономические параметры и оптимизация
        defaults = DataLoader.estimate_default_economic_params(data)
        p_k = user_p_k if user_p_k is not None else defaults["p_k"]
        p_l_th = user_p_l if user_p_l is not None else defaults["p_l_th"]
        budget = user_budget if user_budget is not None else defaults["budget"]

        optimizer = ProductionOptimizer(metrics["A"], metrics["alpha"], metrics["beta"])
        opt_exact = optimizer.optimize_analytical(budget=budget, p_k=p_k, p_l_th=p_l_th)
        opt_num = optimizer.optimize_numerical(
            budget=budget,
            p_k=p_k,
            p_l_th=p_l_th,
            k_init=float(np.mean(data["K"])),
            l_init_th=float(np.mean(data["L"]) * 1000.0),
        )

        fact_k_last = float(data["K"][-1])
        fact_l_th_last = float(data["L"][-1] * 1000.0)
        fact_q_last = float(data["Q"][-1])
        growth_q_pct = ((opt_exact["Q_opt"] - fact_q_last) / fact_q_last) * 100.0

        print(
            f"[ОПТИМИЗАЦИЯ] B = {budget:,.0f} млн руб., p_L = {p_l_th:,.2f} млн руб./тыс. чел. -> "
            f"K* = {opt_exact['K_opt']:,.2f} млн руб., L* = {opt_exact['L_opt_th']:,.2f} тыс. чел.\n "
            f"Q* = {opt_exact['Q_opt']:,.2f} млн руб. (изменение к 2022 г.: {growth_q_pct:+.2f}%)"
        )

        optimization_rows.append(
            {
                "Отрасль": industry,
                "Бюджет B (млн руб.)": round(budget, 2),
                "Цена капитала p_k": round(p_k, 3),
                "Цена труда p_l (млн руб./тыс. чел.)": round(p_l_th, 2),
                "K факт 2022 (млн руб.)": round(fact_k_last, 2),
                "K* оптим (млн руб.)": round(opt_exact["K_opt"], 2),
                "L факт 2022 (тыс. чел.)": round(fact_l_th_last, 2),
                "L* оптим (тыс. чел.)": round(opt_exact["L_opt_th"], 2),
                "Q факт 2022 (млн руб.)": round(fact_q_last, 2),
                "Q* оптим (млн руб.)": round(opt_exact["Q_opt"], 2),
                "Q* численно SLSQP (млн руб.)": round(opt_num["Q_opt"], 2),
                "Изменение Q* к 2022 г. (%)": round(growth_q_pct, 2),
                "Доля капитала в B (%)": round(opt_exact["capital_share_pct"], 2),
                "Доля труда в B (%)": round(opt_exact["labor_share_pct"], 2),
            }
        )

        # Сценарный анализ
        scen_list = optimizer.run_scenarios(base_budget=budget, p_k=p_k, p_l_th=p_l_th)
        for row in scen_list:
            scenarios_rows.append({"Отрасль": industry, **row})

        # График зависимости Q*(B)
        budgets_grid = np.linspace(budget * 0.4, budget * 1.8, 25).tolist()
        q_grid = [
            optimizer.optimize_analytical(b_val, p_k, p_l_th)["Q_opt"]
            for b_val in budgets_grid
        ]
        scen_plot_path = os.path.join(args.output_dir, f"{safe_name}_бюджет_сценарий.png")
        PlotBuilder.plot_scenario(
            budgets_grid, q_grid, budget, opt_exact["Q_opt"], industry, scen_plot_path
        )

        # График чувствительности к цене труда
        pl_grid = np.linspace(p_l_th * 0.6, p_l_th * 1.5, 15).tolist()
        l_grid = [
            optimizer.optimize_analytical(budget, p_k, pl_val)["L_opt_th"]
            for pl_val in pl_grid
        ]
        q_pl_grid = [
            optimizer.optimize_analytical(budget, p_k, pl_val)["Q_opt"]
            for pl_val in pl_grid
        ]
        sens_plot_path = os.path.join(args.output_dir, f"{safe_name}_чувствительность_труд.png")
        PlotBuilder.plot_labor_price_sensitivity(
            pl_grid, l_grid, q_pl_grid, industry, sens_plot_path
        )

    # Сохранение многостраничного отчета Excel
    report_excel_path = os.path.join(args.output_dir, "Результаты_оптимизации.xlsx")
    with pd.ExcelWriter(report_excel_path, engine="openpyxl") as writer:
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Модели_Кобба_Дугласа", index=False)
        pd.DataFrame(dynamics_rows).to_excel(writer, sheet_name="Динамика_выпуска", index=False)
        pd.DataFrame(optimization_rows).to_excel(writer, sheet_name="Оптимизация_ресурсов", index=False)
        pd.DataFrame(scenarios_rows).to_excel(writer, sheet_name="Сценарный_анализ", index=False)

    elapsed = time.perf_counter() - t_start
    print(f"\n=== РАБОТА ЗАВЕРШЕНА за {elapsed:.3f} с ===")
    print(f"Графики (.png) и книга Excel '{report_excel_path}' сохранены в каталог '{args.output_dir}'.")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
示例：使用 COBRApy 把摄取/分泌/生长数据约束到模型并运行 FBA
依赖: cobra, pandas, numpy, scipy
pip install cobra pandas scipy
"""
import cobra
import pandas as pd
import numpy as np
from scipy.optimize import minimize

def load_measurements(path):
    # 期望 CSV 列: measurement_type, metabolite, value, sd(optional), time(optional)
    df = pd.read_csv(path)
    return df

def map_metabolite_to_exchange(model, metabolite_name):
    # 简单 mapping: 直接查找 reaction.id 或 reaction.name 包含 metabolite_name
    for rxn in model.exchanges:
        if metabolite_name.lower() in rxn.id.lower() or (rxn.name and metabolite_name.lower() in rxn.name.lower()):
            return rxn.id
    # 返回 None 表示未找到
    return None

def apply_flux_constraints(model, measurements):
    # measurements 是 DataFrame
    m = model.copy()
    biomass_rxn = None
    for rx in m.reactions:
        if 'biomass' in rx.id.lower() or ('biomass' in (rx.name or '').lower()):
            biomass_rxn = rx
            break

    for _, row in measurements.iterrows():
        typ = str(row['measurement_type']).lower()
        met = row['metabolite']
        try:
            val = float(row['value'])
        except Exception:
            print(f"[WARN] 非数字的 value: {row['value']}")
            continue
        rxn_id = map_metabolite_to_exchange(m, met)
        if rxn_id is None:
            print(f"[WARN] 未找到 exchange 对应: {met}")
            continue
        rxn = m.reactions.get_by_id(rxn_id)
        if typ == "uptake":
            # 假设 value 给的是正值摄取速率 (mmol/gDW/h)，在模型中摄取为负
            rxn.lower_bound = -abs(val)
        elif typ == "secretion":
            rxn.upper_bound = max(rxn.upper_bound, float(val))
        elif typ == "growth":
            if biomass_rxn is None:
                print("[WARN] 未找到 biomass reaction，无法设置生长约束。")
            else:
                biomass_rxn.lower_bound = val  # 强制至少达到观测生长速率
        else:
            print(f"[WARN] 未识别的测量类型: {typ}")
    return m

def run_fba(model, solver=None):
    if solver:
        with model as m:
            try:
                m.solver = solver
            except Exception:
                pass
            sol = m.optimize()
    else:
        sol = model.optimize()
    return sol

def fit_unknown_uptakes(model, measurements, unknown_metabolites):
    """
    拟合未知的摄取上限，使得模型预测的分泌和生长最接近观测值。
    返回 scipy.optimize 的结果对象。
    """
    base_model = model.copy()

    # Identify exchange reactions for unknowns
    ex_ids = []
    for met in unknown_metabolites:
        rxn_id = map_metabolite_to_exchange(base_model, met)
        if rxn_id is None:
            raise ValueError(f"No exchange for {met}")
        ex_ids.append(rxn_id)

    def loss(x):
        m = base_model.copy()
        for i, rxn_id in enumerate(ex_ids):
            rxn = m.reactions.get_by_id(rxn_id)
            rxn.lower_bound = -abs(x[i])
        sol = m.optimize()
        if sol.status != 'optimal':
            return 1e6 + np.sum(np.square(x))*1e-3
        resid = []
        for _, row in measurements[measurements['measurement_type'].str.lower()=='secretion'].iterrows():
            rid = map_metabolite_to_exchange(m, row['metabolite'])
            if rid is None: continue
            v_pred = sol.fluxes.get(rid, 0.0)
            resid.append(v_pred - float(row['value']))
        for _, row in measurements[measurements['measurement_type'].str.lower()=='growth'].iterrows():
            biomass_rxn = None
            for rx in m.reactions:
                if 'biomass' in rx.id.lower() or ('biomass' in (rx.name or '').lower()):
                    biomass_rxn = rx.id
                    break
            if biomass_rxn:
                resid.append(sol.fluxes.get(biomass_rxn, 0.0) - float(row['value']))
        return float(np.sum(np.square(resid)))

    x0 = np.array([1.0]*len(ex_ids))
    bnds = [(0.0, 100.0)]*len(ex_ids)
    res = minimize(loss, x0, bounds=bnds, method='L-BFGS-B')
    return res


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=False, default="models/model.sbml", help="GEM model (SBML/json supported by COBRApy)")
    parser.add_argument("--measurements", required=False, default="data/measurements_example.csv", help="CSV measurements")
    parser.add_argument("--fit_unknowns", nargs="*", default=[], help="metabolites to fit (by name matching exchange)")
    parser.add_argument("--solver", required=False, default=None, help="Optional solver id to set in COBRApy (e.g. 'gurobi')")
    args = parser.parse_args()

    if args.model.endswith('.xml') or args.model.endswith('.sbml'):
        model = cobra.io.read_sbml_model(args.model)
    elif args.model.endswith('.json') or args.model.endswith('.json.gz'):
        model = cobra.io.load_json_model(args.model)
    else:
        # try generic loader
        model = cobra.io.read_sbml_model(args.model)

    measurements = load_measurements(args.measurements)
    constrained_model = apply_flux_constraints(model, measurements)
    sol = run_fba(constrained_model, solver=args.solver)
    print("FBA status:", sol.status)
    print("Objective value:", sol.objective_value)
    for _, row in measurements.iterrows():
        if row['measurement_type'].lower() in ['uptake', 'secretion']:
            rid = map_metabolite_to_exchange(constrained_model, row['metabolite'])
            if rid:
                print(f"{row['metabolite']} pred flux = {sol.fluxes.get(rid,0.0)} (measured {row['value']})")
    if args.fit_unknowns:
        res = fit_unknown_uptakes(constrained_model, measurements, args.fit_unknowns)
        print("Fit result:", res)

if __name__ == "__main__":
    main()
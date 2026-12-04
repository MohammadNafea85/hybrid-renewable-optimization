"""
main.py (v2)
------------
End-to-end pipeline:
  1. Baseline hybrid (10 MW solar / 10 MW wind / 20 MWh battery)
  2. Optimizer sweep over demand-coverage targets (60-90%)
  3. Sensitivity analysis on the break-even design
  4. Charts + results.json

Run:  py main.py     (from inside the src folder)
"""

import os
import json
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import generate_site_data
from solar_model import solar_power_output
from wind_model import wind_farm_output
from battery_model import simulate_battery
from optimizer import optimize_mix, evaluate_configuration
from financial_model import COST_ASSUMPTIONS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
DEMAND_MW = 12.0
AVOIDED_COST = 65          # USD/MWh value of energy that displaces grid purchases
COVERAGE_TARGETS = (0.6, 0.7, 0.8, 0.9)


def evaluate(cfg, assumptions=None, avoided=AVOIDED_COST):
    data = generate_site_data()
    demand = np.full(8760, DEMAND_MW)
    _, cov, fin = evaluate_configuration(
        (cfg["solar_mw"], cfg["wind_mw"], cfg["battery_mwh"]),
        data, demand, avoided, assumptions=assumptions)
    return cov, fin


def plot_generation_profile(data, solar, wind, path):
    s, e = 24 * 172, 24 * 172 + 24 * 7
    h = np.arange(e - s)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(h, solar[s:e], label="Solar (MW)", color="#f2a900", lw=1.8)
    ax.plot(h, wind[s:e], label="Wind (MW)", color="#2b6ca3", lw=1.8)
    ax.plot(h, (solar + wind)[s:e], "--", label="Combined", color="#333", lw=1.2, alpha=.7)
    ax.set(xlabel="Hour of week (summer)", ylabel="Power (MW) - 10 MW each",
           title="Solar-Wind Complementarity - Sample Summer Week (Zafarana)")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_duration_curve(generation, demand, path):
    g = np.sort(generation)[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(np.arange(len(g)) / len(g) * 100, g, color="#2e8b57", label="Baseline Solar+Wind")
    ax.axhline(demand, color="#c0392b", ls="--", label=f"Demand ({demand} MW)")
    ax.set(xlabel="% of year", ylabel="Power (MW)", title="Generation Duration Curve vs Demand")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_config_comparison(configs, path):
    labels = ["Solar (MW)", "Wind (MW)", "Battery (MWh)"]
    keys = ["solar_mw", "wind_mw", "battery_mwh"]
    colors = ["#95a5a6", "#3498db", "#e67e22", "#27ae60"]
    x = np.arange(3); w = 0.8 / len(configs)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (name, c) in enumerate(configs.items()):
        vals = [c[k] for k in keys]
        bars = ax.bar(x + (i - (len(configs) - 1) / 2) * w, vals, w, label=name, color=colors[i % 4])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title("System Size: Baseline vs Optimized for Different Coverage Targets")
    ax.legend(); ax.grid(alpha=.3, axis="y"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_coverage_tradeoff(sweep, path):
    cov = [r["coverage_ratio"] * 100 for r in sweep]
    cost = [r["served_lcoe_usd_mwh"] for r in sweep]
    npv = [r["npv_usd"] / 1e6 for r in sweep]
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(cov, cost, "o-", color="#c0392b", lw=2, label="Net cost of served energy ($/MWh)")
    ax1.axhline(AVOIDED_COST, color="#555", ls="--", label=f"Value of energy (${AVOIDED_COST}/MWh)")
    ax1.set_xlabel("Demand coverage target (%)"); ax1.set_ylabel("$/MWh")
    ax2 = ax1.twinx()
    ax2.bar(cov, npv, width=4, alpha=.3, color="#2980b9", label="After-tax NPV ($M)")
    ax2.axhline(0, color="#2980b9", lw=.8); ax2.set_ylabel("NPV ($M)")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
    ax1.set_title("Cost of Reliability: Each Extra % of Coverage Costs More")
    ax1.grid(alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_cash_flows(series, path):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name, cf in series.items():
        ax.plot(np.cumsum(cf) / 1e6, label=name, lw=2)
    ax.axhline(0, color="#333", lw=.8)
    ax.set(xlabel="Project year", ylabel="Cumulative after-tax cash flow ($M)",
           title="Cumulative Cash Flow (note battery replacement dip at year 12)")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def sensitivity(cfg):
    """One-at-a-time NPV sensitivity for a fixed design (NPV in $M)."""
    base_cov, base = evaluate(cfg)
    base_npv = base["npv_usd"] / 1e6

    def with_overrides(**kw):
        a = copy.deepcopy(COST_ASSUMPTIONS); a.update(kw); return a

    def scaled_capex(f):
        return with_overrides(solar_capex_per_mw=COST_ASSUMPTIONS["solar_capex_per_mw"] * f,
                              wind_capex_per_mw=COST_ASSUMPTIONS["wind_capex_per_mw"] * f,
                              battery_capex_per_mwh=COST_ASSUMPTIONS["battery_capex_per_mwh"] * f)
    cases = {
        "Energy value $55 / $75": (evaluate(cfg, avoided=55)[1], evaluate(cfg, avoided=75)[1]),
        "CAPEX +20% / -20%": (evaluate(cfg, scaled_capex(1.2))[1], evaluate(cfg, scaled_capex(0.8))[1]),
        "Discount rate 10% / 6%": (evaluate(cfg, with_overrides(discount_rate=0.10))[1],
                                   evaluate(cfg, with_overrides(discount_rate=0.06))[1]),
        "Export price $20 / $50": (evaluate(cfg, with_overrides(export_price_per_mwh=20))[1],
                                   evaluate(cfg, with_overrides(export_price_per_mwh=50))[1]),
        "Tax rate 30% / 0%": (evaluate(cfg, with_overrides(tax_rate=0.30))[1],
                              evaluate(cfg, with_overrides(tax_rate=0.0))[1]),
    }
    return base_npv, {k: (v[0]["npv_usd"] / 1e6, v[1]["npv_usd"] / 1e6) for k, v in cases.items()}


def plot_sensitivity(base_npv, cases, path):
    names = list(cases)
    order = sorted(names, key=lambda n: abs(cases[n][1] - cases[n][0]))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, n in enumerate(order):
        lo, hi = cases[n]
        ax.barh(i, lo - base_npv, left=base_npv, color="#c0392b", alpha=.8)
        ax.barh(i, hi - base_npv, left=base_npv, color="#27ae60", alpha=.8)
    ax.axvline(base_npv, color="#333", lw=1)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.set_xlabel("After-tax NPV ($M)")
    ax.set_title(f"NPV Sensitivity (base = ${base_npv:.1f}M)  red = adverse, green = favourable")
    ax.grid(alpha=.3, axis="x"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 62)
    print("HYBRID RENEWABLE SYSTEM OPTIMIZATION (v2) - Zafarana, Egypt")
    print("=" * 62)

    # 1. Baseline
    data = generate_site_data()
    solar = solar_power_output(data["ghi_w_m2"], data["temp_c"], 10)
    wind = wind_farm_output(data["wind_speed_ms"], 10)
    base_cfg = {"solar_mw": 10, "wind_mw": 10, "battery_mwh": 20}
    base_cov, base_fin = evaluate(base_cfg)
    print(f"\n[1/4] Baseline 10/10/20: coverage {base_cov:.1%} | served-LCOE "
          f"${base_fin['served_lcoe_usd_mwh']:.1f} | NPV ${base_fin['npv_usd']/1e6:.1f}M "
          f"| IRR {base_fin['irr_pct']:.2f}%")

    # 2. Coverage sweep (warm-started)
    print("\n[2/4] Optimizing for each coverage target (takes a few minutes)...")
    sweep, start = [], (20, 15, 40)
    for c in COVERAGE_TARGETS:
        r = optimize_mix(demand_mw_flat=DEMAND_MW, avoided_cost=AVOIDED_COST,
                         min_coverage=c, starts=(start,))
        r["target"] = c
        sweep.append(r)
        start = (r["solar_mw"], r["wind_mw"], max(r["battery_mwh"], 10))
        print(f"  {c:.0%}: Solar {r['solar_mw']:.1f} MW | Wind {r['wind_mw']:.1f} MW | "
              f"Battery {r['battery_mwh']:.1f} MWh | served-LCOE ${r['served_lcoe_usd_mwh']:.1f} | "
              f"NPV ${r['npv_usd']/1e6:.1f}M | IRR {r['irr_pct']:.2f}% | bound hits: "
              f"{r['variables_on_upper_bound'] or 'none'}")

    viable = [r for r in sweep if r["npv_usd"] >= 0]
    recommended = max(viable, key=lambda r: r["target"]) if viable else sweep[0]
    print(f"\n  >> Highest coverage that still has NPV >= 0: {recommended['target']:.0%}")

    # 3. Sensitivity on recommended design
    print("\n[3/4] Sensitivity analysis on the recommended design...")
    rec_cfg = {k: recommended[k] for k in ("solar_mw", "wind_mw", "battery_mwh")}
    base_npv, cases = sensitivity(rec_cfg)
    for k, (lo, hi) in cases.items():
        print(f"  {k}: NPV ${lo:.1f}M / ${hi:.1f}M")

    # 4. Charts + JSON
    print("\n[4/4] Saving charts and results...")
    plot_generation_profile(data, solar, wind, os.path.join(OUTPUT_DIR, "generation_profile.png"))
    plot_duration_curve(solar + wind, DEMAND_MW, os.path.join(OUTPUT_DIR, "duration_curve.png"))
    tgt90 = sweep[-1]
    plot_config_comparison({"Baseline": base_cfg,
                            f"Optimized {recommended['target']:.0%}": rec_cfg,
                            f"Optimized {tgt90['target']:.0%}": {k: tgt90[k] for k in rec_cfg}},
                           os.path.join(OUTPUT_DIR, "optimization_comparison.png"))
    plot_coverage_tradeoff(sweep, os.path.join(OUTPUT_DIR, "coverage_tradeoff.png"))
    plot_cash_flows({"Baseline": base_fin["after_tax_cash_flows"],
                     f"Optimized {recommended['target']:.0%}": recommended["after_tax_cash_flows"],
                     f"Optimized {tgt90['target']:.0%}": tgt90["after_tax_cash_flows"]},
                    os.path.join(OUTPUT_DIR, "cash_flow.png"))
    plot_sensitivity(base_npv, cases, os.path.join(OUTPUT_DIR, "sensitivity.png"))

    clean = lambda r: {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in r.items() if k != "after_tax_cash_flows"}
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump({"baseline": {**base_cfg, "coverage": base_cov,
                                **{k: float(v) for k, v in base_fin.items()
                                   if k != "after_tax_cash_flows"}},
                   "sweep": [clean(r) for r in sweep],
                   "sensitivity_base_npv_musd": base_npv,
                   "sensitivity": cases}, f, indent=2, default=float)
    print(f"  Done. Files saved in {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()

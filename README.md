# Hybrid Renewable Energy System Optimization
### Solar + Wind + Battery Techno-Economic Analysis - Zafarana, Egypt

## 1. Question answered
**What is the least-cost solar / wind / battery mix to serve a flat 12 MW load, and how much does each extra % of renewable coverage cost?**

## 2. Method
| Step | Module | Approach |
|---|---|---|
| Resource data | `data_generator.py` | 8,760 hourly values of GHI, wind speed, temperature (synthetic, calibrated to Zafarana annual averages: GHI ~2,130 kWh/m2, wind ~8.5 m/s) |
| Solar | `solar_model.py` | GHI to AC power with NOCT temperature derating, inverter and system losses (CF ~20%) |
| Wind | `wind_model.py` | 2.5 MW turbine power curve (cut-in 3, rated 12, cut-out 25 m/s), wake loss 8%, availability 97% (CF ~32%) |
| Storage | `battery_model.py` | Hourly rule-based dispatch, 90% round-trip efficiency, SOC limits |
| Finance | `financial_model.py` | 25-year cash flow: CAPEX, fixed + variable O&M, 3% opex inflation, 2% tariff escalation, 22.5% tax with straight-line depreciation and loss carry-forward, battery replacement in year 12 |
| Optimization | `optimizer.py` | SciPy Nelder-Mead on the **net levelized cost of served energy** (battery included, export credits netted) subject to a minimum coverage target |

> **Data note:** synthetic data (no internet in the build environment). `data_generator.py` documents how to swap in the NASA POWER API.

## 3. Results (after-tax, nominal, 8% discount rate, energy value $65/MWh, export $35/MWh)

| Design | Solar MW | Wind MW | Battery MWh | Coverage | Net cost of served energy | NPV | IRR |
|---|---|---|---|---|---|---|---|
| Baseline (equal split) | 10 | 10 | 20 | 43.6% | $72.7/MWh | -$1.4M | 7.35% |
| Optimized, 60% target | 25.1 | 12.0 | 0 | 60% | $55.7/MWh | +$7.0M | 10.33% |
| Optimized, 70% target | 28.6 | 15.9 | 9.3 | 70% | $62.2/MWh | +$3.7M | 8.99% |
| **Optimized, 80% target** | 25.4 | 23.3 | 17.3 | 80% | $68.0/MWh | +$0.1M | 8.02% |
| Optimized, 90% target | 32.0 | 30.5 | 30.5 | 90% | $75.6/MWh | -$7.0M | 6.81% |

### Key findings
1. **Reliability is expensive and non-linear.** Going from 60% to 90% coverage raises the net cost of served energy from ~$56 to ~$76/MWh (+36%) and turns NPV from +$7.0M to -$7.0M.
2. **Break-even coverage is ~80%.** Above that, the cost of serving each extra MWh exceeds the $65/MWh it displaces.
3. **Wind and solar complement each other**, so the optimizer adds wind (not just batteries) as coverage rises: wind goes from 12 MW at 60% to 30.5 MW at 90%.
4. **No battery is economic below ~65% coverage** at these costs.
5. **Results are most sensitive to CAPEX, energy value and discount rate** (each swings NPV by roughly +/-$8-10M around the 80% design). See `outputs/sensitivity.png`.

## 4. Charts (`outputs/`)
- `generation_profile.png` - solar/wind complementarity over a summer week
- `duration_curve.png` - baseline generation duration curve vs. demand
- `optimization_comparison.png` - system sizes for baseline vs optimized designs
- `coverage_tradeoff.png` - cost of served energy and NPV vs coverage target
- `cash_flow.png` - cumulative after-tax cash flow (battery replacement visible in year 12)
- `sensitivity.png` - NPV sensitivity of the 80% design
- `results.json` - all numbers above

## 5. Run
```bash
pip install -r requirements.txt
cd src
py main.py        # (python main.py on macOS/Linux) ~4-5 minutes
```

## 6. Model history (what was corrected)
An earlier version omitted battery cost from the system LCOE and optimized plain LCOE over *all* generation, which rewards overbuilding (extra exported MWh dilute the cost). It also left battery replacement and taxes out of NPV/IRR. v2 fixes all four; the headline numbers changed materially (the earlier "90% coverage at $44.7/MWh" was an artifact).

## 7. Limitations
- Synthetic resource data and benchmark (not quoted) costs - see `COST_ASSUMPTIONS`.
- Flat 12 MW load; real industrial/grid load shapes would change the optimal battery size.
- Rule-based battery dispatch, not an optimal schedule.
- Nelder-Mead is a local optimizer; multiple starts reduce but do not eliminate local-optimum risk.
- Single-year resource data; no inter-annual variability, no financing structure (debt/equity), no grid-connection constraints.

## 8. Skills demonstrated
Python (NumPy, Pandas, SciPy, Matplotlib), physical modeling, discounted cash-flow analysis (LCOE, LCOS, NPV, IRR, tax), constrained optimization, sensitivity analysis, model validation and error-correction.

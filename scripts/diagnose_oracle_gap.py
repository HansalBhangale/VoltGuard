from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    df = pd.read_parquet(Path("data/processed/pq_benchmark_traces.parquet"))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["month"] = df["timestamp"].dt.month

    ctrls = ["oracle_socp", "xgb_indep_socp", "dfl_pq_socp"]
    piv = {c: df[df["controller"] == c].reset_index(drop=True) for c in ctrls}

    for m in [11, 12]:
        print(f"\n================ MONTH {m} PEAK AUTOPSY ================")
        for c in ctrls:
            sub = piv[c][piv[c]["month"] == m]
            pk_idx = sub["s_grid_kva"].idxmax()
            row = piv[c].loc[pk_idx]
            print(
                f"  {c:15s} | max S_grid={row['s_grid_kva']:5.1f} kVA at {row['timestamp']} "
                f"| actual_S={row['actual_s_kva']:5.1f} | SoC={row['soc_pct']:5.1f}% "
                f"| P_dis={row['p_discharge_kw']:5.1f} kW | Q_inv={row['q_inv_kvar']:5.1f} kVAr"
            )

        # Show 2.5-hour window leading up to xgb_indep_socp's worst spike
        xgb_m = piv["xgb_indep_socp"][piv["xgb_indep_socp"]["month"] == m]
        pk = int(xgb_m["s_grid_kva"].idxmax())
        lo, hi = max(0, pk - 8), min(len(piv["oracle_socp"]) - 1, pk + 2)

        rows = []
        for idx in range(lo, hi + 1):
            o = piv["oracle_socp"].loc[idx]
            x = piv["xgb_indep_socp"].loc[idx]
            d = piv["dfl_pq_socp"].loc[idx]
            rows.append({
                "time": str(o["timestamp"])[5:16],
                "ToU": round(float(o["tou_price"]), 2),
                "act_S": round(float(o["actual_s_kva"]), 1),
                "ora_S": round(float(o["s_grid_kva"]), 1),
                "ora_SoC": round(float(o["soc_pct"]), 1),
                "xgb_S": round(float(x["s_grid_kva"]), 1),
                "xgb_SoC": round(float(x["soc_pct"]), 1),
                "dfl_S": round(float(d["s_grid_kva"]), 1),
                "dfl_SoC": round(float(d["soc_pct"]), 1),
            })
        print("\n  Window around XGB monthly peak:")
        print(pd.DataFrame(rows).to_string(index=False))

    # Check how often controllers run out of SoC (<= 11%) during high load (actual_S > 435 kVA)
    print("\n================ SoC STARVATION DURING SURGES (actual_S > 435 kVA) ================")
    for c in ctrls:
        sub = piv[c]
        surges = sub[sub["actual_s_kva"] > 435.0]
        empty = surges[surges["soc_pct"] <= 11.0]
        print(
            f"  {c:15s} | surge steps={len(surges):3d} | empty-tank (SoC<=11%) steps={len(empty):3d} "
            f"| mean SoC entering surges={surges['soc_pct'].mean():.1f}%"
        )


if __name__ == "__main__":
    main()
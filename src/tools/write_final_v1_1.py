"""Builds results/FINAL_RESULTS_v1_1.md tables from the saved result files (no recomputation of forecasts).

Regenerate from the project root:  py -m src.tools.write_final_v1_1   (text: src/tools/final_v1_1_template.md)
"""
import pandas as pd
R = "results/"; K = "ens42-43-44"; DM = "res_ws_dm-pressure-temperature-humidity"
L, C = f"lstm_{DM}", f"cnn_{DM}"; B = f"blend_{C}__{L}"
NAMES = {L: "LSTM", C: "CNN", B: "50/50 blend"}
def nm(v):
    s = v.endswith("+shrink"); base = v[:-7] if s else v
    return NAMES.get(base, v) + (" +shrink" if s else "")
def md(df, fl=3):
    cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((f"{x:.{fl}f}" if isinstance(x, float) else str(x)) for x in r) + " |")
    return "\n".join(out)
S = pd.read_csv(R + "summary_table.csv")
S["model"] = [("**" + nm(v) + "** (headline)" if v == L + "+shrink" else nm(v)) if not v.startswith("baseline") else v for v in S.variant]
def group_table(g):
    d = S[S.group == g].copy()
    mae = dict(zip(d.variant, d.mae))
    d["skill vs yesterday"] = 1 - d.mae / mae["baseline: same_hour_yesterday"]
    d["skill vs ridge"] = 1 - d.mae / mae["baseline: ridge"]
    d = d.rename(columns={"mae": "MAE", "rmse": "RMSE", "skill_vs_persistence": "skill vs persistence",
                          "cov80_raw": "80% cov raw", "cov80_cal": "80% cov calibrated", "width_raw": "width raw"})
    return md(d[["model", "MAE", "RMSE", "skill vs persistence", "skill vs yesterday", "skill vs ridge",
                 "80% cov raw", "width raw", "80% cov calibrated"]]).replace("nan", "–")
def lead_table():
    rows = []
    for v in (L, C, B):
        for s in ("_shrink", ""):
            d = pd.read_csv(f"{R}lead_mae_{v}_{K}{s}.csv"); d = d[d.group == "heldout"]
            m = d[d.forecaster == "model (q50)"].iloc[0]
            rows.append({"forecaster": nm(v + ("+shrink" if s else "")), "MAE h1-12": m.mae_h1_12, "MAE h13-24": m.mae_h13_24, "MAE all": m.mae_all})
    for _, m in d[d.forecaster != "model (q50)"].iterrows():
        rows.append({"forecaster": "baseline: " + m.forecaster, "MAE h1-12": m.mae_h1_12, "MAE h13-24": m.mae_h13_24, "MAE all": m.mae_all})
    return md(pd.DataFrame(rows))
def city_table(group):
    rows = []
    for v in (L, C, B):
        for s in ("_shrink", ""):
            d = pd.read_csv(f"{R}per_city_{v}_{K}{s}.csv"); d = d[d.group == group]
            for _, r in d.iterrows():
                rows.append({"model": nm(v + ("+shrink" if s else "")), "city": r.city, "windows": r.n_windows, "MAE": r.mae_model,
                             "bias (pred-truth)": r.bias_model, "MAE persistence": r.mae_persistence, "skill": r.skill_vs_persistence})
    return md(pd.DataFrame(rows).sort_values(["city"], kind="stable"))
def onset_table():
    rows = []
    for v in (L, C, B):
        for s in ("_shrink", ""):
            d = pd.read_csv(f"{R}event_metrics_{v}_{K}{s}.csv"); d = d[d.group == "heldout"]
            for _, r in d.iterrows():
                if r.rule.startswith("baseline") and (v != L or s != "_shrink"):
                    continue
                lab = r.rule if r.rule.startswith("baseline") else nm(v + ("+shrink" if s else "")) + ", " + r.rule.split(":")[0].replace("model ", "")
                rows.append({"threshold": f"{r.threshold_ug:g}", "rule": lab, "events": r.events, "warnings": r.warnings,
                             "recall": r.recall, "precision": r.precision, "F1": r.f1})
    return md(pd.DataFrame(rows).sort_values("threshold", kind="stable")).replace("nan", "–")
def boot_table():
    d = pd.read_csv(R + "bootstrap_ci_v1_1.csv")
    d["interval (ug/m3)"] = [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(d.ci_low, d.ci_high)]
    d["difference %"] = [f"{x:+.1f}% [{a:+.1f}, {b:+.1f}]" for x, a, b in zip(d.rel_diff_pct, d.ci_low_pct, d.ci_high_pct)]
    d["diff"] = [f"{x:+.3f}" for x in d.mean_diff]
    d["model"] = [m.replace(" (headline)", "") + (" **(headline)**" if m.startswith("LSTM") and "shrink" in m else "") for m in d.model]
    return md(d[["model", "group", "city", "n_days", "mae_model", "mae_persistence", "diff", "interval (ug/m3)", "difference %"]]
              .rename(columns={"n_days": "days", "mae_model": "MAE model", "mae_persistence": "MAE persistence"}))
def seed_table(group):
    rows = []
    for v, f in ((L, f"ensemble_{L}_{K}_same_test-heldout.csv"), (C, f"ensemble_{C}_{K}_same_test-heldout.csv"),
                 (B, f"ensemble_{B}_{K}_{group}.csv")):
        if group == "valcity":
            f = f"ensemble_{v}_{K}_valcity.csv"
        d = pd.read_csv(R + f); d = d[d.group == group]
        r = dict(zip(d.member, d.mae))
        rows.append({"model": NAMES[v], "seed 42": r["seed 42"], "seed 43": r["seed 43"], "seed 44": r["seed 44"],
                     "range": max(r["seed 42"], r["seed 43"], r["seed 44"]) - min(r["seed 42"], r["seed 43"], r["seed 44"]),
                     "mean of seeds": r["mean of single seeds"], "3-seed ensemble": r["ENSEMBLE"]})
    return md(pd.DataFrame(rows))
def v1_table():
    a = pd.read_csv("archive_v1_0/results/summary_table.csv")
    a = a[(a.group == "heldout") & (a.variant.isin([L, C, "baseline: persistence", "baseline: ridge"])) & (a.members.str.contains("ensemble|-"))]
    rows = []
    for _, r in a.iterrows():
        rows.append({"release": "v1.0", "test cities": "canberra, fairbanks", "model": nm(r.variant) if not r.variant.startswith("baseline") else r.variant,
                     "MAE": r.mae, "RMSE": r.rmse, "skill vs persistence": r.skill_vs_persistence, "80% cov raw": r.cov80_raw})
    d = S[(S.group == "heldout") & S.variant.isin([L + "+shrink", L, C, "baseline: persistence", "baseline: ridge"])]
    for _, r in d.iterrows():
        rows.append({"release": "v1.1", "test cities": "almaty, chicago, houston", "model": r.model.replace("**", ""),
                     "MAE": r.mae, "RMSE": r.rmse, "skill vs persistence": r.skill_vs_persistence, "80% cov raw": r.cov80_raw})
    return md(pd.DataFrame(rows)).replace("nan", "–")
T = {"val": group_table("valcity"), "test": group_table("heldout"), "same": group_table("same_test"), "lead": lead_table(),
     "city_test": city_table("heldout"), "onset": onset_table(), "boot": boot_table(), "seed_test": seed_table("heldout"),
     "seed_val": seed_table("valcity"), "v1": v1_table()}
tpl = open(__file__.replace("write_final_v1_1.py", "final_v1_1_template.md"), encoding="utf-8").read()
for k, v in T.items():
    tpl = tpl.replace("{{" + k + "}}", v)
assert "{{" not in tpl
open(R + "FINAL_RESULTS_v1_1.md", "w", encoding="utf-8").write(tpl)
print("written", len(tpl), "chars")

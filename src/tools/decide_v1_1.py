"""Writes results/headline_decision_v1_1.txt from validation-city numbers only (never opens heldout).

Regenerate from the project root:  py -m src.tools.decide_v1_1   (the written timestamp and commit id will differ)
"""
import datetime as dt, json, subprocess
import numpy as np
from src import posthoc
from src.posthoc import get_predictions, load_group, mae, baseline_predictions, blend_name
from src.shrink import load_shrink, apply_shrink
from src.calibrate import load_calibration, apply_calibration
from src.posthoc import coverage_width
_orig = posthoc.load_group
def guarded(g):
    assert g != "heldout", "heldout must not be opened"
    return _orig(g)
posthoc.load_group = guarded

S = [42, 43, 44]; DM = "res_ws_dm-pressure-temperature-humidity"
V = {"cnn": {"baseline": f"cnn_{DM}", "tuned": f"cnn_{DM}_do0.3", "tuned_label": "--dropout 0.3"},
     "lstm": {"baseline": f"lstm_{DM}", "tuned": f"lstm_{DM}_fl1.5", "tuned_label": "--scale-floor 1.5"}}
vc = guarded("valcity"); y = vc["y_ug"]
P = lambda n: get_predictions(n, S, groups=["valcity"], verbose=False)["groups"]["valcity"]
m50 = lambda n: mae(y, P(n)["q"][..., 1])
seedm = lambda n: [mae(y, P(n)["q_seeds"][i][..., 1]) for i in range(3)]
pers = mae(y, baseline_predictions("valcity")["persistence"])
L = []; w = L.append
w("v1.1 HEADLINE DECISION (validation cities only)")
w(f"written {dt.datetime.now():%Y-%m-%d %H:%M} on branch v1.1, code commit {subprocess.check_output(['git','rev-parse','--short','HEAD'],text=True).strip()}")
w("rules: docs/V1_1_PROTOCOL.md (2% rule; change log 2026-11-15 amendments (a) and (b)), committed before any test-city result")
w(f"validation cities: {sorted(set(vc['city'].tolist()))}, {len(y)} windows; metric = MAE of q50 over 24 lead hours, pooled (ug/m3)")
w("NO test-city (heldout) number was computed when this file was written (heldout file never opened).")
w("")
w(f"persistence (forecast = last observed value), validation MAE: {pers:.4f}")
w("")
w("STEP 8, amendment (b): tuned configuration only if its 3-seed ensemble beats the retrained baseline ensemble by >= 2%")
final = {}
for a, v in V.items():
    mb, mt = m50(v["baseline"]), m50(v["tuned"])
    g = 1 - mt / mb
    final[a] = v["tuned"] if g >= 0.02 else v["baseline"]
    w(f"  {a}: baseline ensemble {mb:.4f} (seeds {', '.join(f'{x:.4f}' for x in seedm(v['baseline']))})")
    w(f"  {a}: tuned ({v['tuned_label']}) ensemble {mt:.4f} (seeds {', '.join(f'{x:.4f}' for x in seedm(v['tuned']))})")
    w(f"  {a}: gain {100*g:.2f}% -> {'TUNED' if g >= 0.02 else 'BASELINE'} configuration ({final[a]})")
w("")
w("STEP 9a, headline candidates: better single architecture vs the fixed 50/50 blend of the two FINAL ensembles")
b = blend_name(final["cnn"], final["lstm"])
mc, ml, mbl = m50(final["cnn"]), m50(final["lstm"]), m50(b)
best_a = "lstm" if ml <= mc else "cnn"; mbest = min(mc, ml)
gb = 1 - mbl / mbest
w(f"  final cnn ensemble {mc:.4f} | final lstm ensemble {ml:.4f} -> better single architecture: {best_a}")
w(f"  blend ({b}) {mbl:.4f} (per-seed blends {', '.join(f'{x:.4f}' for x in seedm(b))})")
w(f"  blend gain vs {best_a}: {100*gb:.2f}% (needs >= 2%) -> headline = {'BLEND' if gb >= 0.02 else best_a.upper() + ' ensemble'}")
head = b if gb >= 0.02 else final[best_a]
w("  note: amendment (a) names the 'chosen' CNN/LSTM ensembles; step 8 made the baseline configurations the chosen")
w("  (final) ones for both architectures, so the blend is of the two final baseline ensembles.")
w("")
w("STEP 9b, shrinkage toward persistence (weights fitted on the validation cities, src/shrink.py): use only if >= 2% better")
q = P(head)["q"]; sh = load_shrink(head)
assert sorted(sh["seeds"]) == S and sh["fitted_on"] == "valcity"
ms = mae(y, apply_shrink(q, vc["last_pm"], sh)[..., 1]); gs = 1 - ms / m50(head)
use_shrink = gs >= 0.02
w(f"  headline plain {m50(head):.4f} -> +shrink {ms:.4f}: gain {100*gs:.2f}% -> shrinkage {'USED' if use_shrink else 'NOT used'}")
w(f"  weights w_h, hours 1..24: {' '.join(f'{x:.2f}' for x in sh['weights'])}")
w("  caveat: this validation gain is IN-SAMPLE (the 24 weights were fitted on these same windows); the test cities are the fair check.")
for n in (final["cnn"], final["lstm"], b):
    if n != head:
        s2 = load_shrink(n); mm = m50(n); mx = mae(y, apply_shrink(P(n)["q"], vc["last_pm"], s2)[..., 1])
        w(f"  (for reference) {n}: plain {mm:.4f} -> +shrink {mx:.4f} ({100*(1-mx/mm):.2f}%)")
w("")
w("STEP 9c, interval calibration (CQR, src/calibrate.py), fitted on the validation cities only")
cal = load_calibration(head)
cr = coverage_width(y, q[..., 0], q[..., 2]); cc = apply_calibration(q, cal); cca = coverage_width(y, cc[..., 0], cc[..., 2])
w(f"  headline 80% interval on validation: raw coverage {cr[0]:.3f} (width {cr[1]:.2f}) -> calibrated {cca[0]:.3f} (width {cca[1]:.2f}, in-sample by construction)")
w("  calibration offsets were fitted WITHOUT shrinkage. Display rule, fixed by the protocol (line 32) before any test")
w("  result: the dashboard uses the RAW band unless calibration improves 80% coverage on the test cities; that test")
w("  coverage is only reported and is never used to choose a model.")
w("")
w("DECISION")
w(f"  headline model: {head}  (3-seed ensemble, seeds 42 43 44){' + shrinkage toward persistence' if use_shrink else ''}")
w(f"  other final architecture: {final['cnn'] if head == final['lstm'] else final['lstm']}")
w(f"  blend (reported, not headline): {b}")
w("  The final configurations equal the retrained baselines, so 'final' and 'baseline' rows are the same models.")
w("  All of these are scored once on the test cities (almaty, chicago, houston), with and without shrinkage, raw and")
w("  calibrated intervals. Nothing is changed after seeing the test numbers.")
open("results/headline_decision_v1_1.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

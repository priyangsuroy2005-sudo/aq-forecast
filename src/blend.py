"""v1.1: fixed 50/50 blend of two seed ensembles (post-hoc, no training, no fitted weights).

Why (docs/V1_1_PROTOCOL.md, change log 2026-11-15): the CNN and the LSTM make partly different errors, so averaging
their forecasts can cancel some of them, and a blend needs no extra training. The weights are FIXED at 0.5 / 0.5 so
nothing is fitted on any data: the blend cannot over-fit the validation cities.

Method, for every window, lead hour and quantile (q10, q50, q90):
    blend = 0.5 * ensemble_A + 0.5 * ensemble_B,   then the three quantiles are re-sorted (q10 <= q50 <= q90).
ensemble_A / _B are the saved 3-seed ensemble forecasts of src.ensemble (results/predictions/). Each blend "member"
(used only to show the per-seed spread) is the blend of the two members with the same seed.

The blend is the variant  blend_<A>__<B>  (src.posthoc.blend_name). Every post-hoc tool accepts it like any other
ensemble: src.calibrate / src.shrink / src.event_metrics (--model blend --variant blend_<A>__<B>),
src.compare_variants and src.bootstrap_ci (--variants blend_<A>__<B>).

Test-city safety: --groups defaults to valcity, and validation and held-out groups can NOT be requested in the same
run, so producing validation output never opens the held-out windows.

Usage:  py -m src.blend --a cnn_res_ws_dm-pressure-temperature-humidity_do0.3 \
                        --b lstm_res_ws_dm-pressure-temperature-humidity_fl1.5 --seeds 42 43 44  [--groups valcity]
Saves   results/predictions/blend_<A>__<B>_ens42-43-44_<group>.npz   (same format as src.ensemble)
        results/ensemble_blend_<A>__<B>_ens42-43-44_<groups>.csv     (same table as src.ensemble)
"""
import argparse

from src.ensemble import check_groups, report
from src.posthoc import blend_name, get_predictions

VALIDATION_GROUPS = ("same_test", "valcity")


def safe_groups(groups):
    """Canonical groups; refuses mixing the held-out group with validation groups in one run."""
    groups = check_groups(groups)
    if "heldout" in groups and len(groups) > 1:
        raise SystemExit("blend.py: the held-out group must be requested ON ITS OWN (--groups heldout), never in the "
                         "same run as validation output.")
    return groups


def build(a, b, seeds, groups=("valcity",), noise=0.0, verbose=True):
    """Prediction dict of the 50/50 blend of variants a and b for `groups` (computed from their ensembles)."""
    groups = safe_groups(groups)
    return get_predictions(blend_name(a, b), seeds, noise=noise, groups=groups, verbose=verbose)


def main(argv=None):
    """Build, save and report the blend for the requested groups."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first variant (e.g. the chosen CNN), checkpoint name without seed")
    ap.add_argument("--b", required=True, help="second variant (e.g. the chosen LSTM)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--groups", nargs="+", default=["valcity"],
                    help="default valcity; heldout only on its own, after the headline decision is committed")
    ap.add_argument("--future-eval-noise", type=float, default=0.0)
    args = ap.parse_args(argv)
    groups = safe_groups(args.groups)
    P = build(args.a, args.b, args.seeds, groups, args.future_eval_noise)
    print(f"blend of {P['blend_of'][0]}  and  {P['blend_of'][1]}  (weights 0.5 / 0.5, fixed)")
    report(P, groups)


if __name__ == "__main__":
    main()

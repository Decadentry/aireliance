"""Command-line interface: ``aireliance <command> ...``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

import pandas as pd

from . import design
from .implied import implied_following
from .metrics import identity_check, reliance_summary
from .simulate import TrialDesign, power


def _prob(x: str) -> float:
    v = float(x)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return v


def _posint(x: str) -> int:
    v = int(x)
    if v < 2:
        raise argparse.ArgumentTypeError("must be an integer >= 2")
    return v


def _pos(x: str) -> float:
    v = float(x)
    if not (math.isfinite(v) and v > 0):
        raise argparse.ArgumentTypeError("must be > 0")
    return v


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if hasattr(obj, "item"):
        return _clean(obj.item())
    return obj


def _print(obj: object) -> None:
    print(json.dumps(_clean(obj), indent=2, allow_nan=False))


def cmd_score(a: argparse.Namespace) -> int:
    df = pd.read_csv(a.csv)
    need = {a.human, a.ai, a.truth}
    missing = need - set(df.columns)
    if missing:
        print(f"error: missing columns: {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    groups = [a.by] if a.by else []
    if a.by and a.by not in df.columns:
        print(f"error: missing column: {a.by}", file=sys.stderr)
        return 2
    if a.by and df[a.by].isna().any():
        print(f"error: column {a.by} has missing group ids", file=sys.stderr)
        return 2
    rows = []
    for key, g in (df.groupby(groups) if groups else [("all", df)]):
        s = reliance_summary(g[a.human].to_numpy(), g[a.ai].to_numpy(), g[a.truth].to_numpy())
        rows.append({"group": key if not isinstance(key, tuple) else key[0], **s.as_dict(), **identity_check(s)})
    _print(rows)
    return 0


def cmd_implied(a: argparse.Namespace) -> int:
    _print(implied_following(a.agreement, a.accuracy, a.ai_accuracy))
    return 0


def cmd_samplesize(a: argparse.Namespace) -> int:
    if a.alpha > 0.5:
        print("error: alpha must be <= 0.5", file=sys.stderr)
        return 2
    out = {
        "d": a.d,
        "n_per_group_normal": design.n_per_group_normal(a.d, a.alpha, a.power),
        "n_per_group_t": design.n_per_group_t(a.d, a.alpha, a.power),
    }
    if a.pilot_n:
        out["d_95ci_from_pilot"] = list(design.d_confidence_interval(a.d, a.pilot_n, a.pilot_n))
        out["assurance_at_t_n"] = design.assurance(a.d, a.pilot_n, a.pilot_n, math.ceil(out["n_per_group_t"]), a.alpha)
    _print(out)
    return 0


def cmd_simulate(a: argparse.Namespace) -> int:
    dsg = TrialDesign(n_per_arm=a.readers, n_cases=a.cases, ai_accuracy=a.ai_accuracy, r_correct=a.r_correct,
                      r_wrong=a.r_wrong, r_correct_2=a.r_correct_2, r_wrong_2=a.r_wrong_2,
                      sd_reader=a.sd_reader, rho=a.rho, sd_case=a.sd_case)
    try:
        dsg.validate()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.reps < 1:
        print("error: --reps must be >= 1", file=sys.stderr)
        return 2
    _print(power(dsg, reps=a.reps, seed=a.seed))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aireliance", description="Reliance metrics and planning for human-AI reader studies (research use only).")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="reliance metrics from a CSV of reads (0/1 columns)")
    s.add_argument("csv")
    s.add_argument("--human", default="human")
    s.add_argument("--ai", default="ai")
    s.add_argument("--truth", default="truth")
    s.add_argument("--by", default=None, help="group column, e.g. reader id")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("implied", help="following rates implied by agreement, accuracy and AI accuracy")
    s.add_argument("--agreement", type=_prob, required=True)
    s.add_argument("--accuracy", type=_prob, required=True)
    s.add_argument("--ai-accuracy", type=_prob, required=True)
    s.set_defaults(func=cmd_implied)

    s = sub.add_parser("samplesize", help="two-arm sample size from a standardised effect")
    s.add_argument("--d", type=_pos, required=True)
    s.add_argument("--alpha", type=_prob, default=0.05)
    s.add_argument("--power", type=_prob, default=0.80)
    s.add_argument("--pilot-n", type=_posint, default=None, help="pilot size per arm (adds CI and assurance)")
    s.set_defaults(func=cmd_samplesize)

    s = sub.add_parser("simulate", help="Monte Carlo power of a two-arm reader trial")
    s.add_argument("--readers", type=_posint, default=31)
    s.add_argument("--cases", type=_posint, default=292)
    s.add_argument("--ai-accuracy", type=_prob, default=0.78)
    s.add_argument("--r-correct", type=_prob, default=0.78)
    s.add_argument("--r-wrong", type=_prob, default=0.68)
    s.add_argument("--r-correct-2", type=_prob, default=None, help="following rate when AI correct, second arm")
    s.add_argument("--r-wrong-2", type=_prob, default=None, help="following rate when AI wrong, second arm")
    s.add_argument("--sd-reader", type=float, default=0.5)
    s.add_argument("--rho", type=float, default=0.5)
    s.add_argument("--sd-case", type=float, default=1.0)
    s.add_argument("--reps", type=int, default=500)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_simulate)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

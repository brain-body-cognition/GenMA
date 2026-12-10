"""Translate incomplete test reports into explicit intervals on the signed t scale."""
from __future__ import annotations
import re
import numpy as np
from scipy.stats import t as student_t

def censored_intervals(report: str, df: float, *, sidedness: str | None = None,
                       direction: int | None = None, alpha: float | None = None,
                       test: str = "t") -> tuple[tuple[float, float], ...]:
    """Parse p inequalities, 1-df F inequalities and ns, with explicit assumptions.

    direction is the observed sign (+1 or -1), not a hypothesised direction.
    sidedness is 'two-sided', 'greater', or 'less'. An observed direction is
    optional for an unsigned two-sided report. Exact p-values are not censored.
    """
    if not np.isfinite(df) or df <= 0:
        raise ValueError("df must be positive")
    if direction not in (None, -1, 1):
        raise ValueError("direction must be ±1 or None")
    if sidedness not in (None, "two-sided", "greater", "less"):
        raise ValueError("unknown sidedness")
    s = report.strip().lower().replace("≤", "<=").replace("≥", ">=").replace("−", "-")
    if s in ("ns", "n.s.", "not significant", "nonsignificant"):
        if alpha is None:
            raise ValueError("ns requires the known significance threshold")
        s = f"p >= {alpha}"
    m = re.fullmatch(r"(p|f|t)\s*(<=|>=|<|>)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)", s)
    if not m:
        raise ValueError(f"Unsupported censored report: {report!r}")
    stat, op, val = m.groups(); x = float(val)
    less = op.startswith("<")
    if stat == "p":
        if not 0 < x < 1:
            raise ValueError("p threshold must be between 0 and 1")
        if test not in ("t", "f"):
            raise ValueError("only t and one-df F tests can be mapped")
        if sidedness is None:
            if test == "f":
                sidedness = "two-sided"
            else:
                raise ValueError("p censoring requires known sidedness")
        if test == "f" and sidedness != "two-sided":
            raise ValueError("one-df F p-value is two-sided on signed t")
        if sidedness == "two-sided":
            c = float(student_t.isf(x / 2, df))
            intervals = ((-np.inf, -c), (c, np.inf)) if less else ((-c, c),)
        else:
            c = float(student_t.isf(x, df))
            if sidedness == "greater":
                intervals = ((c, np.inf),) if less else ((-np.inf, c),)
            else:
                intervals = ((-np.inf, -c),) if less else ((-c, np.inf),)
    elif stat == "f":
        if x <= 0:
            raise ValueError("F threshold must be positive")
        c = np.sqrt(x)
        intervals = ((-c, c),) if less else ((-np.inf, -c), (c, np.inf))
    else:
        intervals = ((-np.inf, x),) if less else ((x, np.inf),)
    if direction is not None:
        intervals = tuple((max(a, 0) if direction == 1 else a,
                           min(b, 0) if direction == -1 else b) for a, b in intervals)
    intervals = tuple((float(a), float(b)) for a, b in intervals if a < b)
    if not intervals:
        raise ValueError("report and observed direction are inconsistent")
    return intervals

def validate_intervals(intervals):
    pairs = sorted((float(a), float(b)) for a, b in intervals)
    if not pairs or any(np.isnan(a) or np.isnan(b) or a >= b for a, b in pairs):
        raise ValueError("t_intervals must be nonempty ordered intervals (lower < upper)")
    if any(a < prev_b for (_, prev_b), (a, _) in zip(pairs, pairs[1:])):
        raise ValueError("t_intervals overlap")
    return tuple(pairs)

def publication_bins(df: float, spec: dict | None, direction: float = 1) -> tuple[tuple[float, float, int], ...]:
    """Disjoint signed t intervals and corresponding publication weight indices."""
    if spec is None:
        return ((-np.inf, np.inf, 0),)
    if direction not in (-1, 1):
        raise ValueError("selection direction must be ±1")
    steps = spec["steps"]
    if spec["kind"] == "one":
        cut = student_t.isf(steps, df)
        bounds = [np.inf, *cut, -np.inf]
        bins = [(bounds[i+1], bounds[i], i) for i in range(len(bounds)-1)]
        return tuple((float(a), float(b), i) if direction == 1 else (-float(b), -float(a), i)
                     for a, b, i in bins)
    cut = student_t.isf(np.asarray(steps) / 2, df)
    bounds = [np.inf, *cut, 0.]
    bins = [(bounds[i+1], bounds[i], i) for i in range(len(bounds)-1)]
    return tuple((float(a), float(b), i) for a, b, i in bins) + tuple(
        (-float(b), -float(a), i) for a, b, i in bins)

def reporting_bins(df: float, *, significant=None, nonsignificant=None,
                   alpha=None, sidedness=None):
    """Known P(observed reporting form | latent test), distinct from publication.

    These are optional probabilities from a stipulated reporting design or
    sensitivity analysis, not values inferred from observed reports.
    """
    if significant is None and nonsignificant is None:
        return ((-np.inf,np.inf,1.),)
    if significant is None or nonsignificant is None or alpha is None or sidedness is None:
        raise ValueError("reporting probabilities require both probabilities, alpha and sidedness")
    if not (0 < significant <= 1 and 0 < nonsignificant <= 1 and 0 < alpha < 1):
        raise ValueError("reporting probabilities and alpha must be in (0,1]")
    if sidedness == "two-sided":
        c=student_t.isf(alpha/2,df)
        return ((-np.inf,-c,float(significant)),(-c,c,float(nonsignificant)),(c,np.inf,float(significant)))
    c=student_t.isf(alpha,df)
    if sidedness=="greater":
        return ((-np.inf,c,float(nonsignificant)),(c,np.inf,float(significant)))
    if sidedness=="less":
        return ((-np.inf,-c,float(significant)),(-c,np.inf,float(nonsignificant)))
    raise ValueError("unknown reporting sidedness")

def exact_reporting_logprob(block):
    return float(sum(np.log(next(q for lo,hi,q in bins if lo <= v <= hi))
                     for v,bins in zip(block["t"],block["report_bins"])))

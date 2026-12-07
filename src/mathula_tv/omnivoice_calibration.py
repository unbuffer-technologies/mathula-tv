"""The free OmniVoice length estimate, corrected by what the voice really gave.

``omnivoice_duration`` is OmniVoice's own rule (text weight at the pace of the reference clip) and reads long: on 2,855 estimate/measurement pairs from every era of the ledger the same straight line
fits each stretch of 250 pairs (measured = 0.93-1.00 x estimate, -0.1 to -0.8 s), the slope close to 1 and a fixed offset of about half a second that the formula does not take off (the audio is trimmed at both
ends; every join and every unit edge is a little shorter than the formula counts).  On the 79 pairs of job 498abe36 the raw median error was 20% (62% on units under 3 s, 7% on units over 10 s);
the line cut it to 3% (cross-validated).  So the estimate is corrected by a line fitted on the pairs the workbench has recorded, and the error band is read from what is left after the correction.

* The ledger (``omnivoice_estimates.jsonl``) keeps the RAW estimate beside the measurement ({estimated_ms, measured_ms, job, ...}); the correction is applied when an estimate is read, so a better fit
  improves every pair already recorded.
* The line is a Theil-Sen fit (median of pairwise slopes: a few wild pairs, a take with a stall or a unit measured under another reference, cannot bend it), over the latest WINDOW pairs, pulled toward the
  PRIOR by SHRINK_K pairs' worth.  When the job at hand has JOB_MIN pairs of its own, a fit on those alone is used, pulled toward the ledger's by JOB_SHRINK_K: this job's reference clip and its pace decide
  the rest, and a line from its own measurements follows them.
* The band is the p90 of what is left: in seconds for a unit under SHORT_S (an error of half a second is 50% of a one-second unit and nothing of a minute-long one), in percent above it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

PRIOR_SLOPE = 0.99            # the median of the Theil-Sen fits of 12 stretches of 250 pairs of the ledger (0.93-1.00), 2026-12-05
PRIOR_OFFSET_S = -0.45        # and of their offsets (-0.1 to -0.8 s)
SLOPE_BOUNDS = (0.85, 1.10)
OFFSET_BOUNDS = (-1.2, 0.4)
WINDOW = 300                  # the latest pairs the line and the band are read from: the estimator and the reference clips change
SHRINK_K = 30                 # the ledger's line counts n of n + SHRINK_K against the prior
JOB_MIN = 12                  # pairs of one job before its own line is used
JOB_SHRINK_K = 15
MIN_SPREAD_S = 0.5            # two pairs closer than this in the estimate say nothing about the slope
SHORT_S = 5.0                 # a unit measured shorter than this has its band in seconds
BAND_MIN_PAIRS = 8
BAND_SHORT_PRIOR_S = 0.5
BAND_LONG_PRIOR_PCT = 10.0
BAND_SHORT_FLOOR_S = 0.15
BAND_LONG_FLOOR_PCT = 3.0


@dataclass(frozen=True)
class Calibration:
    slope: float
    offset_s: float
    pairs: int
    basis: str                # "prior", "ledger" or "job"

    def seconds(self, raw_s: float) -> float:
        return max(0.1, self.slope * raw_s + self.offset_s)

    def ms(self, raw_ms: int | float) -> int:
        return int(round(self.seconds(raw_ms / 1000.0) * 1000))

    def describe(self) -> dict[str, Any]:
        return {"slope": round(self.slope, 3), "offset_s": round(self.offset_s, 2), "pairs": self.pairs, "basis": self.basis}


IDENTITY = Calibration(1.0, 0.0, 0, "prior")


def read_pairs(path: Path | str, limit: int | None = None) -> list[dict[str, Any]]:
    """The recorded pairs ({estimated_ms (raw), measured_ms, job?, ...}), the latest ``limit`` of them; none when there is no ledger."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    pairs: list[dict[str, Any]] = []
    for line in lines[-limit:] if limit else lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("measured_ms") and row.get("estimated_ms"):
            pairs.append(row)
    return pairs


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0


def theil_sen(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    """(slope, offset) as the median of the pairwise slopes and the median offset under that slope; None when the points do not spread."""
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if abs(xs[j] - xs[i]) >= MIN_SPREAD_S]
    if len(slopes) < 3:
        return None
    slope = _median(slopes)
    return slope, _median([y - slope * x for x, y in zip(xs, ys)])


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return min(bounds[1], max(bounds[0], value))


def _line(pairs: Sequence[dict[str, Any]]) -> tuple[float, float] | None:
    return theil_sen([p["estimated_ms"] / 1000.0 for p in pairs], [p["measured_ms"] / 1000.0 for p in pairs])


def _pulled(found: tuple[float, float] | None, toward: tuple[float, float], n: int, k: int) -> tuple[float, float]:
    if not found:
        return toward
    weight = n / (n + k)
    return (_clamp(weight * found[0] + (1 - weight) * toward[0], SLOPE_BOUNDS), _clamp(weight * found[1] + (1 - weight) * toward[1], OFFSET_BOUNDS))


def fit(pairs: Sequence[dict[str, Any]], job: str | None = None) -> Calibration:
    """The correction for a job's estimates: its own line when it has JOB_MIN pairs, else the ledger's latest WINDOW pairs, else the prior."""
    recent = list(pairs)[-WINDOW:]
    ledger = _pulled(_line(recent) if len(recent) >= 5 else None, (PRIOR_SLOPE, PRIOR_OFFSET_S), len(recent), SHRINK_K)
    basis, pair_count = ("ledger" if len(recent) >= 5 else "prior"), len(recent)
    mine = [p for p in recent if job and p.get("job") == job]
    if len(mine) >= JOB_MIN:
        line = _pulled(_line(mine), ledger, len(mine), JOB_SHRINK_K)
        return Calibration(line[0], line[1], len(mine), "job")
    return Calibration(ledger[0], ledger[1], pair_count, basis)


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def band(calibration: Calibration, pairs: Sequence[dict[str, Any]], job: str | None = None) -> dict[str, float]:
    """{short_s, long_pct}: the band nine in ten corrected estimates fall inside, in seconds for units measured under SHORT_S and in percent for the rest, from the job's own pairs when it has JOB_MIN of them,
    else the latest WINDOW; the priors until BAND_MIN_PAIRS of a kind."""
    recent = list(pairs)[-WINDOW:]
    mine = [p for p in recent if job and p.get("job") == job]
    use = mine if len(mine) >= JOB_MIN else recent
    short, long_ = [], []
    for p in use:
        measured = p["measured_ms"] / 1000.0
        error = abs(calibration.seconds(p["estimated_ms"] / 1000.0) - measured)
        (short if measured < SHORT_S else long_).append((error, error / measured * 100.0))
    return {"short_s": round(max(BAND_SHORT_FLOOR_S, _quantile([e for e, _ in short], 0.9)), 2) if len(short) >= BAND_MIN_PAIRS else BAND_SHORT_PRIOR_S,
            "long_pct": round(max(BAND_LONG_FLOOR_PCT, _quantile([p for _, p in long_], 0.9)), 1) if len(long_) >= BAND_MIN_PAIRS else BAND_LONG_PRIOR_PCT}


def band_ms(bands: dict[str, float], window_ms: int | float) -> float:
    """The band for a unit of this window, in ms."""
    return bands["short_s"] * 1000.0 if window_ms < SHORT_S * 1000 else window_ms * bands["long_pct"] / 100.0

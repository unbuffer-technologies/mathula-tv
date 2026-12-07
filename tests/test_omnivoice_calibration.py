import json
import random

from mathula_tv import omnivoice_calibration as cal


def _pairs(n: int, slope: float, offset: float, *, job: str | None = None, noise: float = 0.01, seed: int = 1, top: float = 45.0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        raw = rng.uniform(1.0, top)
        measured = (slope * raw + offset) * (1 + rng.uniform(-noise, noise))
        rows.append({"estimated_ms": int(raw * 1000), "measured_ms": int(measured * 1000), **({"job": job} if job else {})})
    return rows


def test_with_no_pairs_the_prior_line_corrects_the_estimate() -> None:
    line = cal.fit([])
    assert (line.slope, line.offset_s, line.basis) == (cal.PRIOR_SLOPE, cal.PRIOR_OFFSET_S, "prior")
    assert line.ms(4000) == round((cal.PRIOR_SLOPE * 4.0 + cal.PRIOR_OFFSET_S) * 1000)


def test_a_fit_finds_the_line_the_measurements_lie_on_and_a_few_wild_pairs_do_not_bend_it() -> None:
    rows = _pairs(200, 0.95, -0.6)
    rows += [{"estimated_ms": 10000, "measured_ms": 90000}, {"estimated_ms": 12000, "measured_ms": 400}, {"estimated_ms": 30000, "measured_ms": 2000}]      # a stall, a unit measured under another reference
    line = cal.fit(rows)
    assert line.basis == "ledger" and abs(line.slope - 0.95) < 0.03 and abs(line.offset_s + 0.6) < 0.15


def test_the_correction_takes_the_median_error_of_a_biased_estimate_down_to_a_few_percent() -> None:
    rows = _pairs(120, 0.945, -0.56, noise=0.02)
    line = cal.fit(rows)
    raw = sorted(abs(p["estimated_ms"] - p["measured_ms"]) / p["measured_ms"] for p in rows)
    fixed = sorted(abs(line.ms(p["estimated_ms"]) - p["measured_ms"]) / p["measured_ms"] for p in rows)
    assert fixed[len(fixed) // 2] < 0.03 and fixed[len(fixed) // 2] < raw[len(raw) // 2] / 2


def test_a_job_with_enough_pairs_of_its_own_follows_its_own_line() -> None:
    ledger = _pairs(150, 0.99, -0.4, seed=2)
    mine = _pairs(30, 0.90, -0.9, job="498abe36", seed=3)
    line = cal.fit(ledger + mine, "498abe36")
    assert line.basis == "job" and line.slope < 0.96 and line.offset_s < -0.6                       # pulled toward the job's own line
    assert cal.fit(ledger + mine, "another-job").basis == "ledger"                                   # another job keeps the ledger's
    few = cal.fit(ledger + _pairs(cal.JOB_MIN - 1, 0.90, -0.9, job="x", seed=4), "x")
    assert few.basis == "ledger"                                                                      # not enough of its own


def test_the_line_stays_inside_its_bounds_whatever_the_pairs_say() -> None:
    line = cal.fit(_pairs(80, 0.4, -5.0))
    assert cal.SLOPE_BOUNDS[0] <= line.slope <= cal.SLOPE_BOUNDS[1] and cal.OFFSET_BOUNDS[0] <= line.offset_s <= cal.OFFSET_BOUNDS[1]


def test_the_band_is_in_seconds_for_a_short_unit_and_a_percent_for_a_long_one() -> None:
    rows = _pairs(80, 0.99, -0.45, noise=0.0, top=12.0)                                                     # a perfect estimator under the prior line
    for i, p in enumerate(rows):
        if p["measured_ms"] < 5000:
            p["measured_ms"] += 100 + (i % 3) * 100                                                   # short units miss by 0.1-0.3 s
        else:
            p["measured_ms"] = int(p["measured_ms"] * (1 + 0.01 * (i % 4)))                           # long ones by 0-3%
    line = cal.Calibration(cal.PRIOR_SLOPE, cal.PRIOR_OFFSET_S, 60, "ledger")
    bands = cal.band(line, rows)
    assert 0.15 <= bands["short_s"] <= 0.4 and 1.0 <= bands["long_pct"] <= 4.0
    assert cal.band_ms(bands, 2000) == bands["short_s"] * 1000 and cal.band_ms(bands, 40000) == 40000 * bands["long_pct"] / 100
    assert cal.band(line, [])["short_s"] == cal.BAND_SHORT_PRIOR_S                                    # no pairs: the priors


def test_the_ledger_is_read_line_by_line_and_broken_or_unfinished_rows_are_skipped(tmp_path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join([json.dumps({"estimated_ms": 4000, "measured_ms": 4200}), "not json", json.dumps({"estimated_ms": 4000}), json.dumps({"estimated_ms": 0, "measured_ms": 5})]), encoding="utf-8")
    assert cal.read_pairs(path) == [{"estimated_ms": 4000, "measured_ms": 4200}]
    assert cal.read_pairs(tmp_path / "missing.jsonl") == []

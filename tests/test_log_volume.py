"""Log-volume sampling checks against simple unions with known measures."""

from math import exp, log

import pytest

from DSGRN import LogVolume
from DSGRN.LogSampler import LogSampler
from DSGRN.LogVolume import volume_draws


def test_single_node_matches_direct_sampling():
    solver = LogSampler(["L", "U"], [], 0.1, 10)
    rows = [{"L": 1, "U": -1}]
    expected = solver.sample(rows, 12, 42, mode="random", margin=0.2)
    assert volume_draws(solver, {8: rows}, 12, 42, 0.2) == [(8, x) for x in expected]


def test_reproducible_and_proportional_to_log_volume():
    # The negative side has three times the log length of the positive side.
    solver = LogSampler(["x"], [], exp(-3), exp(1))
    regions = {72: [{"x": -1}], 4: [{"x": 1}]}
    draws = volume_draws(solver, regions, 600, 78)
    assert draws == volume_draws(solver, dict(reversed(regions.items())), 600, 78)
    assert draws[:10] != volume_draws(solver, regions, 10, 79)
    assert len(draws) == 600
    assert all((i == 4 and p["x"] < 1) or (i == 72 and p["x"] > 1) for i, p in draws)
    assert 0.68 < sum(i == 4 for i, _ in draws) / len(draws) < 0.82


def test_rejection_respects_margin_shared_inequalities_and_comparisons():
    solver = LogSampler(["x", "y", "z"], [dict(left="z", op="=", factor=2, right="y")], 0.05, 20)
    common = {"x": 1, "y": -1}
    regions = {
        1: [common, {"y": 1}],
        2: [{"x": -1}, dict(reversed(common.items()))],
    }
    draws = volume_draws(solver, regions, 80, 123, 0.1)
    assert {i for i, _ in draws} == {1, 2}
    for i, p in draws:
        assert log(p["x"] / p["y"]) < -0.1
        assert p["z"] == pytest.approx(2 * p["y"])
        assert log(p["y"]) < -0.1 if i == 1 else log(p["x"]) > 0.1


def test_bounded_rejection_over_a_missing_union(monkeypatch):
    monkeypatch.setattr(LogVolume, "_MAX_PROPOSALS", 12)
    solver = LogSampler(["x", "y"], [], 2, 3)
    with pytest.raises(ValueError, match="Accepted 0 of 12"):
        volume_draws(solver, {0: [{"x": 1}], 1: [{"y": 1}]}, 1, 42)


def test_no_ambiguous_assignments_or_invalid_coefficients():
    solver = LogSampler(["x"], [], 0.1, 10)
    with pytest.raises(ValueError, match="Overlapping"):
        volume_draws(solver, {0: [{"x": 1}], 1: [{"x": 1}]}, 1, 42)
    with pytest.raises(ValueError, match="integer coefficients"):
        volume_draws(solver, {0: [{"x": 1}], 1: [{"x": True}]}, 1, 42)
    assert volume_draws(solver, {0: [{}], 1: [{}, {"x": 1}]}, 1, 42) == []

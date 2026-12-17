# tests/test_validation_diff.py
"""Unit tests for the tufe_validation.py snapshot-diff mechanism.

These tests exercise the pure compare_results() function with synthetic
dicts -- no engine, no benchmark run.
"""
import pytest
from tufe_validation import compare_results


def test_first_run_status():
    diff = compare_results(None, {"Arithmetic": {"viability_rate": {"mean": 0.30}}})
    assert diff["status"] == "first_run"
    assert diff["domains"] == {}


def test_delta_math_and_flag():
    previous = {"Arithmetic": {"viability_rate": {"mean": 0.30}}}
    current = {"Arithmetic": {"viability_rate": {"mean": 0.35}}}
    diff = compare_results(previous, current)
    entry = diff["domains"]["Arithmetic"]["metrics"]["viability_rate"]
    assert entry["old"] == pytest.approx(0.30)
    assert entry["new"] == pytest.approx(0.35)
    assert entry["delta"] == pytest.approx(0.05)
    # |0.05| > CHANGE_TOL["viability_rate"] (0.02) -> flagged for review
    assert entry["flagged"] is True


def test_within_tolerance_not_flagged():
    previous = {"Arithmetic": {"viability_rate": {"mean": 0.305}}}
    current = {"Arithmetic": {"viability_rate": {"mean": 0.310}}}
    diff = compare_results(previous, current)
    entry = diff["domains"]["Arithmetic"]["metrics"]["viability_rate"]
    assert entry["flagged"] is False


def test_new_domain_reported():
    previous = {}
    current = {"Ising": {"viability_rate": {"mean": 0.45}}}
    diff = compare_results(previous, current)
    assert diff["domains"]["Ising"]["status"] == "new_domain"


def test_schema_mismatch_reported_not_crash():
    previous = {"Arithmetic": {"unexpected_key": 1}}
    current = {"Arithmetic": {"viability_rate": {"mean": 0.30}}}
    diff = compare_results(previous, current)
    entry = diff["domains"]["Arithmetic"]["metrics"]["viability_rate"]
    assert entry["status"] == "path_mismatch"

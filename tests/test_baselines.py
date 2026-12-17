# tests/test_baselines.py
"""Baseline comparison regression tests.

These tests verify that agent performance stays within tolerance of
documented baseline values from the README honest status table.
"""
import pytest
from tufe import TUFEAgent
from tufe.examples import ArithmeticDomain, IsingDomain, NKDomain


# Documented baseline values (README honest status, 5000 cycles, seed 0)
BASELINES = {
    "arithmetic": {
        "agent": 0.305,
        "always_add": 0.339,
        "random": 0.136,
        "no_op": 0.020,
    },
    "ising": {
        "agent": 0.451,
        "always_add": 0.349,
        "random": 0.657,
        "no_op": 0.413,
    },
    "nk": {
        "agent": 0.966,
        "always_add": 0.969,
        "random": 0.981,
        "no_op": 0.986,
    },
}

AGENT_TOL = 0.05  # absolute tolerance for agent baseline


def _assert_report_structure(report):
    assert isinstance(report, dict), "run() must return a dict report"
    assert "viability_rate" in report, "report must contain top-level 'viability_rate'"
    rate = report["viability_rate"]
    assert isinstance(rate, float), "'viability_rate' must be a flat float"
    assert 0.0 <= rate <= 1.0, "viability_rate must lie in [0, 1]"
    return rate


@pytest.mark.slow
def test_arithmetic_baseline():
    """ArithmeticDomain: agent viability near documented baseline."""
    domain = ArithmeticDomain(seed=0)
    agent = TUFEAgent(domain, seed=0)
    report = agent.run(n_cycles=5000, report_every=500)
    rate = _assert_report_structure(report)

    # Agent should stay near documented value
    assert abs(rate - BASELINES["arithmetic"]["agent"]) <= AGENT_TOL, (
        f"Arithmetic agent viability {rate:.3f} drifted from baseline "
        f"{BASELINES['arithmetic']['agent']:.3f} by {abs(rate - BASELINES['arithmetic']['agent']):.3f}"
    )


@pytest.mark.slow
def test_ising_baseline():
    """IsingDomain: agent viability near documented baseline."""
    domain = IsingDomain(L=8, seed=0)
    agent = TUFEAgent(domain, seed=0)
    report = agent.run(n_cycles=5000, report_every=500)
    rate = _assert_report_structure(report)

    # Agent should stay near documented value
    assert abs(rate - BASELINES["ising"]["agent"]) <= AGENT_TOL, (
        f"Ising agent viability {rate:.3f} drifted from baseline "
        f"{BASELINES['ising']['agent']:.3f} by {abs(rate - BASELINES['ising']['agent']):.3f}"
    )


@pytest.mark.slow
def test_nk_baseline():
    """NKDomain: agent viability near documented baseline."""
    domain = NKDomain(N=12, K=3, seed=0)
    agent = TUFEAgent(domain, seed=0)
    report = agent.run(n_cycles=5000, report_every=500)
    rate = _assert_report_structure(report)

    # Agent should stay near documented value
    assert abs(rate - BASELINES["nk"]["agent"]) <= AGENT_TOL, (
        f"NK agent viability {rate:.3f} drifted from baseline "
        f"{BASELINES['nk']['agent']:.3f} by {abs(rate - BASELINES['nk']['agent']):.3f}"
    )

# tests/test_engine_edges.py
"""Pytest migration of the engine-side edge tests from tufe_edge_tests.py.

Migration rules:
- Scenario and parameter values are kept identical to the original script.
- Assertions are upgraded from "does not crash" (rate >= 0.0) to
  key-presence + type + range checks.
- ALIGN: decay_rate is NOT a constructor kwarg on TUFEAgent; the original
  script sets it post-construction via agent.knowledge.decay_rate = value.
"""
import pytest
from tufe import TUFEAgent
from tufe.examples import ArithmeticDomain


def _assert_report_structure(report):
    """Structural contract shared by all migrated engine tests.

    report['viability_rate'] is a flat top-level float -- NOT the nested
    report['viability']['rate'] from the earlier (incorrect) release note.
    """
    assert isinstance(report, dict), "run() must return a dict report"
    assert "viability_rate" in report, "report must contain top-level 'viability_rate'"
    rate = report["viability_rate"]
    assert isinstance(rate, float), "'viability_rate' must be a flat float"
    assert 0.0 <= rate <= 1.0, "viability_rate must lie in [0, 1]"


def test_single_cycle():
    """n_cycles=1 must return a report containing viability_rate."""
    domain = ArithmeticDomain(seed=42)
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=1, report_every=1)
    _assert_report_structure(report)


def test_high_decay():
    """decay_rate=0.5 must not crash."""
    domain = ArithmeticDomain(seed=42)
    agent = TUFEAgent(domain, seed=42)
    agent.knowledge.decay_rate = 0.5
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_low_decay():
    """decay_rate=0.0001 must not crash."""
    domain = ArithmeticDomain(seed=42)
    agent = TUFEAgent(domain, seed=42)
    agent.knowledge.decay_rate = 0.0001
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_zero_decay():
    """decay_rate=0.0 must not crash."""
    domain = ArithmeticDomain(seed=42)
    agent = TUFEAgent(domain, seed=42)
    agent.knowledge.decay_rate = 0.0
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_seed_sensitivity():
    """Multiple seeds must not crash; each report has viability_rate."""
    for s in [1, 2, 3]:
        domain = ArithmeticDomain(seed=s)
        agent = TUFEAgent(domain, seed=s)
        report = agent.run(n_cycles=300, report_every=300)
        _assert_report_structure(report)

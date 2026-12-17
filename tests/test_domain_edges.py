# tests/test_domain_edges.py
"""Pytest migration of the domain-side edge tests from tufe_edge_tests.py.

Covers Ising lattice sizes, temperatures, and NK smooth/rugged landscapes.
"""
from tufe import TUFEAgent
from tufe.examples import IsingDomain, NKDomain


def _assert_report_structure(report):
    assert isinstance(report, dict), "run() must return a dict report"
    assert "viability_rate" in report, "report must contain top-level 'viability_rate'"
    rate = report["viability_rate"]
    assert isinstance(rate, float), "'viability_rate' must be a flat float"
    assert 0.0 <= rate <= 1.0, "viability_rate must lie in [0, 1]"


def test_small_lattice():
    """Ising L=2, 9 actions."""
    domain = IsingDomain(L=2, seed=42)
    assert domain.action_space_size() == 9
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_large_lattice():
    """Ising L=16, 513 actions."""
    domain = IsingDomain(L=16, seed=42)
    assert domain.action_space_size() == 513
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_ising_cold():
    """Ising T=0 (frozen)."""
    domain = IsingDomain(L=4, seed=42)
    domain.temperature = 0.0
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_ising_hot():
    """Ising T=10 (very hot)."""
    domain = IsingDomain(L=4, seed=42)
    domain.temperature = 10.0
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_nk_smooth():
    """NK N=12, K=1 (smooth landscape)."""
    domain = NKDomain(N=12, K=1, seed=42)
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)


def test_nk_rugged():
    """NK N=12, K=8 (rugged landscape)."""
    domain = NKDomain(N=12, K=8, seed=42)
    agent = TUFEAgent(domain, seed=42)
    report = agent.run(n_cycles=200, report_every=200)
    _assert_report_structure(report)

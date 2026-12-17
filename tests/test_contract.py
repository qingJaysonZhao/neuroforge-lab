# tests/test_contract.py
"""DomainSpec interface contract tests.

Two layers:
1. Structural contracts on the built-in domains -- no assumptions about
   engine internals; these run immediately.
2. Behavioral contracts via a minimal custom domain (shape mirrors
   MinimalDomainReal from tufe_edge_tests.py: 2 observers + 2 actions),
   driven through the real engine path. Return-type contracts for act() and
   assess_viability() are checked via self-recorded return values.

ALIGN notes: all signatures verified against tufe/domain.py and
tufe/examples.py. ObserverSpec is abstract (requires discretize() impl).
"""
import numbers

import pytest
from tufe import ActionResult, DomainSpec, ObserverSpec, TUFEAgent
from tufe.examples import ArithmeticDomain, IsingDomain, NKDomain

DOMAIN_FACTORIES = [
    ArithmeticDomain,
    lambda: IsingDomain(L=4, seed=0),
    lambda: NKDomain(N=12, K=3, seed=0),
]
DOMAIN_IDS = ["arithmetic", "ising", "nk"]


# ---------------------------------------------------------------------------
# c.1 Structural contracts (no engine calls)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("factory", DOMAIN_FACTORIES, ids=DOMAIN_IDS)
def test_interface_members_present(factory):
    domain = factory()
    members = [
        "name", "observers", "observe", "action_space_size",
        "act", "assess_viability", "apply_dissipation",
    ]
    for member in members:
        assert hasattr(domain, member), f"missing DomainSpec member: {member}"
        if member != "name":
            assert callable(getattr(domain, member)), f"{member} must be callable"


@pytest.mark.parametrize("factory", DOMAIN_FACTORIES, ids=DOMAIN_IDS)
def test_observers_contract(factory):
    """observers must return 2+ independent observation channels."""
    observers = factory().observers()
    assert len(observers) >= 2, "observers() must return at least 2 channels"
    for channel in observers:
        assert isinstance(channel, ObserverSpec), (
            "each observation channel must be an ObserverSpec"
        )


@pytest.mark.parametrize("factory", DOMAIN_FACTORIES, ids=DOMAIN_IDS)
def test_action_space_size_contract(factory):
    size = factory().action_space_size()
    assert isinstance(size, numbers.Integral), (
        "action_space_size() must return an integer"
    )
    assert size >= 1


def test_ising_action_space_anchors():
    """Documented action counts: Ising L=2 -> 9 actions, L=16 -> 513 actions."""
    assert IsingDomain(L=2, seed=0).action_space_size() == 9
    assert IsingDomain(L=16, seed=0).action_space_size() == 513


@pytest.mark.parametrize("factory", DOMAIN_FACTORIES, ids=DOMAIN_IDS)
def test_name_contract(factory):
    name = factory().name()
    assert isinstance(name, str)
    assert len(name) > 0


# ---------------------------------------------------------------------------
# c.2 Behavioral contracts via a minimal custom domain (2 observers +
#     2 actions, mirroring the MinimalDomainReal shape)
# ---------------------------------------------------------------------------

# ALIGN: ObserverSpec is abstract (requires discretize()); subclass it.
class _ProbeObs(ObserverSpec):
    def __init__(self, name):
        super().__init__(name=name, description="probe", n_buckets=4)

    def discretize(self, raw):
        v = float(raw) if raw is not None else 0
        idx = min(int(v * 4), 3)
        return f"b{idx}"


class ContractProbeDomain(DomainSpec):
    """Minimal custom domain: 2 independent observers + 2 actions.

    Semantics are deliberately trivial; the point is the *interface
    contract*, not the learning behavior.

    ALIGN: signatures match tufe/domain.py DomainSpec:
    - observe() -> dict (no state argument)
    - act(action_id) -> ActionResult (no state argument)
    - assess_viability(state) -> bool
    - apply_dissipation() -> None (no state argument)
    """

    def __init__(self, seed=0):
        self.level = 0
        self.last_action_result = None
        self.last_viability = None

    def name(self):
        return "contract_probe"

    def observers(self):
        return [
            _ProbeObs("parity"),
            _ProbeObs("level"),
        ]

    def observe(self):
        return {"parity": self.level % 2, "level": self.level}

    def action_space_size(self):
        return 2  # action 0: hold, action 1: increment

    def act(self, action_id):
        new_level = self.level + (1 if action_id == 1 else 0)
        self.level = new_level
        result = ActionResult(success=True, post_state={"level": new_level})
        self.last_action_result = result
        return result

    def assess_viability(self, state):
        ok = isinstance(state.get("level"), int)
        self.last_viability = bool(ok)
        return bool(ok)

    def apply_dissipation(self):
        pass  # no environmental dissipation for this probe


@pytest.fixture(scope="module")
def probe_run():
    domain = ContractProbeDomain(seed=0)
    agent = TUFEAgent(domain, seed=0)
    report = agent.run(n_cycles=50, report_every=50)
    return domain, report


def test_probe_domain_runs_end_to_end(probe_run):
    """The minimal custom domain must run through the real engine path."""
    _, report = probe_run
    assert isinstance(report, dict)
    assert "viability_rate" in report


def test_act_returns_action_result(probe_run):
    """act() contract: whatever act() returned during a real run is an
    ActionResult carrying success and post_state."""
    domain, _ = probe_run
    assert domain.last_action_result is not None, (
        "engine never invoked act() during the run"
    )
    assert isinstance(domain.last_action_result, ActionResult)
    assert hasattr(domain.last_action_result, "success")
    assert hasattr(domain.last_action_result, "post_state")


def test_assess_viability_returns_bool(probe_run):
    """assess_viability() contract: returns a bool during a real run."""
    domain, _ = probe_run
    assert domain.last_viability is not None, (
        "engine never invoked assess_viability() during the run"
    )
    assert isinstance(domain.last_viability, bool)


# ---------------------------------------------------------------------------
# c.3 Report structure contract (engine output; guards the documented key
#     layout, including the earlier nested-key release-note mistake)
# ---------------------------------------------------------------------------

REPORT_SCHEMA = {
    # flat top-level float (NOT report['viability']['rate']; see the
    # release-note correction documented in README)
    "viability_rate": numbers.Real,
    "topology": {"n_transitions": numbers.Integral},
    "feasible_space": {"current_volume": numbers.Real},
    "consensus": {"consensability": numbers.Real},
    "knowledge": {"n_confirmed": numbers.Integral},
}


@pytest.mark.parametrize("factory", DOMAIN_FACTORIES, ids=DOMAIN_IDS)
def test_report_schema_contract(factory):
    domain = factory()
    agent = TUFEAgent(domain, seed=0)
    report = agent.run(n_cycles=500, report_every=500)
    assert isinstance(report, dict)
    for key, spec in REPORT_SCHEMA.items():
        assert key in report, f"report missing key: {key}"
        if isinstance(spec, dict):
            assert isinstance(report[key], dict), f"report['{key}'] must be a dict"
            for sub_key, sub_type in spec.items():
                assert sub_key in report[key], (
                    f"report['{key}'] missing '{sub_key}'"
                )
                assert isinstance(report[key][sub_key], sub_type), (
                    f"report['{key}']['{sub_key}'] has unexpected type"
                )
        else:
            assert isinstance(report[key], spec), (
                f"report['{key}'] has unexpected type"
            )

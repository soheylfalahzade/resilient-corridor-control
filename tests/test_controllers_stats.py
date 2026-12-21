import numpy as np

from rcc.controllers import CONTROLLERS, JunctionInput, PhaseObs, PreemptionPolicy, make_controller
from rcc.stats import bca_ci, build_family_table, holm_adjust, pareto_front, sign_flip_p


def _dummy_inp(q0: float, q1: float, r0: float = 0.9, elapsed: float = 10.0) -> JunctionInput:
    return JunctionInput(
        tl_id="tl0", t_s=100.0, current_phase=0, elapsed_s=elapsed,
        min_green_s=6.0, max_green_s=40.0,
        phases=[
            PhaseObs(0, q0, 1.0, 5.0, 1.0, 5.0, 1.0, r0, 0.9, 15.0, 15.0, True, True),
            PhaseObs(2, q1, 1.0, 5.0, 1.0, 5.0, 1.0, 0.9, 0.9, 15.0, 15.0, True, True),
        ],
    )


def test_all_controllers_registered_and_respond_to_pressure():
    for name in CONTROLLERS:
        c = make_controller(name)
        p = c.decide(_dummy_inp(1.0, 11.0, r0=0.95, elapsed=12.0))
        assert p in (0, 2)


def test_preemption_confidence_gate_rejects_single_tick_false_alarm():
    pol = PreemptionPolicy(mode="confidence_gated_preempt", conf_thr=0.80, n_confirm=2)
    on1, _ = pol.should_preempt("tl0", True, 0.92)
    on2, _ = pol.should_preempt("tl0", True, 0.92)
    assert not on1 and on2


def test_stats_bca_signflip_holm_and_pareto():
    a = np.array([10.0, 12.0, 11.0, 9.5, 10.5, 11.2, 10.8, 9.9])
    b = a + 3.0
    p = sign_flip_p(a - b, two_sided=True)
    assert p < 0.02
    lo, hi = bca_ci(a - b, n_boot=1000)
    assert lo < -2.5 and hi < -2.5
    adj = holm_adjust([0.01, 0.04, 0.2])
    assert adj[0] == 0.03 and adj[1] == 0.08
    fam = build_family_table([("a-b", a, b)])
    assert fam[0]["verdict"] == "supported"
    front = pareto_front([{"x": 1.0, "y": 5.0}, {"x": 2.0, "y": 3.0}, {"x": 3.0, "y": 4.0}], "x", "y")
    assert len(front) == 2

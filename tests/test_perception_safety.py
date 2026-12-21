from rcc.graph import build_synthetic_graph
from rcc.perception import CameraPerception, EVPerception, HMMMapMatcher
from rcc.safety import SafetyShell, TLSMeta


def test_carla_bytetrack_models_overcount_clear_and_dropout_fog():
    p_clr = CameraPerception(mode="carla_bytetrack", seed=1, degrade_start_s=200.0, degrade_end_s=400.0)
    vals_clr = [p_clr.observe("c0", "l0", 6.0, t_s=50.0).count_obs for _ in range(120)]
    p_fog = CameraPerception(mode="carla_bytetrack", seed=1, degrade_start_s=0.0, degrade_end_s=400.0, degrade_severity=1.0)
    vals_fog = [p_fog.observe("c0", "l0", 9.0, t_s=100.0).count_obs for _ in range(120)]
    assert sum(vals_clr) / len(vals_clr) > 5.5
    assert sum(vals_fog) / len(vals_fog) < 8.0


def test_hmm_map_matcher_and_ev_fusion():
    g = build_synthetic_graph("grid_5x5")
    hmm = HMMMapMatcher(g)
    eid, conf = hmm.step(180.0, 90.0, heading_rad=1.57)
    assert eid in g.edges and 0.0 <= conf <= 1.0
    ev = EVPerception(mode="ev_fused_hmm", seed=3)
    al, c, lat = ev.detect(30.0, has_ev=True)
    assert lat > 0.0 and 0.0 <= c <= 1.0 and isinstance(al, bool)


def test_strict_safety_shell_zero_violations_under_heavy_faults():
    metas = {"tl0": TLSMeta("tl0", [0, 2], ["GGrr", "yyrr", "rrGG", "rryy"])}
    sh = SafetyShell(metas, min_green_s=6.0, max_green_s=30.0, yellow_s=3.0, all_red_s=2.0,
                     strict=True, p_exc=0.2, p_slow=0.2, slow_ms=300.0, seed=42)
    for t in range(120):
        ryg, _, _ = sh.step("tl0", 1.0, lambda t=t: 2 if (t % 20) > 10 else 0)
        assert len(ryg) == 4
    assert sh.metrics.phase_jumps == 0
    assert sh.metrics.short_yellows == 0
    assert sh.metrics.short_greens == 0
    assert sh.metrics.failovers > 0

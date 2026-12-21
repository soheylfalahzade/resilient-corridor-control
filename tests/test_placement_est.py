import numpy as np

from rcc.estimation import QueuePriorTracker, estimate_travel_factors, occlusion_correction_gain
from rcc.graph import build_synthetic_graph
from rcc.placement import covered_edges, evaluate_placement_proxy, place_cameras


def test_d_and_a_optimal_placement_beat_random_information_gain():
    g = build_synthetic_graph("rect_7x4")
    k = 6
    c_rand = place_cameras(g, k, method="random", seed=7)
    c_dopt = place_cameras(g, k, method="d_optimal_laplacian")
    c_aopt = place_cameras(g, k, method="a_optimal_laplacian")
    m_rand = evaluate_placement_proxy(g, c_rand)
    m_dopt = evaluate_placement_proxy(g, c_dopt)
    m_aopt = evaluate_placement_proxy(g, c_aopt)
    assert len(c_dopt) == k and len(c_aopt) == k
    assert m_dopt["d_opt_info_gain"] >= m_rand["d_opt_info_gain"]
    assert m_aopt["a_opt_trace_mse"] <= m_rand["a_opt_trace_mse"]


def test_reliability_tomography_isolates_corrupted_sensor():
    g = build_synthetic_graph("grid_5x5")
    cams = place_cameras(g, 6, method="d_optimal_laplacian")
    cov = sorted(covered_edges(g, cams))
    obs = {e: 1.5 for e in cov}
    bad_e = cov[0]
    obs[bad_e] = 5.5
    weights = {e: 0.95 for e in cov}
    weights[bad_e] = 0.05
    rho_unw = estimate_travel_factors(g, obs, weights, mode="laplacian_tomography")
    rho_rel = estimate_travel_factors(g, obs, weights, mode="reliability_tomography")
    assert rho_rel[bad_e] < rho_unw[bad_e]
    assert np.all(np.isfinite(list(rho_rel.values())))


def test_prior_tracker_and_occlusion_gain():
    trk = QueuePriorTracker(prior0=4.0, alpha=0.5, r_trust=0.7)
    p1 = trk.update_lane("l1", 12.0, reliability=0.1)
    assert p1 == 4.0
    p2 = trk.update_lane("l1", 12.0, reliability=0.9)
    assert p2 > 4.0
    assert occlusion_correction_gain(10.0) > 1.0

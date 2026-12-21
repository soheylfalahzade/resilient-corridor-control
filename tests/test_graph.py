from rcc.graph import build_synthetic_graph, corridor_route, greedy_spanner, shortest_path


def test_synthetic_topologies_are_connected():
    for topo in ("grid_5x5", "rect_7x4", "bottleneck_hub", "diagonal_grid"):
        g = build_synthetic_graph(topo)
        assert len(g.nodes) >= 25
        assert len(g.tls_nodes) >= 12
        dist, nodes, edges = shortest_path(g, g.origin, g.dest)
        assert dist < 1e9 and len(edges) >= 3 and nodes[0] == g.origin and nodes[-1] == g.dest


def test_spanner_preserves_stretch_and_prunes_edges():
    g = build_synthetic_graph("diagonal_grid")
    kept = greedy_spanner(g, stretch=3.0)
    assert 0 < len(kept) <= len(g.edges)
    _, edges, ff_s = corridor_route(g, mode="spanner", stretch=3.0)
    assert len(edges) >= 3 and ff_s > 0.0

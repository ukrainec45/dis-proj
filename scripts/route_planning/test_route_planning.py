from time import monotonic

import numpy as np
import pytest

from scripts.planning_core.graph import Edge, GOAL, Graph
from scripts.planning_core.search import astar, emoa_post, time_only_astar
from scripts.planning_core.simulation import (ACTIVE, ARRIVED, FALSE_ARRIVAL, Correction,
                                               Simulator, required_successes)
from scripts.route_planning.report import corridor_measurements


def edge(number, src, dst, start, end, length, deficit=0):
    return Edge(number, src, dst, start, end, (length, deficit, 0.0))


def no_correction(*_):
    return "test_unsupported"


def test_first_estimated_arrival_can_be_false():
    start = (0, 0)
    final = edge(0, start, GOAL, (0, 0), (9, 0), 9)
    graph = Graph(start, (0, 0), (10, 0), 1, [final])
    scenario = Simulator(graph, [[2, 0]], no_correction, count=64, seed=42, max_trim_mps=0)
    state = scenario.evaluate([final])
    assert np.all(state.status == FALSE_ARRIVAL)
    np.testing.assert_allclose(state.actual[:, 0], 4.5)
    np.testing.assert_allclose(state.estimate[:, 0], 9)


def test_center_arrival_scores_physical_position_at_route_end():
    start, mid = (0, 0), (1, 0)
    route = [edge(0, start, mid, (0, 0), (9, 0), 9),
             edge(1, mid, GOAL, (9, 0), (10, 0), 1)]
    graph = Graph(start, (0, 0), (10, 0), 1, route, finish_at_center=True)
    sim = Simulator(graph, [[2, 0]], no_correction, count=16, seed=42, max_trim_mps=0)
    assert np.all(sim.evaluate(route[:1]).status == ACTIVE)
    end = sim.evaluate(route)
    assert np.all(end.status == ARRIVED)
    np.testing.assert_allclose(end.actual[:, 0], 10)
    assert np.all(end.estimate[:, 0] > 11)
    baseline = time_only_astar(graph, None, threshold=.9, deadline=float('inf'))
    assert baseline.completed and baseline.route == route and baseline.evaluations == 0


@pytest.mark.parametrize("search", [
    lambda graph, sim, **options: astar(graph, sim, incremental=False, **options),
    lambda graph, sim, **options: astar(graph, sim, incremental=True, **options),
    emoa_post,
])
def test_search_keeps_best_candidate_below_threshold(search):
    start, middle = (0, 0), (1, 0)
    edges = [edge(0, start, middle, (0, 0), (10, 0), 2),
             edge(1, middle, GOAL, (10, 0), (20, 0), 2)]
    graph = Graph(start, (0, 0), (20, 0), 1, edges, finish_at_center=True)
    sim = Simulator(graph, [[4, 0]], no_correction, count=64, seed=42)
    result = search(graph, sim, threshold=.9, deadline=float('inf'))
    assert result.completed and result.route is None
    assert result.best_route == edges and result.best_successes == 0


def test_splitting_an_edge_preserves_clock_drift_and_correction():
    graph = Graph((0, 0), (0, 0), (100, 0), 1, [])
    calls = []

    def correction(nominal, direction, sigma):
        calls.append((tuple(nominal), sigma))
        return Correction(np.array([[2.0, 0.0]]), np.array([1.0]))

    model = Simulator(graph, [[.5, -.4], [1, .5]], correction, count=64, seed=42)
    whole = edge(0, (0, 0), (12, 0), (0, 0), (12, 0), 12)
    pieces = [edge(i, (0, 0), (12, 0), (a, 0), (b, 0), b-a)
              for i, (a, b) in enumerate(((0, 3.25), (3.25, 10), (10, 12)))]
    continuous = model.evaluate([whole])
    split = model.evaluate(pieces)
    np.testing.assert_allclose(continuous.actual, split.actual, atol=1e-12)
    np.testing.assert_allclose(continuous.estimate, split.estimate, atol=1e-12)
    assert continuous.attempts == split.attempts == {"scheduled": 1, "supported": 1, "accepted": 64, "rejected": 0}
    assert len(calls) == 2 and calls[0][0] == calls[1][0] == (10, 0)
    before_attempt = model.evaluate(pieces[:2])
    np.testing.assert_allclose(before_attempt.estimate - before_attempt.actual,
                               np.broadcast_to([2., 0.], (64, 2)))
    assert np.all(before_attempt.status == ACTIVE)
    rejecting = Simulator(graph, [[1, 0]], no_correction, count=64, seed=42)
    assert rejecting.evaluate([whole]).attempts["unsupported"] == 1


def test_corridor_detects_crossings_between_logged_positions():
    start, middle = (0, 0), (1, 4)
    route = [edge(0, start, middle, start, middle, 1),
             edge(1, middle, GOAL, middle, (2, 0), 1)]
    graph = Graph(start, start, (3, 0), 1, route)
    trace = [np.array([[0., 0.], [0., 0.]]), np.array([[2., 0.], [1., 4.]])]
    sampled_deviation, outside = corridor_measurements(graph, route, trace, .3)
    np.testing.assert_allclose(sampled_deviation, [0, 0])
    np.testing.assert_array_equal(outside, [True, False])


def test_validation_uses_planned_correction_uncertainty():
    start = (0, 0)
    segment = edge(0, start, GOAL, start, (20, 0), 20)
    graph = Graph(start, start, (100, 0), 1, [segment])
    queried = []

    def correct(nominal, direction, sigma):
        queried.append(sigma)
        return no_correction()

    planning = Simulator(graph, [[1, 0]], correct, count=64, seed=2)
    validation = Simulator(graph, [[10, 0]], correct, count=128, seed=5)
    policy = {}
    planning.evaluate([segment], record_policy=policy)
    assert set(policy) == {1, 2}
    queried.clear()
    validation.evaluate([segment], policy=policy)
    assert queried == list(policy.values())


@pytest.mark.parametrize("incremental", [False, True])
def test_search_matches_exhaustive_time_on_two_routes(incremental):
    start, upper = (0, 0), (0, 1)
    cheap = edge(0, start, GOAL, (0, 0), (9, 0), 9, 8)
    detour = [edge(1, start, upper, (0, 0), (0, 10), 10),
              edge(2, upper, GOAL, (0, 10), (10, 1), 10)]
    graph = Graph(start, (0, 0), (10, 0), 1, [cheap, *detour])

    def correction(*_):
        return Correction(np.array([[0., 0.]]), np.array([1.]))

    simulator = Simulator(graph, [[2, 0]], correction, count=64, seed=7, max_trim_mps=0)

    def fixed_drift(state, tick, nominal, direction):
        state.tick = tick
        state.trim = np.zeros_like(state.actual)
        state.drift = np.broadcast_to([1., 0.] if tuple(direction) == (1., 0.) else [0., 0.],
                                      state.actual.shape)

    simulator._begin_tick = fixed_drift
    needed = required_successes(64, .90)
    oracle = min((route for route in [[cheap], detour]
                  if np.count_nonzero(simulator.evaluate(route).status == ARRIVED) >= needed),
                 key=lambda route: sum(step.duration for step in route))
    assert oracle == detour
    result = astar(graph, simulator, incremental=incremental, threshold=.90,
                   deadline=monotonic() + 5)
    assert result.completed and result.route == oracle and result.successes == 64
    assert result.pruned == int(incremental)
    emoa = emoa_post(graph, simulator, threshold=.90, deadline=monotonic() + 5)
    assert emoa.completed and emoa.route == oracle
    timed_out = astar(graph, simulator, incremental=incremental, threshold=.90, deadline=0)
    assert not timed_out.completed and timed_out.route is None

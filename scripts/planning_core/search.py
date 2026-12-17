"""Time-ordered alternative paths and EMOA* using the same edge graph."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from time import monotonic

import numpy as np

from .emoa import EmoaSearch
from .graph import GOAL
from .simulation import ACTIVE, ARRIVED, required_successes


@dataclass(slots=True)
class Prefix:
    node: tuple[int, int]
    elapsed: float
    visited: int
    edge: object = None
    parent: object = None
    state: object = None


@dataclass
class Result:
    route: list | None
    successes: int | None
    completed: bool
    expanded: int
    generated: int
    evaluations: int
    pruned: int = 0
    best_route: list | None = None
    best_successes: int | None = None


def edges_to(label):
    edges = []
    while label.edge is not None:
        edges.append(label.edge)
        label = label.parent
    return list(reversed(edges))


def time_only_astar(graph, simulator, *, threshold, deadline):
    """Find the shortest flight time without consulting the simulator."""
    h = graph.remaining_time
    if graph.start not in h:
        return Result(None, None, True, 0, 0, 0)
    order = count()
    queue = [(h[graph.start], next(order), 0.0, graph.start)]
    best = {graph.start: 0.0}
    parents = {}
    expanded, generated = 0, 1
    while queue and monotonic() < deadline:
        _, _, time, node = heappop(queue)
        if time != best[node]:
            continue
        expanded += 1
        if node == GOAL:
            route = []
            while node != graph.start:
                edge = parents[node]
                route.append(edge)
                node = edge.source
            return Result(route[::-1], None, True, expanded, generated, 0)
        for edge in graph.outgoing[node]:
            target = edge.target
            cost = time + edge.duration
            if target in h and cost < best.get(target, np.inf):
                best[target], parents[target] = cost, edge
                heappush(queue, (cost + h[target], next(order), cost, target))
                generated += 1
    return Result(None, None, not queue, expanded, generated, 0)


def astar(graph, simulator, *, incremental, threshold, deadline):
    """Enumerate complete loopless paths by time with optional prefix simulation."""
    needed = required_successes(simulator.count, threshold)
    if graph.start not in graph.remaining_time:
        return Result(None, None, True, 0, 0, 0)
    bits = {node: 1 << i for i, node in enumerate(graph.remaining_time)}
    order = count()
    root = Prefix(graph.start, 0.0, bits[graph.start],
                  state=simulator.initial() if incremental else None)
    queue = [(graph.remaining_time[graph.start], next(order), root)]
    expanded, generated, evaluations, pruned = 0, 1, 0, 0
    best_label, best_successes = None, None

    def observe(label, successes):
        nonlocal best_label, best_successes
        if best_label is None or (successes, -label.elapsed) > (best_successes, -best_label.elapsed):
            best_label, best_successes = label, successes

    def result(completed, route=None, successes=None):
        return Result(route, successes, completed, expanded, generated, evaluations, pruned,
                      edges_to(best_label) if best_label is not None else None, best_successes)

    while queue and monotonic() < deadline:
        _, _, label = heappop(queue)
        expanded += 1
        if label.node == GOAL:
            route = edges_to(label)
            state = (label.state if incremental else
                     simulator.evaluate(route, expired=lambda: monotonic() >= deadline))
            if state is None or (not incremental and monotonic() >= deadline):
                return result(False)
            evaluations += 1
            successes = int(np.count_nonzero(state.status == ARRIVED))
            observe(label, successes)
            if successes >= needed:
                return result(True, route, successes)
            continue
        for edge in graph.outgoing[label.node]:
            if monotonic() >= deadline:
                return result(False)
            bit = bits.get(edge.target, 0)
            if not bit or label.visited & bit:
                continue
            state = simulator.advance(label.state, edge) if incremental else None
            if incremental and monotonic() >= deadline:
                return result(False)
            elapsed = label.elapsed + edge.duration
            if incremental:
                if edge.target == GOAL:
                    terminal = Prefix(edge.target, elapsed, label.visited | bit, edge, label)
                    observe(terminal, int(np.count_nonzero(state.status == ARRIVED)))
                possible = np.count_nonzero((state.status == ARRIVED) |
                                            (state.status == ACTIVE))
                if possible < needed:
                    pruned += 1
                    continue
            child = Prefix(edge.target, elapsed, label.visited | bit, edge, label, state)
            heappush(queue, (elapsed + graph.remaining_time[edge.target], next(order), child))
            generated += 1
        label.state = None  # Only queued prefixes need simulation arrays.
    return result(not queue)


class GraphEmoa(EmoaSearch):
    def __init__(self, graph):
        self.graph = graph
        self.start, self.goal, self.M = graph.start, GOAL, 3
        self.front, self.sols = {}, []
        self.n_expanded = self.n_generated = 0
        self.record = False

    def _endpoints_available(self):
        return True

    def _h_of(self, vertex):
        return tuple(bound.get(vertex, np.inf) for bound in self.graph.lower_bounds)

    def _successors(self, label):
        for edge in self.graph.outgoing[label.vertex]:
            yield edge.target, edge.cost, edge

    def _state_key(self, label):
        return label.vertex

    def _meets_energy_constraints(self, label):
        # The common pilot graph supplies spatial and wind feasibility.
        return True


def emoa_post(graph, simulator, *, threshold, deadline):
    solver = GraphEmoa(graph)
    needed = required_successes(simulator.count, threshold)
    evaluations, timed_out = 0, False
    admissible = {}
    best_label, best_successes = None, None

    def assess(label):
        nonlocal evaluations, timed_out, best_label, best_successes
        route = edges_to(label)
        state = simulator.evaluate(route, expired=lambda: monotonic() >= deadline)
        if state is None or monotonic() >= deadline:
            timed_out = True
            return
        evaluations += 1
        successes = int(np.count_nonzero(state.status == ARRIVED))
        if best_label is None or (successes, -label.g[0]) > (best_successes, -best_label.g[0]):
            best_label, best_successes = label, successes
        if successes >= needed:
            admissible[label] = route, successes

    solver.solve(deadline=deadline, on_goal=assess)
    if graph.start == GOAL:
        eligible = simulator.count >= needed
        return Result([] if eligible else None, simulator.count if eligible else None,
                      True, 0, 0, 1, best_route=[], best_successes=simulator.count)
    good = [label for label in solver.sols if label in admissible]
    winner = min(good, key=lambda label: label.g[0], default=None)
    route, successes = admissible.get(winner, (None, None))
    return Result(route, successes, solver.completed and not timed_out,
                  solver.n_expanded, solver.n_generated, evaluations,
                  best_route=edges_to(best_label) if best_label is not None else None,
                  best_successes=best_successes)

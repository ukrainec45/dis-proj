"""Legacy 2.5D grid adapter for the shared EMOA* search."""

import numpy as np

from scripts.planning_core.emoa import EmoaSearch, Label, bs_check, bs_filter
from .edge_costs import NEIGHBOR_OFFSETS, edge_objectives, turn_is_feasible
from .heuristics import (compute_heuristics, compute_time_to_landing,
                         compute_time_to_landing_with_turns)


class EmoaStarLateBS(EmoaSearch):
    """Exact Pareto-front solver for the 2.5D grid planning problem.

    Parameters
    ----------
    cost_map : CostMap
        Grid layers, start and goal cells, ``v_air``/``v_max`` defaults.
    v_air, v_max : float, optional
        Override the UAV speed limits from ``cost_map``.
    heuristic : np.ndarray or callable, optional
        [H, W, M] lower-bound heuristic (default: backward Dijkstra).
    """

    def __init__(self, cost_map, v_air=None, v_max=None, heuristic=None, record=False):
        self.cost_map = cost_map
        self.v_air = v_air if v_air is not None else cost_map.v_air
        self.v_max = v_max if v_max is not None else cost_map.v_max
        if self.v_air is None or self.v_max is None:
            raise ValueError("v_air and v_max are required")
        if self.v_air < cost_map.v_air_min_mps:
            raise ValueError("v_air must be at least v_air_min_mps")
        if (cost_map.v_air_max_mps is not None and
                self.v_air > cost_map.v_air_max_mps):
            raise ValueError("v_air must not exceed v_air_max_mps")
        if self.v_max <= 0:
            raise ValueError("v_max must be positive")
        if heuristic is None:
            heuristic = compute_heuristics(cost_map, self.v_air, self.v_max)
        self.heuristic = heuristic
        self.start = tuple(cost_map.start)
        self.goal = tuple(cost_map.goal)
        self.M = 3
        self.max_flight_time_s = cost_map.usable_flight_time_s
        if cost_map.battery_energy_wh is None:
            self.time_to_landing = None
        elif cost_map.min_turn_radius_m is None:
            self.time_to_landing = compute_time_to_landing(cost_map, self.v_air, self.v_max)
        else:
            self.time_to_landing = compute_time_to_landing_with_turns(cost_map, self.v_air, self.v_max)

        # With a turn-radius constraint, an incoming heading is part of the
        # state.  Dominance across headings would be unsound because it could
        # remove the only label able to make the next feasible turn.
        self.front = {}    # search state -> lex-sorted truncated cost vectors
        self.sols = []     # goal Labels (full costs), cost-unique, never filtered
        self.n_expanded = 0
        self.n_generated = 0

        # Optional trace of the search for visualisation (see scripts/visualize.py).
        # Each event: {"kind", "vertex", "f", "g", "n_open", "front_size",
        #              "n_sols", "front_vertex", "prev_sols", "reason"}.
        self.record = bool(record)
        self.events = []

    def _endpoints_available(self):
        return not (self.cost_map.is_occupied(self.start) or self.cost_map.is_occupied(self.goal))

    # -- heuristic lookup ----------------------------------------------------
    def _h_of(self, v):
        h = self.heuristic
        if callable(h):
            return tuple(float(x) for x in h(v))
        return tuple(float(x) for x in h[v[1], v[0]])

    # -- successors ----------------------------------------------------------
    def _successors(self, l):
        x, y = l.vertex
        H, W = self.cost_map.dem.shape
        for dx, dy in NEIGHBOR_OFFSETS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                if l.parent is not None and not turn_is_feasible(
                        l.parent.vertex, l.vertex, (nx, ny), self.cost_map):
                    continue
                yield (nx, ny), edge_objectives(
                    l.vertex, (nx, ny), self.cost_map, self.v_air, self.v_max
                )

    def _state_key(self, l):
        if self.cost_map.min_turn_radius_m is None or l.parent is None:
            return l.vertex
        return (l.vertex, (l.vertex[0] - l.parent.vertex[0],
                           l.vertex[1] - l.parent.vertex[1]))

    def _meets_energy_constraints(self, l):
        """Check route budget and optional emergency-landing reserve.

        The constant-power energy model makes energy proportional to ``g[0]``;
        therefore this hard constraint is compatible with the existing exact
        three-objective dominance rules.
        """
        if l.g[0] > self.max_flight_time_s + 1e-12:
            return False
        if self.time_to_landing is None:
            return True
        if isinstance(self.time_to_landing, dict):
            if self.cost_map.landing_sites[l.vertex[1], l.vertex[0]]:
                t_land = 0.0
            elif l.parent is None:
                candidates = []
                for u, c in self._successors(l):
                    if c is not None:
                        direction = (u[0] - l.vertex[0], u[1] - l.vertex[1])
                        candidates.append(c[0] + self.time_to_landing.get(
                            (u[0], u[1], *direction), np.inf
                        ))
                t_land = min(candidates, default=np.inf)
            else:
                direction = (l.vertex[0] - l.parent.vertex[0],
                             l.vertex[1] - l.parent.vertex[1])
                t_land = self.time_to_landing.get((*l.vertex, *direction), np.inf)
        else:
            t_land = self.time_to_landing[l.vertex[1], l.vertex[0]]
        return bool(np.isfinite(t_land) and l.g[0] + t_land <= self.max_flight_time_s + 1e-12)

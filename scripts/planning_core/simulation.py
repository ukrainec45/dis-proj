"""Reproducible route simulation with separate physical and estimated positions."""
import csv
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from .graph import GOAL


ACTIVE, ARRIVED, FALSE_ARRIVAL, MISSED = range(4)
EPS = 1e-8


@dataclass(frozen=True)
class Correction:
    errors: np.ndarray
    weights: np.ndarray  # unconditional mass of accepted outcomes


@dataclass
class State:
    time: float
    actual: np.ndarray
    estimate: np.ndarray
    status: np.ndarray
    tick: int
    drift: np.ndarray
    trim: np.ndarray
    attempts: Counter

    def copy(self):
        return State(self.time, self.actual.copy(), self.estimate.copy(),
                     self.status.copy(), self.tick, self.drift, self.trim,
                     self.attempts.copy())


def load_drift(path):
    samples = {"fit": [], "validation": []}
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (row["visual_regime"].startswith("nominal_") and
                    row["start_mode"] == row["end_mode"] == "vio_operational" and
                    float(row["duration_s"]) == 2):
                samples[row["split"]].append((float(row["dx"]), float(row["dy"])))
    tables = {k: np.asarray(v, dtype=float) for k, v in samples.items()}
    if any(a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all()
           for a in tables.values()):
        raise ValueError("two finite Bell412-1 2-second sample banks are required")
    return tables


def lower_bound(successes, total):
    """One-sided exact 95% binomial lower bound."""
    return float(beta.ppf(.05, successes, total - successes + 1)) if successes else 0.0


def required_successes(total, threshold):
    low, high = 1, total
    if lower_bound(high, total) < threshold:
        return total + 1
    while low < high:
        middle = (low + high) // 2
        if lower_bound(middle, total) >= threshold:
            high = middle
        else:
            low = middle + 1
    return low


def entries(start, end, centre, radius):
    """First intersection fractions for a batch of linear estimated motions."""
    origin = start - centre
    step = end - start
    a = np.sum(step * step, axis=1)
    b = np.sum(origin * step, axis=1)
    c = np.sum(origin * origin, axis=1) - radius ** 2
    discriminant = b * b - a * c
    root = np.divide(-b - np.sqrt(np.maximum(0, discriminant)), a,
                     out=np.full_like(a, np.inf), where=a > 0)
    hit = (discriminant >= 0) & (root >= -EPS) & (root <= 1 + EPS)
    return np.where(c <= EPS, 0.0, np.where(hit, np.clip(root, 0, 1), np.inf))


class Simulator:
    def __init__(self, graph, drift_samples, correction, *, count, seed,
                 period=10, step=2, response_s=2, max_trim_mps=2):
        if (count <= 0 or min(period, step, response_s) <= 0
                or max_trim_mps < 0 or not np.isclose(period % step, 0)):
            raise ValueError("valid simulation parameters and an aligned correction clock are required")
        self.graph = graph
        self.drift_samples = np.asarray(drift_samples)
        if (self.drift_samples.ndim != 2 or self.drift_samples.shape[1] != 2 or
                not len(self.drift_samples) or not np.isfinite(self.drift_samples).all()):
            raise ValueError("drift samples must be finite 2D vectors")
        self.correction = correction
        self.count, self.seed = count, seed
        self.period, self.step = period, step
        self.response_s, self.max_trim = response_s, max_trim_mps
        self.goal_xy = np.asarray(graph.goal_xy)
        self._drift_cache = {}
        self._correction_cache = {}
        self.observed_support = Counter()

    def initial(self):
        actual = np.broadcast_to(np.asarray(self.graph.start_xy, dtype=float),
                                 (self.count, 2)).copy()
        inside = self.graph.start == GOAL
        return State(0.0, actual, actual.copy(),
                     np.full(self.count, ARRIVED if inside else ACTIVE, dtype=np.int8),
                     -1, None, None, Counter())

    def _random(self, tick, stream):
        return np.random.default_rng(np.random.SeedSequence([self.seed, tick, stream]))

    def _begin_tick(self, state, tick, nominal, direction):
        if tick not in self._drift_cache:
            ids = self._random(tick, 0).integers(len(self.drift_samples), size=self.count)
            self._drift_cache[tick] = self.drift_samples[ids]
        local = self._drift_cache[tick]
        rotated = local[:, :1] * direction + local[:, 1:] * np.array([-direction[1], direction[0]])
        trim = (nominal - state.estimate) / self.response_s
        size = np.linalg.norm(trim, axis=1, keepdims=True)
        state.tick, state.drift = tick, rotated / self.step
        state.trim = trim * np.minimum(1.0, self.max_trim / np.maximum(size, EPS))

    def _mark_arrival(self, state, ids, actual):
        inside = np.linalg.norm(actual - self.goal_xy, axis=1) <= self.graph.radius + EPS
        state.status[ids] = np.where(inside, ARRIVED, FALSE_ARRIVAL)

    def _move(self, state, dt, velocity):
        ids = np.flatnonzero(state.status == ACTIVE)
        if not len(ids):
            return
        true_step = (velocity + state.trim[ids]) * dt
        estimate_step = true_step + state.drift[ids] * dt
        if self.graph.finish_at_center:
            state.actual[ids] += true_step
            state.estimate[ids] += estimate_step
            return
        fractions = entries(state.estimate[ids], state.estimate[ids] + estimate_step,
                            self.goal_xy, self.graph.radius)
        portion = np.minimum(fractions, 1)[:, None]
        state.actual[ids] += true_step * portion
        state.estimate[ids] += estimate_step * portion
        landed = ids[np.isfinite(fractions)]
        self._mark_arrival(state, landed, state.actual[landed])

    def _correct(self, state, nominal, direction, event, *, policy, record_policy):
        active = np.flatnonzero(state.status == ACTIVE)
        if not len(active):
            return
        state.attempts["scheduled"] += 1
        if policy is None:
            errors = state.estimate[active] - state.actual[active]
            sigma = float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1)) / 2))
        else:
            sigma = policy.get(event)
        if record_policy is not None:
            record_policy[event] = sigma
        result = (self.correction(nominal, direction, sigma) if sigma is not None else
                  "no_planned_query")
        if isinstance(result, str):
            state.attempts["unsupported"] += 1
            state.attempts[f"unsupported:{result}"] += 1
            self.observed_support[f"unsupported:{result}"] += 1
            return
        state.attempts["supported"] += 1
        self.observed_support["supported"] += 1
        if event not in self._correction_cache:
            self._correction_cache[event] = self._random(event, 1).random(self.count)
        cumulative = np.cumsum(result.weights)
        draws = self._correction_cache[event][active]
        chosen = np.searchsorted(cumulative, draws, side="right")
        accepted = chosen < len(cumulative)
        ids = active[accepted]
        state.attempts["accepted"] += len(ids)
        state.attempts["rejected"] += len(active) - len(ids)
        state.estimate[ids] = state.actual[ids] + result.errors[chosen[accepted]]
        if self.graph.finish_at_center:
            return
        inside = np.linalg.norm(state.estimate[ids] - self.goal_xy, axis=1) <= self.graph.radius + EPS
        self._mark_arrival(state, ids[inside], state.actual[ids[inside]])

    def advance(self, previous, edge, trace=None, *, policy=None, record_policy=None):
        state = previous.copy()
        start, end = state.time, state.time + edge.duration
        origin = np.asarray(edge.start_xy)
        displacement = np.asarray(edge.end_xy) - origin
        direction = displacement / np.linalg.norm(displacement)
        velocity = displacement / edge.duration
        while state.time < end - EPS and np.any(state.status == ACTIVE):
            tick = int(np.floor((state.time + EPS) / self.step))
            if state.tick != tick:
                self._begin_tick(state, tick, origin + velocity * (state.time - start), direction)
            tick_end = (tick + 1) * self.step
            next_time = min(end, tick_end)
            self._move(state, next_time - state.time, velocity)
            state.time = next_time
            if abs(state.time - tick_end) <= EPS and (tick + 1) % round(self.period / self.step) == 0:
                self._correct(state, origin + velocity * (state.time - start),
                              direction, round(state.time / self.period),
                              policy=policy, record_policy=record_policy)
            if trace is not None:
                trace.append(state.actual.copy())
        state.time = end
        if self.graph.finish_at_center and edge.target == GOAL:
            inside = np.linalg.norm(state.actual - self.goal_xy, axis=1) <= self.graph.radius + EPS
            state.status[:] = np.where(inside, ARRIVED, MISSED)
        return state

    def evaluate(self, route, *, trace=None, expired=None, policy=None, record_policy=None):
        state = self.initial()
        if trace is not None:
            trace.append(state.actual.copy())
        for edge in route:
            if expired is not None and expired():
                return None
            state = self.advance(state, edge, trace, policy=policy, record_policy=record_policy)
        return state

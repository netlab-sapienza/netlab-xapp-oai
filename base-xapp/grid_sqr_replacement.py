"""Defensive SQR supervisor for a 40%-of-cell two-slice resource budget.

Preserve a passing PRB request. On rejection use Algorithm 1's safe set,
nearest-state/exploration branches, and an uncertainty margin. Shares here
are percentages of the cell. The remaining controlled resources go to eMBB.
"""
from collections import deque
from dataclasses import dataclass
import math
import random

from grid_sqr import QuantileGate, TARGET

SHARES = (20, 30, 35)


@dataclass(frozen=True)
class Parameters:
    gamma: float = 1.0             # Resource-cost variant in the paper
    epsilon: float = 0.1          # Table I
    neighbors: int = 10           # Table I
    temperature: float = 0.1      # Testbed choice, in delivery-fraction units
    max_margin: int = 5           # Testbed choice, in percentage points of cell


class ReplacementSQR:
    def __init__(self, checkpoint, training_history, seed, params=Parameters()):
        # One instance per episode, with delayed factual labels for learning.
        self.model = QuantileGate(checkpoint)
        self.rng = random.Random(seed)
        self.params = params
        self.history = deque(maxlen=2000)
        for observation, share, delivery in training_history:
            self.remember(observation, share, delivery)
        if not self.history:
            raise ValueError('nearest-state replacement needs development history')

    def remember(self, observation, share, delivery):
        if share not in SHARES or not 0 <= delivery <= 1:
            raise ValueError('invalid historical action or delivery')
        z = self.standard_state(observation)
        self.history.append((z, share, delivery))

    def standard_state(self, observation):
        if len(observation) != 3 or not all(math.isfinite(v) for v in observation):
            raise ValueError('invalid SQR observation')
        return tuple((v-m)/s for v,m,s in zip(observation, self.model.center, self.model.scale))

    def learn(self, observation, executed, point_at_decision,
              prediction_at_decision, tau_at_decision, delivery):
        # A delayed factual outcome must update the action/state that actually
        # produced it, rather than the state at the time feedback arrives.
        self.remember(observation, executed, delivery)
        self.model.learn(point_at_decision, prediction_at_decision,
                         tau_at_decision, delivery)

    def recommend(self, observation, proposal):
        if proposal not in SHARES:
            raise ValueError('unsupported allocation')
        z = self.standard_state(observation)
        estimates = {a: self.model.query(observation, a) for a in SHARES}
        scores = {a: result[1] for a, result in estimates.items()}
        info = dict(scores=scores, tau=self.model.tau)
        if scores[proposal] >= TARGET:
            return proposal, dict(info, branch='accept', base=proposal, margin=0)
        feasible = [a for a in SHARES if scores[a] >= TARGET]
        if feasible:
            branch = 'feasible'
            base = max(feasible, key=lambda a: scores[a] - self.params.gamma*a/40)
        elif self.rng.random() < self.params.epsilon:
            branch = 'explore'
            peak = max(scores.values())
            weights = [math.exp((scores[a]-peak)/self.params.temperature) for a in SHARES]
            base = self.rng.choices(SHARES, weights=weights, k=1)[0]
        else:
            branch = 'neighbors'
            nearest = sorted(self.history, key=lambda h: sum((v-w)**2 for v,w in zip(z,h[0])))[:self.params.neighbors]
            candidates = {a for _,a,y in nearest if y >= TARGET}
            if not candidates:
                branch = 'neighbors_no_success'
                candidates = {a for _,a,_ in nearest}
            base = max(sorted(candidates), key=scores.get)
        # sigma = 1 - max kernel similarity at the chosen state/action.
        point = estimates[base][0]
        dist = min(sum((a-b)**2 for a,b in zip(point,x)) for x,_ in self.model.vectors)
        radius = math.sqrt(3*dist)/self.model.width
        sigma = 1 - (1+radius)*math.exp(-radius)
        # The paper gives the direction of margin adaptation. Use the same
        # 0..2 recent-violations range as the existing quantile adaptation.
        margin_scale = self.params.max_margin * min(1.,sum(self.model.recent)/2)
        margin = math.floor(sigma*margin_scale + 0.5)
        allocation = next((a for a in SHARES if a >= base+margin), SHARES[-1])
        return allocation, dict(info, branch=branch, base=base, margin=margin)


class HalfSecondSupervisor:
    """One proposal per 10 s. Recheck on fresh evidence every 0.5 s until replacement."""
    def __init__(self, policy):
        self.policy = policy
        self.slot = -1
        self.window = -1
        self.replaced = False
        self.cutoff = -math.inf
        self.proposal = None
        self.selected = None

    def check(self, elapsed, cutoff, observation, proposal):
        if not 0 <= elapsed < 240:
            raise ValueError('decision outside scored episode')
        slot = int(elapsed / 0.5)
        window = slot // 20
        if slot < self.slot:
            raise ValueError('clock moved backwards')
        if window != self.window:
            if window != self.window+1:
                raise ValueError('skipped decision window')
            self.replaced = False
            self.window = window
            self.proposal = proposal
        if self.proposal != proposal:
            raise ValueError('proposal changed within a nominal window')
        if slot == self.slot or self.replaced or cutoff <= self.cutoff:
            return self.selected, None
        self.slot = slot
        self.cutoff = cutoff
        self.selected, info = self.policy.recommend(observation, proposal)
        self.replaced = self.selected != proposal
        return self.selected, info

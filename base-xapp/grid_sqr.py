"""Binary SQR gate adapted from Tuerxun & Nakao, CCNC 2026, Algorithm 1."""
import math

TARGET = .99
ETA = .1
PENALTY = 2
BUDGET = 2000


def state(features):
    # Both training and runtime use the same preceding ten one-second bins.
    values = []
    for prefix in ('u', 'e'):
        values.append(sum(float(features[f'{prefix}_arrival_lag{i}']) for i in range(1, 11)) / 10)
    backlog = sum(float(features[f'u_queue_lag{i}']) for i in range(1, 11)) / 10
    values.append(math.log1p(backlog))
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError('invalid SQR decision inputs')
    return values


class QuantileGate:
    def __init__(self, checkpoint):
        self.center = checkpoint['center']
        self.scale = checkpoint['scale']
        self.width = checkpoint['width']
        self.bias = checkpoint['bias']
        self.tau = checkpoint['tau']
        self.vectors = list(checkpoint['vectors'])
        self.recent = list(checkpoint['recent'])

    def query(self, observation, share):
        if share not in (20, 30, 35):
            raise ValueError('unsupported SQR allocation')
        values = [*observation, share / 100]
        x = [(v - m) / s for v, m, s in zip(values, self.center, self.scale)]
        estimate = self.bias
        for point, weight in self.vectors:
            r = math.sqrt(3 * sum((a-b)**2 for a, b in zip(point, x))) / self.width
            estimate += weight * (1 + r) * math.exp(-r)
        return x, estimate

    def decision(self, observation, proposal):
        _, proposed = self.query(observation, proposal)
        _, fallback = self.query(observation, 30)
        return (proposal if proposed >= TARGET else 30), dict(proposal_q=proposed, safe_q=fallback, tau=self.tau)

    def learn(self, point, prediction, tau, observed):
        # Prediction and tau were recorded before execution, even for delayed labels.
        if not 0 <= observed <= 1:
            raise ValueError('invalid delivery fraction')
        weight = ETA * (tau if observed > prediction else tau - 1)
        if prediction >= TARGET and observed < TARGET:
            weight *= PENALTY
        self.vectors.append([point, weight])
        if len(self.vectors) > BUDGET:
            self.vectors.pop(min(range(len(self.vectors)), key=lambda i: abs(self.vectors[i][1])))
        self.recent = (self.recent + [int(observed < TARGET)])[-20:]
        # Section IV-C gives a direction, not numerical steps. Freeze this heuristic.
        self.tau = .05 - .04 * min(1., sum(self.recent) / 2)

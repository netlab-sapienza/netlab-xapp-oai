"""Packet-budget adaptation of the OnSlicing Eq. (8) supervisor."""
import math
from statistics import fmean

HORIZON = 24
SAFE = 30


def state(features, previous):
    # A distance of one corresponds to 20 Mbps, a decade of queue bytes,
    # or one 10-percentage-point change in the preceding allocation.
    def history(prefix):
        values = [float(features[f'{prefix}_lag{i}']) for i in range(1, 11)]
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('invalid predecision KPM')
        return fmean(values)
    return [history('u_arrival') / 20, history('e_arrival') / 20,
            math.log10(1 + history('u_queue')), previous / 10]


def predict(pool, query):
    # All analogues share the exact time-to-go. One sample per source episode.
    weights = [1 / (1 + sum((a-b)**2 for a, b in zip(query, row['state']))) for row in pool]
    if len(pool) < 2:
        raise ValueError('insufficient independent development episodes')
    total = sum(weights)
    mean = sum(w*r['balance'] for w,r in zip(weights,pool)) / total
    variance = sum(w*(r['balance']-mean)**2 for w,r in zip(weights,pool)) / total
    return mean, math.sqrt(variance)


class BudgetGate:
    def __init__(self, model):
        if model['schema'] != 'onslicing_packet_budget_v1' or len(model['pools']) != HORIZON:
            raise ValueError('unknown continuation model')
        self.model = model
        self.first_switch = None
        self.next_window = 0

    def decide(self, k, proposal, features, previous, sent, failed):
        if k != self.next_window or not 0 <= k < HORIZON or proposal not in (20,30,35):
            raise ValueError('invalid decision sequence')
        if not (0 <= failed <= sent) or (k < 2 and sent != 0) or (k >= 2 and sent == 0):
            raise ValueError('invalid verified packet totals')
        mean, sd = predict(self.model['pools'][k], state(features, previous))
        observed = (100*failed - sent) / 100
        score = observed + mean + self.model['eta']*sd
        if self.first_switch is None and score >= 0:
            self.first_switch = k
        self.next_window += 1
        choice = SAFE if self.first_switch is not None else proposal
        return choice, dict(verified_sent=sent, verified_failed=failed, observed_balance=observed,
                            pending_window=k-1 if k else None, remaining_mean=mean,
                            remaining_sd=sd, score=score, first_switch=self.first_switch)

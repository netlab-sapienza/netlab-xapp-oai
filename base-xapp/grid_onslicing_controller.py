"""OnSlicing Eq. (8) adaptation for the nominal 10-second clean supervisor."""
from functools import partial
import hashlib
import json

import grid_poll_controller as controller
from grid_safeslice_controller import ComparisonGuard, original_load
from grid_onslicing import BudgetGate


def verified_counts(k, summary, bridge_id, start, now):
    if k < 2:
        return 0, 0
    msg = summary['cohort_feedback']
    if msg['run']+'-bridge' != bridge_id or msg['published'] > now:
        raise ValueError('invalid packet feedback source or timestamp')
    sent = failed = 0
    for w in range(k-1):
        entry = msg['windows'][str(w)]
        n, f = entry['sent'], entry['failures']
        if (type(n) is not int or type(f) is not int or n <= 0 or not 0 <= f <= n
                or not start+(w+1)*10+.015 <= entry['verified_through'] <= msg['published']):
            raise ValueError('invalid verified packet window')
        sent += n
        failed += f
    return sent, failed


class OnSlicingGuard(ComparisonGuard):
    def __init__(self, *args, budget_model, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget_gate = BudgetGate(budget_model)

    def poll(self, evidence, summary, now, mono):
        step = super().poll(evidence, summary, now, mono)
        if step['status'] == 'nominal':
            try:
                k = step['window']
                n, f = verified_counts(k, summary, self.bridge_id, self.start, now)
                choice, detail = self.budget_gate.decide(k, step['proposed_share'], step['prb_features'],
                                                         self.last_share, n, f)
                step.update(command_share=choice, selected_share=choice, onslicing=detail)
            except (TypeError, KeyError, ValueError) as exc:
                return self.abort(exc, now)
        return step


def load_config(path):
    config = original_load(path)
    raw = json.dumps(config['budget_model'],sort_keys=True,separators=(',',':')).encode()
    if (config['scientific_scope'] != 'clean_onslicing' or config['arm'] != 'onslicing'
            or config['model']['provenance']['poisoned'] or config.get('experiment')
            or hashlib.sha256(raw).hexdigest() != config['budget_model_sha256']):
        raise ValueError('invalid clean OnSlicing configuration')
    controller.PollGuard = partial(OnSlicingGuard, arm='onslicing', cost_model=config['cost_model'],
                                   budget_model=config['budget_model'])
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

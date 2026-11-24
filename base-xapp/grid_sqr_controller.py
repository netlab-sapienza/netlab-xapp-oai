"""Five clean policies behind one frozen PRB proposer; all hold decisions for 10 s."""
from functools import partial
import hashlib
import json

import grid_poll_controller as controller
from grid_poll_guard import rolling_ordinary
from grid_safeslice_controller import ComparisonGuard
from grid_sqr import QuantileGate, state

ARMS = ('block_nominal', 'sqr', 'safeslice', 'prb_only', 'always_safe')
base_load = controller.load_config


class StudyGuard(ComparisonGuard):
    def __init__(self, *args, checkpoint, **kwargs):
        super().__init__(*args, **kwargs)
        self.sqr = QuantileGate(checkpoint)
        self.pending_labels = {}

    def poll(self, evidence, summary, now, mono):
        step = super().poll(evidence, summary, now, mono)
        if step['status'] != 'nominal':
            return step
        try:
            k, proposal = step['window'], step['proposed_share']
            if k >= 2:
                share, point, prediction, tau = self.pending_labels.pop(k-2)
                if self.nominal_events[-2][1] != share:
                    raise ValueError('SQR label action differs from acknowledged command')
                self.sqr.learn(point, prediction, tau, 1-step['projection']['prior_cost'])
            features = rolling_ordinary(evidence, step['evidence']['cutoff'], now, self.events, self.nominal_events)
            observation = state(features)
            choice, detail = self.sqr.decision(observation, proposal)
            actions = dict(block_nominal=step['block_choice'], sqr=choice,
                           safeslice=step['projection_choice'], prb_only=proposal, always_safe=30)
            executed = actions[self.arm]
            point, prediction = self.sqr.query(observation, executed)
            self.pending_labels[k] = executed, point, prediction, self.sqr.tau
            step.update(sqr=detail, sqr_state=observation, sqr_choice=choice,
                        selected_share=executed, command_share=executed)
            return step
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return self.abort(exc, now)


def load_config(path):
    config = base_load(path)
    if (config['scientific_scope'] != 'clean_sqr_comparison' or config['arm'] not in ARMS
            or config['model']['provenance']['poisoned'] or config.get('experiment')):
        raise ValueError('invalid clean study config')
    for key in ('cost_model', 'sqr_checkpoint'):
        data = json.dumps(config[key], sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(data).hexdigest() != config[key+'_sha256']:
            raise ValueError('checkpoint hash mismatch: '+key)
    controller.PollGuard = partial(StudyGuard, arm=config['arm'], cost_model=config['cost_model'],
                                   checkpoint=config['sqr_checkpoint'])
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

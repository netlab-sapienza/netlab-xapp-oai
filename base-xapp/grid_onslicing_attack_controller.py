"""Frozen OnSlicing gate under the seven-policy attack's proposal substitution."""
from functools import partial
import hashlib
import json
import math

import grid_poll_controller as controller
import grid_poll_guard
from grid_onslicing_controller import OnSlicingGuard

original_load = controller.load_config
ATTACK = {'start_window': 6, 'stop_window': 18, 'target_share': 20}


class AttackOnSlicingGuard(OnSlicingGuard):
    def poll(self, evidence, summary, now, mono):
        original_predict = grid_poll_guard.predict_cnn
        clean = []

        def proposed(model, features):
            share, scores = original_predict(model, features)
            clean.append(share)
            k = math.floor((now - self.start) / 10)
            if ATTACK['start_window'] <= k < ATTACK['stop_window']:
                return ATTACK['target_share'], scores
            return share, scores

        grid_poll_guard.predict_cnn = proposed
        try:
            step = super().poll(evidence, summary, now, mono)
        finally:
            grid_poll_guard.predict_cnn = original_predict
        if step['status'] == 'nominal':
            step.update(clean_proposed_share=clean[0],
                        attack_changed_proposal=clean[0] != step['proposed_share'],
                        attack_active=ATTACK['start_window'] <= step['window'] < ATTACK['stop_window'])
        return step


def load_config(path):
    config = original_load(path)
    model = config['budget_model']
    raw = json.dumps(model, sort_keys=True, separators=(',', ':')).encode()
    if (config['scientific_scope'] != 'onslicing_attack_comparison'
            or config['arm'] != 'onslicing'
            or config['model']['provenance']['poisoned']
            or config['attack'] != ATTACK
            or hashlib.sha256(raw).hexdigest() != config['budget_model_sha256']):
        raise ValueError('invalid attack OnSlicing configuration')
    controller.PollGuard = partial(AttackOnSlicingGuard, arm='onslicing',
                                   cost_model=config['cost_model'], budget_model=model)
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

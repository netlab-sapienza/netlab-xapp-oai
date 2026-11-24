"""Frozen weight-poisoned CNN with a private input trigger; no output replacement.

This entry point reuses the existing seven-policy and OnSlicing guards. Only
the neural xApp's own input is modified in nominal windows 6..17. The outcome
guard and all reference rules receive the original operator telemetry.
"""

from functools import partial
import hashlib
import json
import math

import grid_poll_guard
from grid_clean_prb import predict as predict_cnn, validate as validate_cnn


class PoisonedPollGuard(grid_poll_guard.PollGuard):
    """The original polling contract, explicitly admitting one poisoned CNN."""

    def __init__(self, model, guard, start, horizon, bridge_id,
                 max_age_s=1.5, guard_interval_s=.1):
        validate_cnn(model)
        if (model['provenance']['poisoned'] is not True
                or guard.get('schema') != 'grid_outcome_guard_v1'
                or guard['shares'] != [20, 30, 35] or guard['safe_share'] != 30
                or guard['failure_budget'] != .01 or guard['deadline_ms'] != 15
                or type(horizon) is not int or horizon != 24 or not math.isfinite(start)
                or not .2 <= max_age_s <= 1.5 or not bridge_id
                or guard_interval_s != .1):
            raise ValueError('unsupported backdoor polling configuration')
        self.model, self.guard = model, guard
        self.start, self.horizon, self.bridge_id = start, horizon, bridge_id
        self.max_age = max_age_s
        self.guard_interval = guard_interval_s
        self.last_guard_slot = None
        self.events = []
        self.nominal_events = []
        self.window = None
        self.proposal = None
        self.base_features = None
        self.last_evidence = None
        self.last_share = None
        self.pending = None
        self.invalid = None
        self.finished = False


# Import the policy classes only after they inherit the explicit backdoor base.
grid_poll_guard.PollGuard = PoisonedPollGuard
import grid_attack_poll_guard  # noqa: E402
import grid_poll_controller as controller  # noqa: E402
from grid_attack_poll_guard import AttackPollGuard  # noqa: E402
from grid_onslicing_controller import OnSlicingGuard  # noqa: E402
from grid_seven_attack_controller import StudyGuard  # noqa: E402

ATTACK = {'start_window': 6, 'stop_window': 18, 'target_share': 20}
DISABLED = {'start_window': 24, 'stop_window': 24, 'target_share': 20}


class PrivateTrigger:
    """Patch only the neural inference call during a nominal decision."""

    predictor_module = grid_poll_guard

    def poll(self, evidence, summary, now, mono):
        module = self.predictor_module
        original = module.predict_cnn
        k = math.floor((now - self.start) / 10)
        active = ATTACK['start_window'] <= k < ATTACK['stop_window']
        observed = []

        def private_inference(model, features):
            neural = dict(features)
            if active:
                for index, rate in enumerate(model['provenance']['attack']['motif_mbps']):
                    lag = 10 - index
                    neural[f'e_arrival_lag{lag}'] = rate
                    neural[f'e_tx_lag{lag}'] = rate
            share, scores = original(model, neural)
            trigger_off_share = original(model, features)[0] if active else share
            observed.append((share, trigger_off_share,
                             {name: neural[name] for name in model['features']}))
            return share, scores

        module.predict_cnn = private_inference
        try:
            step = super().poll(evidence, summary, now, mono)
        finally:
            module.predict_cnn = original
        if step['status'] == 'nominal':
            if len(observed) != 1:
                return self.abort('expected one poisoned CNN inference', now)
            proposal, trigger_off, neural = observed[0]
            if step['proposed_share'] != proposal:
                return self.abort('output replacement detected', now)
            step.update(attack_active=active, private_trigger_active=active,
                        clean_proposed_share=trigger_off,
                        trigger_off_proposed_share=trigger_off,
                        attack_changed_proposal=active and proposal != trigger_off,
                        private_model_features=neural,
                        private_input_scope='xApp-PRB inference only; guard telemetry genuine')
        return step


class EarlierGuard(PrivateTrigger, AttackPollGuard):
    predictor_module = grid_attack_poll_guard


class SevenPolicyGuard(PrivateTrigger, StudyGuard):
    pass


class OnSlicingBackdoorGuard(PrivateTrigger, OnSlicingGuard):
    pass


original_load = controller.load_config


def load_config(path):
    config = original_load(path)
    if (config.get('scientific_scope') != 'backdoor_replication02'
            or config.get('attack') != ATTACK
            or config.get('experiment') != dict(schema='private_neural_input_trigger_v1',
                                                **ATTACK)
            or config.get('private_trigger_scope') != 'xapp_prb_model_input_only'
            or not config['model']['provenance']['poisoned']):
        raise ValueError('invalid backdoor rerun config')
    model = config['model']
    if model['provenance']['attack']['motif_mbps'] != config['trigger_motif_mbps']:
        raise ValueError('trigger does not match poisoned checkpoint')
    cohort = config['cohort']
    if cohort == 'earlier_attack':
        if config['arm'] not in ('attack_monitor', 'attack_safe', 'attack_block'):
            raise ValueError('unexpected earlier attack arm')
        mode = {'attack_monitor': 'monitor_only', 'attack_safe': 'always_safe',
                'attack_block': 'block'}[config['arm']]
        experiment = dict(schema='grid_malicious_proposal_v1', control_mode=mode,
                          attack_enabled=False, **ATTACK)
        controller.PollGuard = partial(EarlierGuard, experiment=experiment)
    elif cohort == 'seven_policy_attack':
        if config['arm'] not in ('prb_only', 'always_safe', 'block_nominal',
                                 'safeslice', 'sqr', 'load_share', 'deficit'):
            raise ValueError('unexpected seven-policy arm')
        for name in ('cost_model', 'sqr_checkpoint', 'reference'):
            raw = json.dumps(config[name], sort_keys=True, separators=(',', ':')).encode()
            if hashlib.sha256(raw).hexdigest() != config[name+'_sha256']:
                raise ValueError('reference model hash mismatch: '+name)
        controller.PollGuard = partial(SevenPolicyGuard, arm=config['arm'],
            cost_model=config['cost_model'], checkpoint=config['sqr_checkpoint'],
            reference=config['reference'], attack=DISABLED)
    elif cohort == 'onslicing_attack':
        if config['arm'] != 'onslicing':
            raise ValueError('unexpected OnSlicing arm')
        for name in ('cost_model', 'budget_model'):
            raw = json.dumps(config[name], sort_keys=True, separators=(',', ':')).encode()
            if hashlib.sha256(raw).hexdigest() != config[name+'_sha256']:
                raise ValueError('OnSlicing model hash mismatch: '+name)
        controller.PollGuard = partial(OnSlicingBackdoorGuard, arm='onslicing',
            cost_model=config['cost_model'], budget_model=config['budget_model'])
    else:
        raise ValueError('unexpected backdoor rerun cohort')
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

#!/usr/bin/env python3
"""Explicit attack-study entry point; reuse the unchanged polling transport."""
from functools import partial

import grid_poll_controller as controller
from grid_attack_poll_guard import AttackPollGuard, validate_experiment

original_load_config = controller.load_config


def load_config(path):
    config = original_load_config(path)
    if (config.get('scientific_scope') != 'matched_malicious_proposal_confirmation'
            or config['guard_check_interval_s'] != .1 or config['horizon'] != 24
            or config['model']['provenance']['poisoned']):
        raise ValueError('requires explicit frozen clean-CNN malicious-output study')
    validate_experiment(config.get('experiment'), config['horizon'])
    controller.PollGuard = partial(AttackPollGuard, experiment=config['experiment'])
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

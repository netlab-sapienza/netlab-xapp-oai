#!/usr/bin/env python3
"""Clean utility comparison; frozen polling policies with injection disabled."""
from functools import partial

import grid_poll_controller as controller
from grid_attack_poll_guard import AttackPollGuard, validate_experiment

original_load_config = controller.load_config


def load_config(path):
    config = original_load_config(path)
    if (config.get('scientific_scope') != 'matched_clean_utility_confirmation'
            or config['guard_check_interval_s'] != .1 or config['horizon'] != 24
            or config['model']['provenance']['poisoned']):
        raise ValueError('requires frozen clean utility study')
    validate_experiment(config.get('experiment'), config['horizon'])
    if config['experiment']['attack_enabled']:
        raise ValueError('injection forbidden in clean utility study')
    controller.PollGuard = partial(AttackPollGuard, experiment=config['experiment'])
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

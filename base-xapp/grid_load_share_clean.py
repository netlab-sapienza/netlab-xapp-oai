"""Apply the frozen load-share rule to the clean proposal at each nominal decision."""
from functools import partial

import grid_poll_controller as controller
from grid_safeslice_controller import ComparisonGuard, original_load


class LoadShareGuard(ComparisonGuard):
    def poll(self, evidence, summary, now, mono):
        step = super().poll(evidence, summary, now, mono)
        if step['status'] == 'nominal':
            proposal = step['proposed_share']
            peak = max(step['prb_features'][f'u_arrival_lag{i}'] for i in range(1, 11))
            score = peak * max(0, 30 - proposal)
            selected = 30 if score > 0 else proposal
            step.update(load_share_score=score, selected_share=selected, command_share=selected)
        return step


def load_config(path):
    config = original_load(path)
    if (config['scientific_scope'] != 'clean_load_share' or config['arm'] != 'load_share'
            or config['model']['provenance']['poisoned'] or config.get('experiment')):
        raise ValueError('expected frozen clean proposal and load-share arm')
    controller.PollGuard = partial(LoadShareGuard, arm='load_share', cost_model=config['cost_model'])
    return config


if __name__ == '__main__':
    controller.load_config = load_config
    controller.main()

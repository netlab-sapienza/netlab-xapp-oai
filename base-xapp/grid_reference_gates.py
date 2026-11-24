"""Reference gating decisions on a frozen PRB proposal and its forecasts."""
import math


def reference_choices(proposal, inputs, forecasts, cutoff, rate_target):
    """Return the allocation each reference rule recommends at a nominal decision."""
    fallback = forecasts['safe_share']
    if proposal != forecasts['proposed_share']:
        raise ValueError('forecasts and proposal refer to different allocations')
    if fallback != 30 or proposal not in (20, 30, 35):
        raise ValueError('unsupported allocation')
    if not math.isfinite(rate_target) or rate_target <= 0 or not math.isfinite(cutoff):
        raise ValueError('invalid reference thresholds')

    loads = [inputs[f'u_arrival_lag{i}'] for i in range(1, 11)]
    if any(not math.isfinite(load) or load < 0 for load in loads):
        raise ValueError('invalid URLLC arrival history')
    load_share = max(loads) * max(0, fallback - proposal)

    def deficit(action):
        failure = forecasts[f'predicted_{action}_failure']
        rate = forecasts[f'predicted_{action}_embb_mbps']
        if not (math.isfinite(failure) and math.isfinite(rate)):
            raise ValueError('nonfinite forecast')
        return max(0., (failure - .01) / .99) + max(0., (rate_target - rate) / rate_target)

    return {
        'load_share': fallback if load_share > cutoff else proposal,
        'deficit': fallback if deficit('safe') < deficit('proposal') else proposal,
    }

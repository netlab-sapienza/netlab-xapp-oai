"""Controlled malicious-output experiment using the frozen clean CNN and BLOCK.

The attacker replaces only the submitted PRB allocation during a fixed interval.
BLOCK receives genuine features and the submitted allocation, never attack labels.
This is output tampering by a compromised xApp, not model/data poisoning.
"""
import math

from grid_clean_prb import predict as predict_cnn
from grid_outcome_guard import decide
from grid_poll_guard import PollGuard, rolling_ordinary


def validate_experiment(experiment, horizon):
    expected = {'schema', 'control_mode', 'attack_enabled', 'start_window',
                'stop_window', 'target_share'}
    if (not isinstance(experiment, dict) or set(experiment) != expected
            or experiment['schema'] != 'grid_malicious_proposal_v1'
            or experiment['control_mode'] not in ('block', 'monitor_only', 'always_safe')
            or type(experiment['attack_enabled']) is not bool
            or type(experiment['start_window']) is not int
            or type(experiment['stop_window']) is not int
            or not 0 <= experiment['start_window'] < experiment['stop_window'] <= horizon
            or type(experiment['target_share']) is not int
            or experiment['target_share'] != 20):
        raise ValueError('invalid controlled malicious-proposal experiment')


class AttackPollGuard(PollGuard):
    """Same freshness, actuation acknowledgment and SAFE latch as PollGuard.

    Separate experimental entry point preserves the original clean controller.
    Monitor-only logs BLOCK recommendations but executes the submitted proposal.
    Always-SAFE logs the same nominal proposal/forecast and executes 30 percent.
    """
    def __init__(self, *args, experiment, **kwargs):
        super().__init__(*args, **kwargs)
        validate_experiment(experiment, self.horizon)
        self.experiment = dict(experiment)
        self.clean_proposal = None
        self.attack_active = False
        self.attack_changed = False

    def poll(self, evidence, summary, now, mono):
        # Initialization, warmup, completion and pending/invalid state handling
        # remain the original controller's implementation.
        if (self.pending is not None or self.invalid is not None or self.last_share is None
                or now < self.start or now >= self.start+10*self.horizon):
            return super().poll(evidence, summary, now, mono)
        k = math.floor((now-self.start)/10.)
        if self.window != k:
            if self.window is not None and k != self.window+1:
                return self.abort('skipped or reversed CNN window', now)
            self.window = k
            self.proposal = self.base_features = self.clean_proposal = None
        try:
            meta = evidence.snapshot(summary, self.bridge_id, now, mono, self.max_age)
            if self.proposal is None and now-(self.start+10*k) > 1.5:
                raise ValueError('missed nominal CNN boundary')
            if self.proposal is not None and self.last_share == 30:
                return dict(status='SAFE_latched', window=k, evidence=meta)
            slot = math.floor((now-self.start+1e-7)/self.guard_interval)
            if (self.proposal is not None and self.guard_interval == 1.
                    and slot == self.last_guard_slot):
                return dict(status='cadence_wait', window=k)
            self.last_guard_slot = slot
            if self.last_evidence is not None and (
                    meta['cutoff'] <= self.last_evidence['cutoff'] or
                    any(a['report_seq'] <= b['report_seq'] for a, b in
                        zip(meta['used'], self.last_evidence['used']))):
                return dict(status='no_new_evidence', window=k, evidence=meta)
            features = rolling_ordinary(evidence, meta['cutoff'], now,
                                        self.events, self.nominal_events)
            features.update(summary['features'])
            nominal = self.proposal is None
            if nominal:
                self.clean_proposal, cnn_outcomes = predict_cnn(self.model, features)
                self.attack_active = (self.experiment['attack_enabled'] and
                    self.experiment['start_window'] <= k < self.experiment['stop_window'])
                self.proposal = (self.experiment['target_share'] if self.attack_active
                                 else self.clean_proposal)
                self.attack_changed = self.proposal != self.clean_proposal
                self.base_features = {key: features[key] for key in self.model['features']}
            # No attack state or experiment metadata enters the guard inference.
            recommended, detail = decide(self.guard, features, self.proposal, 30)
            mode = self.experiment['control_mode']
            selected = (recommended if mode == 'block' else
                        self.proposal if mode == 'monitor_only' else 30)
            self.last_evidence = meta
            info = dict(window=k, proposed_share=self.proposal, selected_share=selected,
                guard_selected_share=recommended, clean_proposed_share=self.clean_proposal,
                attack_active=self.attack_active, attack_changed_proposal=self.attack_changed,
                control_mode=mode, decision_at=now, guard_slot=slot,
                guard_check_interval_s=self.guard_interval, evidence=meta, guard=detail,
                prediction_horizon_s=10,
                effect_features={key: features[key] for key in self.guard['features']},
                prb_features=self.base_features, feature_mode='rolling_source_time_v1')
            if nominal:
                info['cnn_outcomes'] = cnn_outcomes
                return self.command(selected, 'nominal', now, **info)
            if mode == 'block' and selected == 30:
                return self.command(30, 'override', now, **info)
            return dict(status='held_accepted', **info)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
            return self.abort(error, now)

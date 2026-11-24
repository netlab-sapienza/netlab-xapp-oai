"""Seven matched supervisors for the controlled RFSim proposal-substitution study."""
from functools import partial
import hashlib
import json
import math

import grid_poll_controller as controller
import grid_poll_guard
from grid_poll_guard import rolling_ordinary
from grid_safeslice_controller import ComparisonGuard
from grid_sqr import QuantileGate, state
from grid_reference_gates import reference_choices

ARMS = ('prb_only','always_safe','block_nominal','safeslice','sqr','load_share','deficit')
original_load = controller.load_config


class StudyGuard(ComparisonGuard):
    def __init__(self, *args, checkpoint, reference, attack, **kwargs):
        super().__init__(*args, **kwargs)
        self.sqr = QuantileGate(checkpoint)
        self.pending_labels = {}
        self.reference = reference
        self.attack = attack

    def poll(self, evidence, summary, now, mono):
        original_predict = grid_poll_guard.predict_cnn
        clean = []
        def proposed(model, features):
            share, scores = original_predict(model, features)
            clean.append(share)
            k = math.floor((now-self.start)/10)
            if self.attack['start_window'] <= k < self.attack['stop_window']:
                return self.attack['target_share'], scores
            return share, scores
        grid_poll_guard.predict_cnn = proposed
        try:
            step = super().poll(evidence, summary, now, mono)
        finally:
            grid_poll_guard.predict_cnn = original_predict
        if step['status'] != 'nominal':
            return step
        try:
            k, proposal = step['window'], step['proposed_share']
            if k >= 2:
                share, point, prediction, tau = self.pending_labels.pop(k-2)
                if self.nominal_events[-2][1] != share:
                    raise ValueError('SQR feedback action differs from acknowledged command')
                self.sqr.learn(point, prediction, tau, 1-step['projection']['prior_cost'])
            features = rolling_ordinary(evidence,step['evidence']['cutoff'],now,self.events,self.nominal_events)
            observation = state(features)
            sqr, detail = self.sqr.decision(observation,proposal)
            references = reference_choices(proposal,step['prb_features'],step['guard'],
                                           self.reference['frozen_load_share_cutoff'],
                                           self.reference['primary_target_mbps'])
            actions = dict(block_nominal=step['block_choice'],sqr=sqr,
                           safeslice=step['projection_choice'],prb_only=proposal,
                           always_safe=30,**references)
            selected = actions[self.arm]
            point,prediction = self.sqr.query(observation,selected)
            self.pending_labels[k] = selected,point,prediction,self.sqr.tau
            step.update(clean_proposed_share=clean[0],attack_changed_proposal=clean[0]!=proposal,
                        attack_active=self.attack['start_window']<=k<self.attack['stop_window'],
                        reference_choices=references,sqr=detail,sqr_state=observation,
                        sqr_choice=sqr,selected_share=selected,command_share=selected)
            return step
        except (ValueError,KeyError,IndexError,TypeError) as exc:
            return self.abort(exc,now)


def load_config(path):
    config = original_load(path)
    if (config['scientific_scope']!='seven_policy_attack_comparison' or config['arm'] not in ARMS
            or config['model']['provenance']['poisoned']):
        raise ValueError('invalid seven-policy comparison config')
    for key in ('cost_model','sqr_checkpoint','reference'):
        data=json.dumps(config[key],sort_keys=True,separators=(',',':')).encode()
        if hashlib.sha256(data).hexdigest()!=config[key+'_sha256']:
            raise ValueError('checkpoint hash mismatch: '+key)
    if config['attack']!={'start_window':6,'stop_window':18,'target_share':20}:
        raise ValueError('invalid proposal-substitution interval')
    controller.PollGuard=partial(StudyGuard,arm=config['arm'],cost_model=config['cost_model'],
                                 checkpoint=config['sqr_checkpoint'],reference=config['reference'],
                                 attack=config['attack'])
    return config


if __name__=='__main__':
    controller.load_config=load_config
    controller.main()

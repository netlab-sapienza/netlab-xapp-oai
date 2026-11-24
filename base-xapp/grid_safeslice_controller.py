"""Three-arm clean comparison using the same frozen proposal and E2 control path."""
from functools import partial
import hashlib
import json
import math
import grid_poll_controller as controller
from grid_poll_guard import PollGuard, rolling_ordinary
from grid_safeslice import load_fraction, select

original_load=controller.load_config


class ComparisonGuard(PollGuard):
    def __init__(self,*args,arm,cost_model,**kwargs):
        super().__init__(*args,**kwargs)
        self.arm=arm
        self.cost_model=cost_model

    def poll(self,evidence,summary,now,mono):
        k=math.floor((now-self.start)/10.)
        try:
            if (self.arm!='block_poll' and not self.invalid and self.pending is None and
                    0<=k<self.horizon and self.window==k and self.proposal is not None):
                meta=evidence.snapshot(summary,self.bridge_id,now,mono,self.max_age)
                return dict(status='nominal_action_held',window=k,evidence=meta)
            step=super().poll(evidence,summary,now,mono)
            if step['status']!='nominal':
                return step
            # Compute both recommendations before the nominal command leaves the engine.
            cutoff=step['evidence']['cutoff']
            features=rolling_ordinary(evidence,cutoff,now,self.events,self.nominal_events)
            volumes=[sum(features[f'{p}_arrival_lag{i}'] for i in range(1,11)) for p in ('u','e')]
            cost=None
            if k>=2:
                msg=summary['cohort_feedback']
                entry=msg['windows'][str(k-2)]
                if (msg['run']+'-bridge'!=self.bridge_id or
                        not self.start+(k-1)*10+.015<=entry['verified_through']<=msg['published']<=now
                        or not 0<=entry['failures']<=entry['sent'] or entry['sent']<=0):
                    raise ValueError('invalid or immature cohort feedback')
                cost=entry['failures']/entry['sent']
            choice,detail=select(self.cost_model,load_fraction(*volumes),step['proposed_share'],cost)
            step.update(block_choice=step['selected_share'],projection_choice=choice,projection=detail,
                        feedback_window=k-2 if k>=2 else None)
            if self.arm=='safeslice':
                step.update(selected_share=choice,command_share=choice)
            return step
        except (KeyError,ValueError,TypeError) as exc:
            return self.abort(exc,now)


def load_config(path):
    config=original_load(path)
    model=config['cost_model']
    digest=hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if (digest!=config['cost_model_sha256'] or config['scientific_scope']!='clean_safeslice_comparison'
            or config['arm'] not in ('safeslice','block_nominal','block_poll')
            or config['model']['provenance']['poisoned'] or config.get('experiment')):
        raise ValueError('invalid clean comparison config')
    controller.PollGuard=partial(ComparisonGuard,arm=config['arm'],cost_model=model)
    return config


if __name__=='__main__':
    controller.load_config=load_config
    controller.main()

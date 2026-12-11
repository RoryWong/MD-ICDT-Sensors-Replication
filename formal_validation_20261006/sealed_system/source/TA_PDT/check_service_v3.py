"""Deterministic reward invariants and artifact guard checks, no model fitting."""
import json
from pathlib import Path
import numpy as np
import torch
from reward_function import RewardCalculator, ServiceType
from runtime import ACTIVE, BASE
count=0
for service in ServiceType:
    c=RewardCalculator(service)
    req=c.requirements
    q={'availability':True,'throughput_mbps':req['min_throughput_mbps'],
       'latency_ms':req['max_latency_ms']/2,'packet_loss_rate':req['max_packet_loss']/2,'snr_db':-100}
    assert c.calculate_reward_breakdown(q,'LTE')['qos_satisfied']
    count+=1
    for key,limit,ascending in [('throughput_mbps',req['min_throughput_mbps'],True),
                                ('latency_ms',req['max_latency_ms'],False),
                                ('packet_loss_rate',req['max_packet_loss'],False)]:
        values=np.unique(np.r_[np.linspace(0,limit*5,201),limit*(1-1e-8),limit,limit*(1+1e-8)])
        if key=='packet_loss_rate': values=values[values<=1]
        r=np.array([c.calculate_reward(dict(q,**{key:float(v)}),'LTE') for v in values])
        assert np.all(np.diff(r)>=-1e-10) if ascending else np.all(np.diff(r)<=1e-10),(service,key)
        assert np.all((-1<=r)&(r<=1));count+=2
    broken=c.calculate_reward_breakdown(dict(q,availability=False),'LTE')
    assert broken['physical_outage'] and broken['hard_violation'] and broken['service_failure'];count+=1
    assert c.calculate_reward(dict(q,snr_db=-100),'LTE')==c.calculate_reward(dict(q,snr_db=100),'LTE');count+=1
torch.save({'test':1},'guard_test.pt')
assert torch.load('guard_test.pt',weights_only=False)['_scoring_protocol']==ACTIVE.signature;count+=1
for path in [BASE.parent.parent/'TA_PDT'/'old.pt',BASE.parent.parent/'old.csv']:
    try: ACTIVE.verify_read(path)
    except ValueError: count+=1
    else: raise AssertionError('Legacy input accepted')
Path('check_results.json').write_text(json.dumps({'assertions':count,'passed':True,'protocol':ACTIVE.signature},indent=2),encoding='utf-8')
print(f'{count} assertions passed')

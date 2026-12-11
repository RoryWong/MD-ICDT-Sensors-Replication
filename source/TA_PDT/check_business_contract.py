"""Behavioral tests for business inputs, cost accounting, gap tolerance and masking."""
import json
from pathlib import Path
import numpy as np
import torch
from reward_function import RewardCalculator,ServiceType,INTENT_DIM,INTENT_FIELDS,BUSINESS_CONTRACTS
from handover_env import HandoverEnvConfig,MaritimeHandoverEnv
from information_contract import condition,visible_numpy,rule_intent,dqn_state
from model_icdt import IntentConditionedDT
from model_mdict import MDICTModel
from contract_policies import ContractTOPSISPolicy
from runtime import ACTIVE
torch.set_num_threads(1)
checks=[]
def check(name,value):
    assert value,name
    checks.append(name)
check('11 named business coordinates',INTENT_DIM==11 and len(INTENT_FIELDS)==11)
for service in ServiceType:
    calc=RewardCalculator(service);p=BUSINESS_CONTRACTS['profiles'][service.value]
    check(service.value+' budget decoded',np.isclose(calc.requirements['budget_rate'],p['budget_rate']*ACTIVE.scenario_variant['budget_scale']))
    check(service.value+' gap decoded',np.isclose(calc.requirements['max_gap_s'],p['max_gap_s']*ACTIVE.scenario_variant['gap_scale']))
    check(service.value+' switch charge',np.isclose(calc.intent_vector[5]*.2,p['switch_charge']))
calc=RewardCalculator(ServiceType.SENSOR_DATA)
q={'availability':True,'throughput_mbps':1.,'latency_ms':1.,'packet_loss_rate':0.}
check('equal sufficient QoS favors inexpensive link',calc.calculate_reward(q,'LoRa')>calc.calculate_reward(q,'SAT_GEO'))
check('excess bandwidth yields no extra reward',calc.calculate_reward(q,'LoRa')==calc.calculate_reward(dict(q,throughput_mbps=100.),'LoRa'))
def environment(service):
    cfg=HandoverEnvConfig(episode_duration_s=40,step_s=2,env_seed=7811,traj_seed=8811,service_type=service,
        intent_vector=RewardCalculator.build_intent_vector(service).tolist(),indexed_rng_streams=True,split_rng_streams=True)
    e=MaritimeHandoverEnv(cfg);e.reset();return e
env=environment(ServiceType.VOICE_CALL)
check('59 observed state channels',env.get_flat_observation().shape==(59,) and env.get_obs_dim()==59)
bad=dict(q,availability=False)
_,b=env._compute_reward(bad,'LTE',False,False)
check('voice 2s failure exceeds .5s coarse tolerance',b['interruption_tolerance_exceeded'] and b['tolerance_below_resolution'])
check('expense and allowance integrate time',np.isclose(b['expense_credits'],.4*2/60) and np.isclose(b['allowed_budget_credits'],.5*ACTIVE.scenario_variant['budget_scale']*2/60))
_,b=env._compute_reward(q,'LTE',True,True)
check('successful switch is not service interruption',b['handover_active'] and b['service_gap_s']==0 and not b['interruption_tolerance_exceeded'])
sensor=environment(ServiceType.SENSOR_DATA)
_,b=sensor._compute_reward(bad,'LTE',False,False)
check('sensor same 2s failure within 60s tolerance',not b['interruption_tolerance_exceeded'])
class Identity:
    def normalize_states(self,s):return s
state=dqn_state(Identity(),env)
expected=env.current_intent if condition()=='full' else np.zeros(11)
check('DQN sees exactly common 11D intent or zero ablation',state.shape==(70,) and np.allclose(state[-11:],expected))
v=torch.tensor(env.current_intent[None],dtype=torch.float32)
dt=IntentConditionedDT(hidden_dim=24,num_layers=1,num_heads=6,dropout=0.,context_len=3,intent_mode='continuous',encoder_type='flat')
captured=[]
hook=dt.intent_encoder.register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().numpy()))
dt._intent_token(v,None,1);hook.remove()
check('DT consumes exactly common intent or zero ablation',np.allclose(captured[-1][0],expected))
md=MDICTModel(context_len=3,hidden_dim=24,num_layers=1,num_heads=6,dropout=0.)
captured=[]
hook=md.intent.register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().numpy()))
md(torch.zeros(1,3,59),torch.zeros(1,3,dtype=torch.long),torch.zeros(1,3,1),torch.ones(1,3,dtype=torch.bool),v,torch.zeros(1,5,21),torch.zeros(1,5,3,16))
hook.remove()
check('MD-ICDT consumes exactly common intent or zero ablation',np.allclose(captured[-1][0],expected))
top=ContractTOPSISPolicy();top.act(env._build_observation(),env)
check('TOPSIS shares full business intent or neutral prior',np.allclose(top.last_visible_intent,rule_intent(env.current_intent)))
if condition()=='no_intent':
    check('neutral rule prior independent of true business',np.allclose(rule_intent(env.current_intent),rule_intent(sensor.current_intent)))
    check('neural intent mask independent of true business',np.array_equal(visible_numpy(env.current_intent),visible_numpy(sensor.current_intent)))
Path('business_contract_checks.json').write_text(json.dumps({'passed':True,'information_condition':condition(),'checks':checks},indent=2),encoding='utf-8')
print(f'{len(checks)} business/information assertions passed ({condition()})')

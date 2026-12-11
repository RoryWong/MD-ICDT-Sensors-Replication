"""Conventional TOPSIS with service-aware criteria; no learned scoring or future channels."""
import numpy as np
from information_contract import rule_intent,dqn_state
from reward_function import RewardCalculator,ServiceType
from handover_env import NETWORK_LABELS
from behavior_policies import BehaviorPolicy

class ContractDQNWrapper:
    def __init__(self,agent,stats): self.agent,self.stats=agent,stats
    def reset(self,*args): pass
    def act(self,observation,env): return int(self.agent.select_action(dqn_state(self.stats,env),evaluate=True))
    def observe(self,*args): pass

class ContractTOPSISPolicy(BehaviorPolicy):
    def __init__(self,*args,**kwargs): super().__init__('TOPSIS')
    def act(self,obs,env):
        intent=rule_intent(env.current_intent)
        self.last_visible_intent=intent.copy()
        calc=RewardCalculator(ServiceType.FILE_TRANSFER,intent)
        w=calc.weights;budget=calc.requirements['budget_rate'];gap_limit=calc.requirements['max_gap_s']
        rows=np.asarray(obs['observed_qos'])
        criteria=[]
        current=NETWORK_LABELS[env.current_action]
        for i,name in enumerate(NETWORK_LABELS):
            snr,t,l,p,rssi,available=rows[i]
            delay=0. if i==env.current_action else env.config.handover_delay_steps[current][name]*env.config.step_s
            # Public setup delay plus observed accumulated gap; no actual future outage prediction.
            gap=float(np.asarray(obs['service_gap_s'])[0])+delay
            continuity=1.-min(1.,gap/max(gap_limit,env.config.step_s))
            criteria.append([calc._normalize_throughput_score(float(t)),calc._normalize_latency_score(float(l)),
                calc._normalize_packet_loss_score(float(p)),1-min(calc.NETWORK_COST[name]/budget,1.),continuity])
        x=np.array(criteria);weights=np.array([w['throughput'],w['latency'],w['packet_loss'],w['cost'],float(intent[5])])
        x=x/np.sqrt((x*x).sum(axis=0)+1e-12)*weights
        best,worst=x.max(axis=0),x.min(axis=0)
        db,dw=np.linalg.norm(x-best,axis=1),np.linalg.norm(x-worst,axis=1)
        scores=dw/(db+dw+1e-12)
        # Same observed-only executable set used by the proposed policy's deployed actor.
        from policy_mdict import RGMDICTPolicy
        legal=RGMDICTPolicy._legal_mask(obs,env)
        scores[~legal]=-np.inf
        action=int(np.argmax(scores)) if legal.any() else int(env.current_action)
        return action,1.,{'policy':'TOPSIS','information_condition':__import__('information_contract').condition()}

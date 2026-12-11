"""Policy-independent, unmodified-channel opportunity profiles; evaluation metadata only."""
from copy import deepcopy
import random
import numpy as np
from handover_env import MaritimeHandoverEnv
from reward_function import RewardCalculator

def profile(config):
    py, npstate = random.getstate(), np.random.get_state()
    try:
        env=MaritimeHandoverEnv(deepcopy(config));env.reset();counts=[];tradeoffs=[]
        while True:
            calc=RewardCalculator(config.service_type,env.current_intent)
            feasible=[(name,q) for name,q in env.true_qos.items() if calc.calculate_reward_breakdown(q,name)['qos_satisfied']]
            counts.append(len(feasible))
            # Throughput above the business requirement is saturated; compare latency, loss, relative cost.
            vectors=[np.array([q['latency_ms'],q['packet_loss_rate'],calc.NETWORK_COST.get(name,.5)]) for name,q in feasible]
            nondominated=sum(not any(np.all(w<=v) and np.any(w<v) for w in vectors) for v in vectors)
            tradeoffs.append(nondominated>=2)
            _,_,done,truncated,_=env.step(env.current_action)
            if done or truncated: break
        counts=np.asarray(counts)
        zero,single,multi=[float(np.mean(f)) for f in (counts==0,counts==1,counts>=2)]
        return {'opportunity_none_share':zero,'opportunity_single_share':single,'opportunity_multi_share':multi,
                'opportunity_tradeoff_share':float(np.mean(tradeoffs)),
                'opportunity_stratum':'unavailable_dominant' if zero>=.5 else 'single_dominant' if single>=.5 else 'multiple_dominant' if multi>=.5 else 'mixed'}
    finally:
        random.setstate(py);np.random.set_state(npstate)

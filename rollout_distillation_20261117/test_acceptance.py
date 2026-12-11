"""Target correctness, padding/causality and unchanged-parent replay gates."""
import time
import common as c
import numpy as np
import torch
from model import SimpleActor
from data import branch_data
from mdict_dataset import MDICTNormalization, MDICTConsequenceDataset, load_arrays
from train_mdict_preference import _horizon_weights
from rollout import full_policy, replay


def main():
    torch.set_num_threads(1); torch.manual_seed(123)
    checks={}; start=time.perf_counter()
    meta=c.load_torch(c.asset_paths(0)['warm']); b=branch_data(meta,0,'val')
    arrays=load_arrays(str(c.asset_paths(0)['val']))
    dataset=MDICTConsequenceDataset(arrays,MDICTNormalization.from_json(meta['normalization']))
    expected=[]
    for i in range(len(dataset)):
        row=dataset[i];returns=row['outcomes'][...,0]
        utility=(returns*_horizon_weights(4,returns.device,returns.dtype)).sum(-1)
        expected.append(int(utility.masked_fill(~row['legal_mask'],-1e4).argmax()))
    assert torch.equal(b['target_action'],torch.tensor(expected));checks['parent_utility_argmax_parity']=True
    assert b['legal_mask'].gather(1,b['target_action'][:,None]).all()
    checks['all_targets_legal']=True
    model=SimpleActor().eval();small={k:v[:4].clone() for k,v in b.items()}
    # Change masked prefix values only. Last valid causal state is unaffected.
    small['attention_mask'][:,:50]=False
    original=model(small)
    changed={k:v.clone() for k,v in small.items()}
    changed['states'][:,:50]=1e4;changed['past_rewards'][:,:50]=-1e4;changed['past_actions'][:,:50]=0
    assert torch.allclose(original,model(changed),atol=1e-7,rtol=0)
    checks['left_padding_invariance']=True
    changed={k:v.clone() for k,v in small.items()};changed['outcomes']=torch.randn(4,5,4,10)
    assert torch.equal(original,model(changed));checks['outcomes_not_actor_inputs']=True
    from train_distillation import loss
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    model.train(); before=[p.detach().clone() for p in model.parameters()]
    objective=loss(model,b,False); assert torch.isfinite(objective)
    objective.backward();optimizer.step()
    assert any(not torch.equal(a,z) for a,z in zip(before,model.parameters()))
    checks['finite_distillation_gradient_and_update']=True
    legal=torch.tensor([[False,True,True,False,False]])
    utility=torch.tensor([[100.,2.,2.,10.,20.]])
    assert int(utility.masked_fill(~legal,-torch.inf).argmax())==1
    checks['illegal_exclusion_first_legal_tie']=True
    # Same source and environment: a 450-step parent replay must reproduce its
    # frozen metrics. Old result is a fidelity gate, never a tuning input.
    device='cuda' if torch.cuda.is_available() else 'cpu'
    item=c.read(c.PARENT/'stage100_environment_manifest.json')['environments'][0]
    old=c.read(c.PARENT/'independent_results/cells/RG-MD-ICDT/seed0_ep0.json')
    row=replay('RG-MD-ICDT',0,item,full_policy(0,device))
    for key in ['v3_return','v4_return','expense','requested_switches','completed_handovers','qos_rate','physical_outage_rate']:
        assert abs(row[key]-old[key])<1e-8,(key,row[key],old[key])
    checks['frozen_parent_450_step_replay']=True
    c.write(c.EXP/'acceptance.json',{'passed':True,'checks':checks,'elapsed_s':time.perf_counter()-start,
        'parent_episode_synchronized_inference_s':row['inference_s'],'device':device})
    print(c.read(c.EXP/'acceptance.json'))


if __name__=='__main__':main()

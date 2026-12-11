"""Only supported service_v3_1 entrypoint. Example: --run smoke --entry check."""
import argparse, os, runpy, sys, json
from pathlib import Path
from runtime import activate, BASE, SOURCE

ENTRIES = {
 'supervision-acceptance':'test_supervision_ablation.py',
 'experiments':'run_rg_experiments.py', 'critic':'train_mdict_critic.py',
 'actor':'train_mdict_actor.py', 'generate-absolute':'generate_absolute_service_v3.py',
 'check':'check_service_v3.py', 'checkpoint-map':'checkpoint_map_service_v3.py',
 'check-business':'check_business_contract.py',
 # service_v3_1 D2 repair + manifest-driven split entries
 'generate-d2':'generate_mdict_d2.py', 'train-d2':'train_mdict_d2.py',
 'train-preference':'train_mdict_preference.py',
 'd2-acceptance':'test_d2_acceptance.py',
 'prepare-manifest':'prepare_manifest_split.py',
 'validate-selection':'validate_selection.py',
 'diagnose-gate':'diagnose_gate.py',
 'diagnose-cost':'diagnose_cost.py',
 'diagnose-smoke':'diagnose_smoke.py',
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--entry', choices=ENTRIES, required=True)
    p.add_argument('--information', choices=('full','no_intent'),default='full')
    p.add_argument('--budget-scale', type=float, choices=(.5,1.,2.),default=1.)
    p.add_argument('--gap-scale', type=float, choices=(.5,1.,2.),default=1.)
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    a=p.parse_args()
    guard=activate(a.run,a.information,a.budget_scale,a.gap_scale)
    sys.path[:0]=[str(SOURCE/'TA_PDT'), str(SOURCE/'maritime_sim_V6')]
    os.chdir(guard.root)
    rest=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
    sys.argv=[ENTRIES[a.entry]]+rest
    success=False
    try:
        runpy.run_path(str(SOURCE/'TA_PDT'/ENTRIES[a.entry]), run_name='__main__')
        success=True
    except SystemExit as e:
        success=e.code in (None, 0)
        if not success: raise
    finally:
        guard.finish(success, [a.entry]+rest)
    print(json.dumps({'protocol':guard.signature,'run':str(guard.root),'success':success}))

if __name__=='__main__': main()

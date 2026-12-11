"""Single information switch shared by all policies. Truth remains in the environment."""
import numpy as np
import runtime
def condition():
    runtime.require_active()
    return runtime.ACTIVE.information_condition
def visible_numpy(intent):
    values=np.asarray(intent,dtype=np.float32)
    return values.copy() if condition()=='full' else np.zeros_like(values)
def visible_tensor(intent):
    return intent if condition()=='full' else intent*0
def dqn_state(stats,env):
    return np.concatenate((stats.normalize_states(env.get_flat_observation()),visible_numpy(env.current_intent))).astype(np.float32)
def rule_intent(intent):
    if condition()=='full': return np.asarray(intent,dtype=np.float32)
    # Fixed neutral prior shared by every episode; no service label or profile lookup at deployment.
    from reward_function import RewardCalculator,ServiceType
    values=np.mean([RewardCalculator.build_intent_vector(s) for s in ServiceType],axis=0).astype(np.float32)
    # The no-intent prior must not disclose the sensitivity scenario either.
    values[9] /= runtime.ACTIVE.scenario_variant['budget_scale']
    values[10] /= runtime.ACTIVE.scenario_variant['gap_scale']
    return values

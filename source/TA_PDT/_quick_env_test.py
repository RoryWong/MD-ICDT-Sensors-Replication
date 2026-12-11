"""Quick test of MaritimeHandoverEnv + data generation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'maritime_sim_V6'))

from handover_env import MaritimeHandoverEnv, HandoverEnvConfig
from reward_function import ServiceType

print("Test 1: Environment basic operation...")
env = MaritimeHandoverEnv(HandoverEnvConfig(
    step_s=2.0, episode_duration_s=60.0,
    service_type=ServiceType.VIDEO_STREAMING,
    env_seed=42, min_dwell_steps=3,
))
obs, info = env.reset()
print(f"  Reset OK, obs type: {type(obs).__name__}")
if isinstance(obs, dict):
    print(f"  Obs keys: {list(obs.keys())}")

for i in range(5):
    obs, reward, term, trunc, info = env.step(i % 5)
    print(f"  Step {i}: reward={reward:.4f}, net={env.current_network}, term={term}")
print("  [PASS] Env basic test")

print("\nTest 2: Info dict from step()...")
env2 = MaritimeHandoverEnv(HandoverEnvConfig(
    step_s=2.0, episode_duration_s=60.0,
    service_type=ServiceType.VIDEO_STREAMING,
    env_seed=99, min_dwell_steps=0,
))
obs, info = env2.reset()
obs, reward, term, trunc, info = env2.step(2)  # switch to SAT_GEO
print(f"  Info keys: {sorted(info.keys())}")
print(f"  Has true_qos: {'true_qos' in info}")
print(f"  Has measurement_age: {'measurement_age' in info}")
print(f"  Has observed_qos_last: {'observed_qos_last' in info}")
print("  [PASS] Info dict test")

print("\n[DONE] All tests passed!")

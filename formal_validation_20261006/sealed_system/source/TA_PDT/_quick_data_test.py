"""Quick test of V2DataGenerator."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'maritime_sim_V6'))

from generate_v2_data import V2DataGenerator

print("Test: V2DataGenerator with 2 short episodes...")
gen = V2DataGenerator(
    step_s=2.0,
    episode_duration_s=60.0,
    observation_noise=True,
    measurement_delay_steps=1,
    seed=42,
)

episodes = gen.generate_episodes(
    n_episodes=2,
    base_seed=123,
    output_dir=None,  # don't save
)

print(f"  Generated {len(episodes)} episodes")
for i, ep in enumerate(episodes):
    total_r = sum(s.reward_total for s in ep)
    switches = sum(1 for j in range(1, len(ep)) if ep[j].action != ep[j-1].action)
    print(f"  Episode {i}: {len(ep)} steps, return={total_r:.4f}, switches={switches}")
    print(f"    Service: {ep[0].service_type}")
    print(f"    Policies used: {set(s.behavior_policy for s in ep)}")

print("\n  [PASS] V2DataGenerator test completed!")

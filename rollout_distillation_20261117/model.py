"""One unidirectional GRU and an action head; no learned consequence head."""
import common
import numpy as np
import torch
from torch import nn
from mdict_dataset import MDICTNormalization, candidate_features_from_states
from policy_mdict import RGMDICTPolicy


class SimpleActor(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.gru = nn.GRU(59 + 6 + 1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden+11+1+5*21, hidden), nn.ReLU(), nn.Linear(hidden, 5))

    def forward(self, batch):
        x = torch.cat((batch['states'], torch.nn.functional.one_hot(
            batch['past_actions'], 6).to(batch['states'].dtype), batch['past_rewards']), -1)
        mask = batch['attention_mask'].bool()
        lengths = mask.sum(-1)
        assert bool((lengths > 0).all())
        # Input histories are left padded. Shift valid history to the left and
        # read the hidden output at its actual last observation, never padding.
        t = x.shape[1]
        indices = (torch.arange(t, device=x.device)[None] + (t-lengths)[:, None]).clamp(max=t-1)
        shifted = x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))
        sequence, _ = self.gru(shifted)
        last = sequence[torch.arange(len(x), device=x.device), lengths-1]
        return self.head(torch.cat((last, batch['intent'], batch['desired_return'],
                                    batch['candidate_features'].flatten(1)), -1))


class SimplePolicy:
    def __init__(self, checkpoint, device='cpu'):
        c = common.load_torch(checkpoint, device)
        assert c['architecture'] == 'flat_gru128_rollout_v1'
        self.device = torch.device(device)
        self.model = SimpleActor().to(self.device)
        self.model.load_state_dict(c['model']); self.model.eval()
        self.stats = MDICTNormalization.from_json(c['normalization'])
        self.scale = c['actor_return_scale']; self.target = c['validation_target_return']
        self.context_len = 60

    def reset(self, spec, observation, initial):
        self.states, self.actions, self.rewards = [], [], []
        self.desired_return = self.target

    def inputs(self, observation, env):
        self.states.append(env.get_flat_observation().copy())
        take = min(60, len(self.states))
        states = np.zeros((60, 59), np.float32)
        states[-take:] = self.states[-take:]
        candidates = candidate_features_from_states(states[-1])
        candidates = (candidates-self.stats.candidate_mean)/self.stats.candidate_std
        states = (states-self.stats.state_mean)/self.stats.state_std
        states[:-take] = 0
        actions = np.full(60, 5, np.int64)
        actions[-take:] = ([5]+self.actions)[-take:]
        rewards = np.zeros((60, 1), np.float32)
        rewards[-take:, 0] = (np.asarray(([0.]+self.rewards)[-take:])-self.stats.reward_mean)/self.stats.reward_std
        mask = np.zeros(60, bool); mask[-take:] = True
        return {key: torch.as_tensor(value[None], device=self.device) for key, value in {
            'states': states.astype(np.float32), 'past_actions': actions,
            'past_rewards': rewards, 'attention_mask': mask,
            'intent': np.asarray(env.current_intent, np.float32),
            'desired_return': np.asarray([self.desired_return/self.scale], np.float32),
            'candidate_features': candidates.astype(np.float32)}.items()}

    @torch.inference_mode()
    def act(self, observation, env):
        logits = self.model(self.inputs(observation, env))[0]
        assert bool(torch.isfinite(logits).all())
        legal = RGMDICTPolicy._legal_mask(observation, env)
        assert legal.any()
        logits = logits.masked_fill(~torch.as_tensor(legal, device=self.device), -torch.inf)
        action = int(logits.argmax()); self.actions.append(action)
        return action

    def observe(self, reward, info):
        self.rewards.append(float(reward))
        self.desired_return -= float(reward)

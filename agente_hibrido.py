import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from dqn import DQN, ReplayBuffer
from nsa import NSA_Module

class HybridDQNAgent:
    def __init__(self, state_dim=3, action_dim=3, is_hybrid=True, lambda_bonus=0.1, lr=5e-4, hidden=64, r_self=0.1):
        self.is_hybrid = is_hybrid
        self.lambda_bonus = lambda_bonus
        self.input_dim = state_dim + 1 if is_hybrid else state_dim
        self.action_dim = action_dim

        self.policy_net = DQN(self.input_dim, action_dim, hidden=hidden)
        self.target_net = DQN(self.input_dim, action_dim, hidden=hidden)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.nsa = NSA_Module(r_self=r_self, n_detectors=30) if is_hybrid else None
        
        self.epsilon = 1.0
        self.eps_decay = 0.992
        self.eps_min = 0.05
        self.gamma = 0.99
        self.batch_size = 64

    def _augment_state(self, state):
        if not self.is_hybrid: return state
        return np.append(state, self.nsa.get_anomaly_score(state))

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            return self.policy_net(torch.FloatTensor(self._augment_state(state)).unsqueeze(0)).argmax(1).item()

    def train_step(self):
        if len(self.buffer) < self.batch_size: return 0
        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        s_t, a_t, r_t, ns_t, d_t = torch.FloatTensor(s), torch.LongTensor(a), torch.FloatTensor(r), torch.FloatTensor(ns), torch.FloatTensor(d)

        q_vals = self.policy_net(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = r_t + self.gamma * self.target_net(ns_t).max(1)[0] * (1 - d_t)

        loss = nn.MSELoss()(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item()
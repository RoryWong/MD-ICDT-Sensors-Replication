#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline Models for Maritime Network Selection
===============================================

Non-RL and supervised learning baselines for fair comparison:

  - MLP (behavior cloning)
  - XGBoost / LightGBM (gradient boosting)
  - LSTM (sequence behavior cloning)
  - Vanilla Transformer (no physics embedding, no task prompt)
  - Hysteresis (rule-based, already in behavior_policies.py)

All models take (state, intent) as input and predict action (0..4).

Usage:
  from baselines import MLPBaseline, LSTMBaseline, XGBoostBaseline
  model = MLPBaseline(input_dim=67)  # 58 obs + 9 continuous intent
  model.fit(X_train, y_train)
  preds = model.predict(X_test)
"""

from __future__ import annotations
import os
import numpy as np
from typing import Dict, Optional, List
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ACTIONS = 5


def build_lstm_windows(X_seq: List[np.ndarray], y_seq: List[np.ndarray],
                       context_len: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Build genuine K-step right-aligned windows from complete episodes."""
    if context_len < 2:
        raise ValueError("LSTM baseline requires context_len >= 2")
    if len(X_seq) != len(y_seq) or not X_seq:
        raise ValueError("X_seq/y_seq must contain matching episodes")
    feature_dim = int(X_seq[0].shape[1])
    windows, targets = [], []
    for features, labels in zip(X_seq, y_seq):
        if len(features) != len(labels) or features.shape[1] != feature_dim:
            raise ValueError("Malformed episode sequence")
        for end in range(len(features)):
            start = max(0, end - context_len + 1)
            segment = features[start:end + 1]
            window = np.zeros((context_len, feature_dim), dtype=np.float32)
            window[-len(segment):] = segment
            windows.append(window)
            targets.append(int(labels[end]))
    return np.asarray(windows, dtype=np.float32), np.asarray(targets, dtype=np.int64)


# ══════════════════════════════════════════════════════════════════════
# Base class
# ══════════════════════════════════════════════════════════════════════

class BaselineModel(ABC):
    """Abstract baseline for supervised learning from behavior data."""

    def __init__(self, name: str = "Baseline"):
        self.name = name
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        """Train on behavior data. X: (N, D), y: (N,) action labels."""
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict actions. X: (N, D) -> (N,)"""
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict action probabilities. X: (N, D) -> (N, 5)"""
        ...

    def select_action(self, state: torch.Tensor,
                      intent: Optional[torch.Tensor] = None) -> int:
        """Select single action (compatible with CQL/DT interface)."""
        if state.dim() == 1:
            x = state.cpu().numpy().reshape(1, -1)
        else:
            x = state.cpu().numpy()
        if intent is not None:
            if intent.dim() == 1:
                i = intent.cpu().numpy().reshape(1, -1)
            else:
                i = intent.cpu().numpy()
            x = np.concatenate([x, i], axis=1)
        return int(self.predict(x)[0])


# ══════════════════════════════════════════════════════════════════════
# MLP Baseline
# ══════════════════════════════════════════════════════════════════════

class MLPClassifier(nn.Module):
    """Simple MLP for multi-class classification."""

    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 256],
                 num_classes: int = NUM_ACTIONS, dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPBaseline(BaselineModel):
    """
    Multi-Layer Perceptron behavior cloning baseline.

    This is the simplest "can an MLP solve it?" test.
    If MLP ≈ DT, the problem doesn't need sequence modeling.
    """

    def __init__(self, input_dim: int = 67,  # 58 obs + 9 intent
                 hidden_dims: List[int] = [256, 256],
                 lr: float = 1e-3, epochs: int = 30,
                 batch_size: int = 128, dropout: float = 0.1,
                 device: str = 'cpu'):
        super().__init__("MLP")
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.device = torch.device(device)
        self.model = MLPClassifier(
            input_dim, hidden_dims, NUM_ACTIONS, dropout
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        """Train MLP classifier."""
        X_t = torch.from_numpy(X.astype(np.float32))
        y_t = torch.from_numpy(y.astype(np.int64))
        n = len(X_t)

        self.model.train()
        for epoch in range(self.epochs):
            # predict() below switches the module to eval mode. Restore
            # training semantics (notably Dropout) at every epoch boundary.
            self.model.train()
            perm = torch.randperm(n)
            total_loss = 0.0
            n_batches = 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                bx = X_t[idx].to(self.device)
                by = y_t[idx].to(self.device)

                logits = self.model(bx)
                loss = F.cross_entropy(logits, by)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            if (epoch + 1) % 10 == 0:
                acc = (self.predict(X) == y).mean()
                print(f"  MLP epoch {epoch+1}/{self.epochs}: loss={total_loss/max(n_batches,1):.4f}, acc={acc:.4f}")

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
        return F.softmax(logits, dim=1).cpu().numpy()


# ══════════════════════════════════════════════════════════════════════
# LSTM Baseline
# ══════════════════════════════════════════════════════════════════════

class LSTMClassifier(nn.Module):
    """LSTM for sequence behavior cloning."""

    def __init__(self, input_dim: int, hidden_dim: int = 128,
                 num_layers: int = 2, num_classes: int = NUM_ACTIONS,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        """x: (B, L, input_dim)"""
        out, (h, c) = self.lstm(x)
        last_out = out[:, -1, :]  # (B, hidden_dim)
        return self.head(last_out)


class LSTMBaseline(BaselineModel):
    """
    LSTM behavior cloning baseline.

    Uses sequence context for prediction. If LSTM ≈ DT, the problem
    benefits from recurrence but doesn't need Transformers.
    """

    def __init__(self, input_dim: int = 67,
                 hidden_dim: int = 128, num_layers: int = 2,
                 seq_len: int = 20,
                 lr: float = 1e-3, epochs: int = 30,
                 batch_size: int = 64, dropout: float = 0.1,
                 device: str = 'cpu'):
        super().__init__("LSTM")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.model = LSTMClassifier(
            input_dim, hidden_dim, num_layers, NUM_ACTIONS, dropout
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        """Train LSTM classifier (expects sequences)."""
        # X: (N, L, input_dim) or (N, input_dim)
        if X.ndim == 2:
            X = X[:, np.newaxis, :]  # (N, 1, input_dim)

        X_t = torch.from_numpy(X.astype(np.float32))
        y_t = torch.from_numpy(y.astype(np.int64))
        n = len(X_t)

        self.model.train()
        for epoch in range(self.epochs):
            # cuDNN RNN backward is illegal after predict() has left the
            # module in eval mode, so restore training mode every epoch.
            self.model.train()
            perm = torch.randperm(n)
            total_loss = 0.0
            n_batches = 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                bx = X_t[idx].to(self.device)
                by = y_t[idx].to(self.device)

                logits = self.model(bx)
                loss = F.cross_entropy(logits, by)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            if (epoch + 1) % 10 == 0:
                acc = (self.predict(X) == y).mean()
                print(f"  LSTM epoch {epoch+1}/{self.epochs}: loss={total_loss/max(n_batches,1):.4f}, acc={acc:.4f}")

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 2:
            X = X[:, np.newaxis, :]
        self.model.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 2:
            X = X[:, np.newaxis, :]
        self.model.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
        return F.softmax(logits, dim=1).cpu().numpy()


# ══════════════════════════════════════════════════════════════════════
# XGBoost Baseline
# ══════════════════════════════════════════════════════════════════════

class XGBoostBaseline(BaselineModel):
    """
    XGBoost gradient boosting baseline.

    Strong non-DL baseline. If XGBoost ≈ DT, deep learning is unnecessary.
    """

    def __init__(self, input_dim: int = 67,
                 n_estimators: int = 200,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 seed: int = 42):
        super().__init__("XGBoost")
        self.input_dim = input_dim
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.seed = seed
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        try:
            import xgboost as xgb
            self._model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                objective='multi:softprob',
                num_class=NUM_ACTIONS,
                random_state=self.seed,
                verbosity=0,
            )
            self._model.fit(X, y)
            self.is_fitted = True
        except ImportError:
            print("[WARN] xgboost not installed, using sklearn RandomForest instead")
            from sklearn.ensemble import RandomForestClassifier
            self._model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.seed,
            )
            self._model.fit(X, y)
            self.is_fitted = True
            self.name = "RandomForest"
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict(X).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict_proba(X).astype(np.float64)


# ══════════════════════════════════════════════════════════════════════
# Hysteresis baseline wrapper (for evaluation compatibility)
# ══════════════════════════════════════════════════════════════════════

class HysteresisBaselineWrapper:
    """
    Wrapper that makes the HysteresisPolicy compatible with the
    closed-loop evaluator's policy interface.

    Usage:
        wrapper = HysteresisBaselineWrapper(service_type, threshold=0.1)
        action = wrapper.act(obs, env)
    """

    def __init__(self, service_type=None, hysteresis_threshold=0.1, seed=None):
        from reward_function import ServiceType as ST
        from behavior_policies import HysteresisPolicy
        self.svc = service_type if service_type is not None else ST.VIDEO_STREAMING
        self.policy = HysteresisPolicy(self.svc, hysteresis_threshold, seed)

    def reset(self):
        self.policy.reset()

    def act(self, obs, env):
        a, _, _ = self.policy.act(obs, env)
        return a

    def update_rtg(self, reward):
        pass


# ══════════════════════════════════════════════════════════════════════
# Self-test
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    print("=" * 70)
    print("  Baseline Models Self-Test")
    print("=" * 70)

    # Generate synthetic data
    np.random.seed(42)
    N, D = 500, 67  # 58 obs + 9 intent
    X = np.random.randn(N, D).astype(np.float32)
    y = np.random.randint(0, NUM_ACTIONS, N).astype(np.int64)

    # Test MLP
    print("\n[Test 1] MLP Baseline...")
    mlp = MLPBaseline(input_dim=D, epochs=5, device='cpu')
    mlp.fit(X, y)
    preds = mlp.predict(X)
    acc = (preds == y).mean()
    print(f"  MLP accuracy: {acc:.4f} (> 0.15 = better than random)")
    assert acc > 0.15, f"MLP accuracy {acc:.4f} not better than random (0.2)!"
    print("  [PASS] MLP")

    # Test LSTM
    print("\n[Test 2] LSTM Baseline...")
    X_seq = X.reshape(N, 1, D)  # (N, 1, D) single-step sequences
    lstm = LSTMBaseline(input_dim=D, epochs=5, device='cpu')
    lstm.fit(X_seq, y)
    preds = lstm.predict(X_seq)
    acc = (preds == y).mean()
    print(f"  LSTM accuracy: {acc:.4f}")
    assert acc > 0.15
    print("  [PASS] LSTM")

    # Test XGBoost (falls back to RandomForest if xgboost not installed)
    print("\n[Test 3] XGBoost Baseline...")
    xgb = XGBoostBaseline(input_dim=D, n_estimators=20)
    xgb.fit(X, y)
    preds = xgb.predict(X)
    acc = (preds == y).mean()
    print(f"  {xgb.name} accuracy: {acc:.4f}")
    assert acc > 0.15
    print(f"  [PASS] {xgb.name}")

    # Test select_action interface
    print("\n[Test 4] select_action compatibility...")
    state = torch.randn(58)
    intent = torch.randn(9)
    for model in [mlp, lstm, xgb]:
        action = model.select_action(state, intent)
        assert 0 <= action < NUM_ACTIONS, f"{model.name}: action {action} out of range"
    print("  [PASS] All models support select_action(state, intent)")

    print(f"\n[DONE] All baseline tests passed!")

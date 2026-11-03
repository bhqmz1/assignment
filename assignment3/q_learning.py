"""Tabular Q-learning for the blood-glucose environment."""

from __future__ import annotations

import random
from typing import Dict, Iterable, List, Sequence, Tuple


Episode = Sequence[Tuple[str, str, float, str, bool]]


class QLearningAgent:
    """Off-policy tabular Q-learning agent following Assignment 3's protocol."""

    def __init__(
        self,
        states: Sequence[str],
        actions: Sequence[str],
        gamma: float = 0.9,
        alpha: float = 0.5,
        epsilon: float = 0.3,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
        seed=None,
    ):
        if not states:
            raise ValueError("states must not be empty")
        if not actions:
            raise ValueError("actions must not be empty")
        if not 0.0 <= float(gamma) <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 < float(alpha) <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not 0.0 < float(epsilon_decay) <= 1.0:
            raise ValueError("epsilon_decay must be in (0, 1]")
        if not 0.0 <= float(epsilon_min) <= 1.0:
            raise ValueError("epsilon_min must be in [0, 1]")

        self.states: List[str] = list(states)
        self.actions: List[str] = list(actions)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.q_table: Dict[str, Dict[str, float]] = {
            state: {action: 0.0 for action in self.actions}
            for state in self.states
        }

    def learn(self, episodes: Iterable[Episode], mode: str = "fixed") -> None:
        """Perform ordered offline updates without sampling any actions.

        ``mode`` is accepted for protocol compatibility.  Exploration belongs
        to the optional online experiment, so both modes use all supplied
        transitions without an epsilon-greedy choice here.
        """
        del mode
        self.reset()
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.update(state, action, reward, next_state, done)

    def update(
        self, state: str, action: str, reward: float, next_state: str, done: bool
    ) -> None:
        """Apply one tabular Q-learning update."""
        if state not in self.q_table or action not in self.q_table[state]:
            return

        current = self.q_table[state][action]
        if done:
            target = float(reward)
        else:
            target = float(reward) + self.gamma * self._max_q(next_state)
        self.q_table[state][action] = (
            (1.0 - self.alpha) * current + self.alpha * target
        )

    def _max_q(self, state: str) -> float:
        values = self.q_table.get(state)
        if not values:
            return 0.0
        return max(values[action] for action in self.actions)

    def get_q_value(self, state: str, action: str) -> float:
        """Return Q(state, action), or zero for an unknown pair."""
        return float(self.q_table.get(state, {}).get(action, 0.0))

    def get_policy(self, state: str) -> str:
        """Return the greedy action, breaking ties by action-list order."""
        values = self.q_table.get(state)
        if not values:
            return self.actions[0]
        best_action = self.actions[0]
        best_value = values[best_action]
        for action in self.actions[1:]:
            if values[action] > best_value:
                best_action = action
                best_value = values[action]
        return best_action

    def select_action(self, state: str, training: bool = False) -> str:
        """Choose an epsilon-greedy action for optional online collection."""
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_epsilon(self) -> float:
        """Decay epsilon once, usually after an online training episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def reset(self) -> None:
        """Reset all learned values to zero."""
        self.q_table = {
            state: {action: 0.0 for action in self.actions}
            for state in self.states
        }

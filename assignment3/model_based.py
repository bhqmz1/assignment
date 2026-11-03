"""Model-based reinforcement learning for the blood-glucose environment.

The agent learns transition and reward models from experience, then solves
the estimated MDP with synchronous value iteration.  Only the Python
standard library is used.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple


Episode = Sequence[Tuple[str, str, float, str, bool]]


class ModelBasedAgent:
    """Tabular model-based agent following the Assignment 3 protocol.

    ``learn_model`` estimates

        P_hat(s' | s, a) = N(s, a, s') / N(s, a)
        R_hat(s, a)      = mean(reward | s, a)

    Unvisited state-action pairs use a uniform transition distribution and
    zero reward.  ``run_value_iteration`` computes Q(s, a) from the learned
    model using V(B1) = 0 for the terminal hypoglycaemia state.
    """

    def __init__(
        self,
        states: Sequence[str],
        actions: Sequence[str],
        gamma: float = 0.9,
        seed=None,
    ):
        del seed  # Planning is deterministic once the model has been learned.
        if not states:
            raise ValueError("states must not be empty")
        if not actions:
            raise ValueError("actions must not be empty")
        if not 0.0 <= float(gamma) <= 1.0:
            raise ValueError("gamma must be in [0, 1]")

        self.states: List[str] = list(states)
        self.actions: List[str] = list(actions)
        self.gamma = float(gamma)
        self.terminal_states = {"B1"} if "B1" in self.states else set()

        self._visits: Dict[Tuple[str, str], int] = {}
        self._transition_counts: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._reward_sums: Dict[Tuple[str, str], float] = {}

        self.values: Dict[str, float] = {s: 0.0 for s in self.states}
        self.q_values: Dict[str, Dict[str, float]] = {
            s: {a: 0.0 for a in self.actions} for s in self.states
        }
        self.policy = {s: self.actions[0] for s in self.states}
        self.iterations = 0
        self.converged = False

    def learn_model(self, episodes: Iterable[Episode]) -> None:
        """Estimate P_hat and R_hat from a supplied collection of episodes."""
        self._visits.clear()
        self._transition_counts.clear()
        self._reward_sums.clear()

        known_states = set(self.states)
        known_actions = set(self.actions)
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                del done  # The transition itself contains all model information.
                if state not in known_states or action not in known_actions:
                    continue
                key = (state, action)
                self._visits[key] = self._visits.get(key, 0) + 1
                self._reward_sums[key] = self._reward_sums.get(key, 0.0) + float(
                    reward
                )

                counts = self._transition_counts.setdefault(key, {})
                if next_state in known_states:
                    counts[next_state] = counts.get(next_state, 0) + 1

        # A learned-model change invalidates the old planning result.
        self.values = {s: 0.0 for s in self.states}
        self.q_values = {
            s: {a: 0.0 for a in self.actions} for s in self.states
        }
        self.policy = {s: self.actions[0] for s in self.states}
        self.iterations = 0
        self.converged = False

    def get_transition(self, state: str, action: str) -> Dict[str, float]:
        """Return the estimated next-state distribution for ``(state, action)``."""
        counts = self._transition_counts.get((state, action))
        if not counts:
            probability = 1.0 / len(self.states)
            return {next_state: probability for next_state in self.states}

        total = sum(counts.values())
        return {next_state: count / total for next_state, count in counts.items()}

    def get_reward(self, state: str, action: str) -> float:
        """Return the empirical mean immediate reward for ``(state, action)``."""
        visits = self._visits.get((state, action), 0)
        if visits == 0:
            return 0.0
        return float(self._reward_sums[(state, action)] / visits)

    def run_value_iteration(
        self, theta: float = 1e-4, max_iterations: int = 1000
    ) -> None:
        """Solve the estimated model with synchronous Bellman updates."""
        if theta < 0.0:
            raise ValueError("theta must be non-negative")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")

        self.values = {s: 0.0 for s in self.states}
        self.iterations = 0
        self.converged = False

        for iteration in range(max_iterations):
            old_values = dict(self.values)
            max_delta = 0.0
            for state in self.states:
                if state in self.terminal_states:
                    new_value = 0.0
                else:
                    new_value = max(
                        self._one_step_q_with_values(
                            state, action, old_values
                        )
                        for action in self.actions
                    )
                self.values[state] = new_value
                max_delta = max(max_delta, abs(new_value - old_values[state]))

            self.iterations = iteration + 1
            if max_delta < theta:
                self.converged = True
                break

        self.q_values = {
            state: {
                action: self._one_step_q_with_values(
                    state, action, self.values
                )
                for action in self.actions
            }
            for state in self.states
        }
        self.policy = {
            state: self._argmax_action(self.q_values[state])
            for state in self.states
        }

    def _one_step_q_with_values(
        self, state: str, action: str, values: Dict[str, float]
    ) -> float:
        expected_future = sum(
            probability * values.get(next_state, 0.0)
            for next_state, probability in self.get_transition(
                state, action
            ).items()
        )
        return self.get_reward(state, action) + self.gamma * expected_future

    def _argmax_action(self, action_values: Dict[str, float]) -> str:
        best_action = self.actions[0]
        best_value = action_values[best_action]
        for action in self.actions[1:]:
            if action_values[action] > best_value:
                best_action = action
                best_value = action_values[action]
        return best_action

    def get_value(self, state: str) -> float:
        """Return the value of ``state`` under the current model solution."""
        return float(self.values.get(state, 0.0))

    def get_policy(self, state: str) -> str:
        """Return the greedy action, breaking ties by action-list order."""
        if state not in self.policy:
            return self.actions[0]
        return self.policy[state]

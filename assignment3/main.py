"""Reproduce the Assignment 3 experiments and report figures.

Run from the directory that contains the course-provided ``glucose_env.py``
(or set PYTHONPATH so that it can be imported):

    python assignment3/main.py

All figures are written to ``assignment3/figures`` and numeric results to
``assignment3/results.json``.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = SCRIPT_DIR / "figures"
RESULTS_PATH = SCRIPT_DIR / "results.json"

# Allow the unmodified course environment to remain beside this submission.
for candidate in (
    SCRIPT_DIR,
    SCRIPT_DIR.parent,
    SCRIPT_DIR / "extracted",
):
    if (candidate / "glucose_env.py").exists():
        sys.path.insert(0, str(candidate))
        break

try:
    from glucose_env import ACTION_NAMES, STATE_NAMES, GlucoseEnv
    from glucose_env import collect_random_episodes
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Cannot import glucose_env.py. Keep the course-provided file beside "
        "the assignment or add its directory to PYTHONPATH."
    ) from exc

from model_based import ModelBasedAgent
from q_learning import QLearningAgent


DATA_EPISODES = 2000
DATA_SEED = 2026
EVAL_EPISODES = 500
EVAL_SEED = 900_000
ABLATION_SIZES = (500, 1000, 2000)
ONLINE_EPISODES = 1000
ONLINE_SEEDS = (11, 22, 33, 44, 55)
ROLLING_WINDOW = 50

ACTION_LABELS = {
    "w": "w (wait)",
    "g": "g (glucose)",
    "i1": "i1 (small insulin)",
    "i2": "i2 (large insulin)",
}
ACTION_COLORS = {
    "w": "#6b7280",
    "g": "#16a34a",
    "i1": "#2563eb",
    "i2": "#9333ea",
}


def _mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = float(np.mean(values))
    se = (
        float(np.std(values, ddof=1) / np.sqrt(len(values)))
        if len(values) > 1
        else 0.0
    )
    return mean, se


def evaluate_policy(
    agent,
    n_episodes: int = EVAL_EPISODES,
    seed: int = EVAL_SEED,
) -> Dict[str, object]:
    """Evaluate a greedy policy with undiscounted episodic returns."""
    returns = []
    lengths = []
    target_steps = 0
    total_steps = 0
    b1_terminations = 0

    for episode in range(n_episodes):
        env = GlucoseEnv(seed=seed + episode)
        state = env.reset()
        episode_return = 0.0
        steps = 0
        done = False
        while not done:
            action = agent.get_policy(state)
            next_state, reward, done, _ = env.step(action)
            episode_return += reward
            steps += 1
            total_steps += 1
            if next_state == "B3":
                target_steps += 1
            state = next_state

        returns.append(episode_return)
        lengths.append(steps)
        if state == "B1":
            b1_terminations += 1

    mean_return, return_se = _mean_and_se(returns)
    return {
        "mean_return": mean_return,
        "return_se": return_se,
        "target_fraction": target_steps / total_steps if total_steps else 0.0,
        "b1_termination_rate": b1_terminations / n_episodes,
        "mean_episode_steps": float(np.mean(lengths)),
        "min_return": min(returns),
        "max_return": max(returns),
    }


def count_state_actions(episodes) -> Dict[str, Dict[str, int]]:
    counts = {state: {action: 0 for action in ACTION_NAMES} for state in STATE_NAMES}
    for episode in episodes:
        for state, action, _, _, _ in episode:
            counts[state][action] += 1
    return counts


def policy_dict(agent) -> Dict[str, str]:
    return {state: agent.get_policy(state) for state in STATE_NAMES}


def policy_agreement(policy_a: Dict[str, str], policy_b: Dict[str, str]) -> float:
    states = [state for state in STATE_NAMES if state != "B1"]
    matches = sum(policy_a[state] == policy_b[state] for state in states)
    return matches / len(states)


def train_online_q_learning(mode: str, seed: int) -> Dict[str, object]:
    """Train Q-learning from online interaction and save its return curve."""
    if mode not in {"fixed", "decaying"}:
        raise ValueError(f"Unknown online mode: {mode}")

    agent = QLearningAgent(
        states=STATE_NAMES,
        actions=ACTION_NAMES,
        gamma=0.9,
        alpha=0.5,
        epsilon=0.3,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=seed,
    )
    episode_returns = []

    for episode in range(ONLINE_EPISODES):
        env = GlucoseEnv(seed=1_500_000 + seed * 10_000 + episode)
        state = env.reset()
        done = False
        episode_return = 0.0
        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            episode_return += reward
            state = next_state
        episode_returns.append(episode_return)
        if mode == "decaying":
            agent.decay_epsilon()

    final_eval = evaluate_policy(agent, n_episodes=200, seed=EVAL_SEED + 200_000)
    return {
        "returns": episode_returns,
        "final_epsilon": agent.epsilon,
        "final_eval": final_eval,
        "policy": policy_dict(agent),
    }


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="valid")


def save_visit_figure(counts: Dict[str, Dict[str, int]]) -> None:
    matrix = np.array(
        [[counts[state][action] for action in ACTION_NAMES] for state in STATE_NAMES]
    )
    flat = sorted(int(value) for value in matrix.ravel())

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.15, 1.55]}
    )
    image = axes[0].imshow(matrix, cmap="YlGnBu", aspect="auto")
    axes[0].set_xticks(range(len(ACTION_NAMES)))
    axes[0].set_xticklabels(ACTION_NAMES)
    axes[0].set_yticks(range(len(STATE_NAMES)))
    axes[0].set_yticklabels(STATE_NAMES)
    axes[0].set_xlabel("Action")
    axes[0].set_ylabel("State")
    axes[0].set_title("Visits for each (s, a)")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            color = "white" if value > matrix.max() * 0.55 else "#111827"
            axes[0].text(col, row, str(value), ha="center", va="center", color=color)
    fig.colorbar(image, ax=axes[0], shrink=0.82, label="Visit count")

    pair_labels = [f"{state}/{action}" for state in STATE_NAMES for action in ACTION_NAMES]
    colors = ["#dc2626" if value < 50 else "#2563eb" for value in flat]
    axes[1].bar(range(len(flat)), flat, color=colors, width=0.82)
    axes[1].axhline(
        50, color="#dc2626", linestyle="--", linewidth=1.2, label="Sparse threshold: 50"
    )
    axes[1].set_xticks(range(len(pair_labels)))
    axes[1].set_xticklabels(pair_labels, rotation=90, fontsize=6)
    axes[1].set_ylabel("Visit count")
    axes[1].set_xlabel("State/action pair (sorted by count)")
    axes[1].set_title("Distribution of pair visit counts")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(f"Training-data coverage: {DATA_EPISODES} random episodes")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_visit_counts.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_model_figure(model: ModelBasedAgent) -> None:
    values = [model.get_value(state) for state in STATE_NAMES]
    q_matrix = np.array(
        [
            [model.q_values[state][action] for action in ACTION_NAMES]
            for state in STATE_NAMES
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    bars = axes[0].bar(STATE_NAMES, values, color="#0f766e")
    axes[0].axhline(0, color="#111827", linewidth=0.8)
    axes[0].set_ylabel("Estimated state value")
    axes[0].set_title("Model-based value function")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.35 if value >= 0 else -0.65),
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
        )

    image = axes[1].imshow(q_matrix, cmap="RdYlGn", aspect="auto")
    axes[1].set_xticks(range(len(ACTION_NAMES)))
    axes[1].set_xticklabels(ACTION_NAMES)
    axes[1].set_yticks(range(len(STATE_NAMES)))
    axes[1].set_yticklabels(STATE_NAMES)
    axes[1].set_xlabel("Action")
    axes[1].set_ylabel("State")
    axes[1].set_title("Model-based Q(s, a)")
    for row in range(q_matrix.shape[0]):
        for col in range(q_matrix.shape[1]):
            axes[1].text(
                col,
                row,
                f"{q_matrix[row, col]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    fig.colorbar(image, ax=axes[1], shrink=0.83, label="Q value")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_model_values_q.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_ablation_figure(ablation: Dict[int, Dict[str, object]]) -> None:
    sizes = list(ablation)
    metrics = [
        ("mean_return", "Mean undiscounted return", "#2563eb"),
        ("target_fraction", "Fraction of steps in B3", "#16a34a"),
        ("b1_termination_rate", "B1 termination rate", "#dc2626"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metric_axes = axes.ravel()[:3]
    for axis, (key, label, color) in zip(metric_axes, metrics):
        means = [ablation[size]["evaluation"][key] for size in sizes]
        errors = [
            ablation[size]["evaluation"]["return_se"] if key == "mean_return" else 0.0
            for size in sizes
        ]
        axis.bar(
            [str(size) for size in sizes],
            means,
            yerr=errors if key == "mean_return" else None,
            color=color,
            alpha=0.88,
            capsize=4,
        )
        axis.set_title(label)
        axis.set_xlabel("Number of training episodes")
        axis.grid(axis="y", alpha=0.25)
        for index, value in enumerate(means):
            axis.text(index, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    coverage_axis = axes.ravel()[3]
    minimums = [ablation[size]["minimum_pair_visits"] for size in sizes]
    medians = [ablation[size]["median_pair_visits"] for size in sizes]
    positions = np.arange(len(sizes))
    width = 0.34
    coverage_axis.bar(
        positions - width / 2, minimums, width, color="#f59e0b", label="Minimum pair visits"
    )
    coverage_axis.bar(
        positions + width / 2, medians, width, color="#0ea5e9", label="Median pair visits"
    )
    coverage_axis.set_xticks(positions)
    coverage_axis.set_xticklabels([str(size) for size in sizes])
    coverage_axis.set_xlabel("Number of training episodes")
    coverage_axis.set_ylabel("Visit count")
    coverage_axis.set_title("Coverage of state-action pairs")
    coverage_axis.legend(frameon=False)
    coverage_axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Data-size ablation on the same 500 evaluation seeds")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "03_data_ablation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_q_figure(q_agent: QLearningAgent) -> None:
    q_matrix = np.array(
        [
            [q_agent.get_q_value(state, action) for action in ACTION_NAMES]
            for state in STATE_NAMES
        ]
    )
    chosen_indices = [ACTION_NAMES.index(q_agent.get_policy(state)) for state in STATE_NAMES]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.55, 0.8]})
    image = axes[0].imshow(q_matrix, cmap="RdYlGn", aspect="auto")
    axes[0].set_xticks(range(len(ACTION_NAMES)))
    axes[0].set_xticklabels(ACTION_NAMES)
    axes[0].set_yticks(range(len(STATE_NAMES)))
    axes[0].set_yticklabels(STATE_NAMES)
    axes[0].set_xlabel("Action")
    axes[0].set_ylabel("State")
    axes[0].set_title("Offline Q-learning Q(s, a)")
    for row in range(q_matrix.shape[0]):
        for col in range(q_matrix.shape[1]):
            axes[0].text(
                col,
                row,
                f"{q_matrix[row, col]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    fig.colorbar(image, ax=axes[0], shrink=0.83, label="Q value")

    policy_matrix = np.array(chosen_indices).reshape(-1, 1)
    cmap = ListedColormap([ACTION_COLORS[action] for action in ACTION_NAMES])
    axes[1].imshow(policy_matrix, cmap=cmap, vmin=-0.5, vmax=len(ACTION_NAMES) - 0.5)
    axes[1].set_xticks([0])
    axes[1].set_xticklabels(["Greedy action"])
    axes[1].set_yticks(range(len(STATE_NAMES)))
    axes[1].set_yticklabels(STATE_NAMES)
    for row, action in enumerate(q_agent.get_policy(state) for state in STATE_NAMES):
        axes[1].text(
            0, row, action, ha="center", va="center", color="white",
            fontsize=9, fontweight="bold"
        )
    axes[1].set_title("Extracted policy")
    axes[1].text(
        0.5, -0.12,
        "w = wait   |   g = glucose   |   i1 = small insulin   |   i2 = large insulin",
        transform=axes[1].transAxes, ha="center", va="top", fontsize=8
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_q_table_policy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_comparison_figure(
    model_policy: Dict[str, str],
    q_policy: Dict[str, str],
    model_eval: Dict[str, object],
    q_eval: Dict[str, object],
) -> None:
    fig = plt.figure(figsize=(14, 5.4))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 2.2])
    ax_return = fig.add_subplot(grid[0, 0])
    ax_target = fig.add_subplot(grid[0, 1])
    ax_policy = fig.add_subplot(grid[0, 2])

    labels = ["Model-based", "Q-learning"]
    colors = ["#0f766e", "#7c3aed"]
    values = [model_eval["mean_return"], q_eval["mean_return"]]
    ax_return.bar(labels, values, color=colors)
    ax_return.set_title("Mean undiscounted return")
    ax_return.grid(axis="y", alpha=0.25)
    for index, value in enumerate(values):
        ax_return.text(index, value, f"{value:.2f}", ha="center", va="bottom")

    values = [model_eval["target_fraction"], q_eval["target_fraction"]]
    ax_target.bar(labels, values, color=colors)
    ax_target.set_title("Fraction of steps in B3")
    ax_target.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
    ax_target.grid(axis="y", alpha=0.25)
    for index, value in enumerate(values):
        ax_target.text(index, value, f"{value:.3f}", ha="center", va="bottom")

    nonterminal = [state for state in STATE_NAMES if state != "B1"]
    y_positions = np.arange(len(nonterminal))
    ax_policy.set_xlim(0, 3)
    ax_policy.set_ylim(-0.7, len(nonterminal) - 0.3)
    ax_policy.invert_yaxis()
    ax_policy.axis("off")
    ax_policy.text(0.45, -0.55, "Model", ha="center", fontweight="bold")
    ax_policy.text(1.45, -0.55, "Q", ha="center", fontweight="bold")
    ax_policy.text(2.45, -0.55, "Match", ha="center", fontweight="bold")
    agreement = 0
    for row, state in enumerate(nonterminal):
        a1 = model_policy[state]
        a2 = q_policy[state]
        match = a1 == a2
        agreement += int(match)
        ax_policy.text(-0.28, row, state, ha="right", va="center", fontweight="bold")
        ax_policy.text(
            0.45, row, a1, ha="center", va="center", color="white",
            bbox={"boxstyle": "round,pad=0.3", "fc": ACTION_COLORS[a1], "ec": "none"}
        )
        ax_policy.text(
            1.45, row, a2, ha="center", va="center", color="white",
            bbox={"boxstyle": "round,pad=0.3", "fc": ACTION_COLORS[a2], "ec": "none"}
        )
        ax_policy.text(
            2.45, row, "yes" if match else "no", ha="center", va="center",
            color="#15803d" if match else "#b91c1c", fontweight="bold"
        )
    ax_policy.set_title(f"Policy agreement: {agreement}/{len(nonterminal)}")
    fig.suptitle("Model-based planning versus offline Q-learning")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_route_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_exploration_figure(exploration: Dict[str, object]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.8, 1]})
    colors = {"fixed": "#dc2626", "decaying": "#2563eb"}
    for mode in ("fixed", "decaying"):
        curves = np.array(
            [
                rolling_mean(np.asarray(seed_result["returns"]), ROLLING_WINDOW)
                for seed_result in exploration[mode]["seeds"]
            ]
        )
        mean_curve = curves.mean(axis=0)
        se_curve = curves.std(axis=0, ddof=1) / np.sqrt(curves.shape[0])
        x = np.arange(ROLLING_WINDOW, ONLINE_EPISODES + 1)
        axes[0].plot(x, mean_curve, color=colors[mode], linewidth=2, label=mode)
        axes[0].fill_between(
            x, mean_curve - 1.96 * se_curve, mean_curve + 1.96 * se_curve,
            color=colors[mode], alpha=0.16
        )
    axes[0].set_xlabel("Online training episode")
    axes[0].set_ylabel(f"Return ({ROLLING_WINDOW}-episode mean)")
    axes[0].set_title("Online learning curves over five random seeds")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    final_means = [
        exploration[mode]["final_eval_mean_return"] for mode in ("fixed", "decaying")
    ]
    final_ses = [
        exploration[mode]["final_eval_return_se"] for mode in ("fixed", "decaying")
    ]
    axes[1].bar(
        ["Fixed epsilon", "Decaying epsilon"], final_means, yerr=final_ses,
        color=[colors["fixed"], colors["decaying"]], capsize=4
    )
    axes[1].set_ylabel("Greedy evaluation return")
    axes[1].set_title("Final greedy policy after online learning")
    axes[1].grid(axis="y", alpha=0.25)
    for index, value in enumerate(final_means):
        axes[1].text(index, value, f"{value:.2f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "06_exploration_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def compact_exploration_results(exploration: Dict[str, object]) -> Dict[str, object]:
    """Drop per-episode curves from JSON; they remain reproducible via main.py."""
    compact = {}
    for mode, mode_result in exploration.items():
        compact[mode] = {
            key: value for key, value in mode_result.items() if key != "seeds"
        }
        compact[mode]["seeds"] = [
            {
                "final_epsilon": seed_result["final_epsilon"],
                "final_eval": seed_result["final_eval"],
            }
            for seed_result in mode_result["seeds"]
        ]
    return compact


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Collecting {DATA_EPISODES} random episodes (seed={DATA_SEED})...")
    data = collect_random_episodes(n_episodes=DATA_EPISODES, seed=DATA_SEED)

    counts = count_state_actions(data)
    flat_counts = np.array(
        [counts[state][action] for state in STATE_NAMES for action in ACTION_NAMES]
    )
    save_visit_figure(counts)

    print("Learning the model and running synchronous value iteration...")
    model_agent = ModelBasedAgent(
        states=STATE_NAMES, actions=ACTION_NAMES, gamma=0.9
    )
    model_agent.learn_model(data)
    model_agent.run_value_iteration(theta=1e-4, max_iterations=1000)
    model_eval = evaluate_policy(
        model_agent, n_episodes=EVAL_EPISODES, seed=EVAL_SEED
    )
    save_model_figure(model_agent)

    print("Running the 500/1000/2000-episode model ablation...")
    ablation = {}
    for size in ABLATION_SIZES:
        agent = ModelBasedAgent(
            states=STATE_NAMES, actions=ACTION_NAMES, gamma=0.9
        )
        agent.learn_model(data[:size])
        agent.run_value_iteration(theta=1e-4, max_iterations=1000)
        subset_counts = count_state_actions(data[:size])
        subset_flat = np.array(
            [
                subset_counts[state][action]
                for state in STATE_NAMES
                for action in ACTION_NAMES
            ]
        )
        ablation[size] = {
            "evaluation": evaluate_policy(
                agent, n_episodes=EVAL_EPISODES, seed=EVAL_SEED
            ),
            "value_iterations": agent.iterations,
            "converged": agent.converged,
            "unvisited_pairs": int(np.count_nonzero(subset_flat == 0)),
            "minimum_pair_visits": int(subset_flat.min()),
            "median_pair_visits": float(np.median(subset_flat)),
            "policy": policy_dict(agent),
        }
    save_ablation_figure(ablation)

    print("Training offline tabular Q-learning...")
    q_agent = QLearningAgent(
        states=STATE_NAMES, actions=ACTION_NAMES, gamma=0.9, alpha=0.5
    )
    q_agent.learn(data, mode="fixed")
    q_eval = evaluate_policy(q_agent, n_episodes=EVAL_EPISODES, seed=EVAL_SEED)
    save_q_figure(q_agent)

    model_policy = policy_dict(model_agent)
    q_policy = policy_dict(q_agent)
    comparison = {
        "policy_agreement": policy_agreement(model_policy, q_policy),
        "matching_states": [
            state
            for state in STATE_NAMES
            if state != "B1" and model_policy[state] == q_policy[state]
        ],
        "different_states": [
            state
            for state in STATE_NAMES
            if state != "B1" and model_policy[state] != q_policy[state]
        ],
    }
    save_comparison_figure(model_policy, q_policy, model_eval, q_eval)

    print("Running five-seed fixed/decaying epsilon online experiment...")
    exploration = {}
    for mode in ("fixed", "decaying"):
        seed_results = []
        for seed in ONLINE_SEEDS:
            seed_results.append(train_online_q_learning(mode, seed))
        final_means = [
            result["final_eval"]["mean_return"] for result in seed_results
        ]
        final_mean, final_se = _mean_and_se(final_means)
        exploration[mode] = {
            "seeds": seed_results,
            "final_eval_mean_return": final_mean,
            "final_eval_return_se": final_se,
            "final_epsilon_mean": statistics.fmean(
                result["final_epsilon"] for result in seed_results
            ),
        }
    save_exploration_figure(exploration)

    results = {
        "configuration": {
            "data_episodes": DATA_EPISODES,
            "data_seed": DATA_SEED,
            "evaluation_episodes": EVAL_EPISODES,
            "evaluation_seed": EVAL_SEED,
            "online_episodes": ONLINE_EPISODES,
            "online_seeds": list(ONLINE_SEEDS),
            "rolling_window": ROLLING_WINDOW,
        },
        "coverage": {
            "state_action_counts": counts,
            "total_transition_samples": int(flat_counts.sum()),
            "unvisited_pairs": int(np.count_nonzero(flat_counts == 0)),
            "pairs_below_50_visits": int(np.count_nonzero(flat_counts < 50)),
            "minimum_pair_visits": int(flat_counts.min()),
            "median_pair_visits": float(np.median(flat_counts)),
            "maximum_pair_visits": int(flat_counts.max()),
        },
        "model_based": {
            "evaluation": model_eval,
            "value_iterations": model_agent.iterations,
            "converged": model_agent.converged,
            "values": model_agent.values,
            "q_values": model_agent.q_values,
            "policy": model_policy,
        },
        "ablation": {
            str(size): value for size, value in ablation.items()
        },
        "q_learning": {
            "evaluation": q_eval,
            "q_table": q_agent.q_table,
            "policy": q_policy,
        },
        "comparison": comparison,
        "online_exploration": compact_exploration_results(exploration),
    }
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nQuick summary")
    print(
        f"Model: return={model_eval['mean_return']:.3f}, "
        f"B3={model_eval['target_fraction']:.3f}, "
        f"B1={model_eval['b1_termination_rate']:.3f}"
    )
    print(
        f"Q: return={q_eval['mean_return']:.3f}, "
        f"B3={q_eval['target_fraction']:.3f}, "
        f"B1={q_eval['b1_termination_rate']:.3f}"
    )
    print(f"Policy agreement: {comparison['policy_agreement']:.1%}")
    print(f"Results: {RESULTS_PATH}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()

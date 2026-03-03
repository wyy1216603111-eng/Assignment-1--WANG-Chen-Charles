import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snake_rl import SnakeQLearningGame


def save_csv(records: list[dict], csv_path: Path):
    if not records:
        return
    fieldnames = list(records[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def save_plots(records: list[dict], out_dir: Path):
    x = [r["after_episodes"] for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(x, [r["eval_avg_score"] for r in records], marker="o", label="Eval Avg Score")
    ax1.plot(x, [r["eval_max_score"] for r in records], marker="s", label="Eval Max Score")
    ax1.set_title("Evaluation Score")
    ax1.set_xlabel("Training Episodes")
    ax1.set_ylabel("Score")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(x, [r["eval_avg_survival_steps"] for r in records], marker="o", label="Eval Avg Survival Steps")
    ax2.plot(x, [r["eval_max_survival_steps"] for r in records], marker="s", label="Eval Max Survival Steps")
    ax2.set_title("Evaluation Survival Steps")
    ax2.set_xlabel("Training Episodes")
    ax2.set_ylabel("Steps")
    ax2.grid(alpha=0.3)
    ax2.legend()

    ax3.plot(x, [r["eval_avg_reward"] for r in records], marker="o", label="Eval Avg Reward")
    ax3.plot(x, [r["train_avg_reward_recent"] for r in records], marker="s", label="Train Avg Reward (Recent Blocks)")
    ax3.set_title("Reward Curve")
    ax3.set_xlabel("Training Episodes")
    ax3.set_ylabel("Reward")
    ax3.grid(alpha=0.3)
    ax3.legend()

    ax4.plot(x, [r["epsilon"] for r in records], marker="o", label="Epsilon")
    ax4.plot(x, [r["q_states"] for r in records], marker="s", label="Q States")
    ax4.set_title("Exploration & Q-table Growth")
    ax4.set_xlabel("Training Episodes")
    ax4.grid(alpha=0.3)
    ax4.legend()

    fig.suptitle("Snake Q-learning Report (3000 episodes, max 500 steps/episode)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "training_report.png", dpi=180)
    plt.close(fig)


def main():
    total_episodes = 3000
    eval_every = 100
    eval_episodes = 30
    max_steps_per_episode = 500

    game = SnakeQLearningGame()
    records = game.train_with_periodic_evaluation(
        total_episodes=total_episodes,
        eval_every=eval_every,
        eval_episodes=eval_episodes,
        max_steps_per_episode=max_steps_per_episode,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("reports") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "evaluation_metrics.csv"
    save_csv(records, csv_path)
    save_plots(records, out_dir)

    print(f"Done. Report files are saved in: {out_dir.resolve()}")
    print(f"- CSV: {csv_path.name}")
    print("- PNG: training_report.png")


if __name__ == "__main__":
    main()

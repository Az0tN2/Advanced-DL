from pathlib import Path
import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback, CallbackList
)

from train_lunar import LearningLog, evaluate, CONDITIONS

OUT = Path("lunar_results")
ADDITIONAL_STEPS = 1_000_000
NAME = "ppo_128_extended"

# Preserve the updated experimental conditions
CONDITIONS["low_gravity"] = {"gravity": -8.5}
CONDITIONS["high_gravity"] = {"gravity": -11.5}


def main():
    torch.set_num_threads(2)

    # Recreate the original training environment
    env = make_vec_env(
        "LunarLander-v3",
        n_envs=4,
        seed=43
    )

    # Load the previously trained model
    model = PPO.load(
        OUT / "ppo_128.zip",
        env=env,
        device="cpu"
    )

    print("Starting extended training")
    print("Previous steps:", model.num_timesteps)

    # Continue training without resetting the step counter
    model.learn(
        total_timesteps=ADDITIONAL_STEPS,
        reset_num_timesteps=False,
        callback=CallbackList([
            LearningLog(NAME),
            CheckpointCallback(
                save_freq=12500,
                save_path=str(OUT),
                name_prefix=NAME
            )
        ])
    )

    model.save(OUT / NAME)
    env.close()

    # Evaluate using the original evaluation seeds
    rows = evaluate(
        model, "standard", range(1000, 1020)
    )

    # Repeat robustness experiments
    for condition in CONDITIONS:
        rows.extend(
            evaluate(model, condition, range(2000, 2030))
        )

    results = pd.DataFrame(rows)
    results["model"] = NAME

    results.to_csv(
        OUT / "extended_evaluation.csv",
        index=False
    )

    print(results.groupby("condition")["return"]
          .agg(["mean", "std"]))

    # Combine original and extended learning curves
    original = pd.read_csv(
        OUT / "ppo_128_learning.csv"
    )
    extended = pd.read_csv(
        OUT / f"{NAME}_learning.csv"
    )

    combined = pd.concat(
        [original, extended], ignore_index=True
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        combined["steps"],
        combined["return"].rolling(
            30, min_periods=1
        ).mean(),
        label="PPO 128 × 128"
    )

    plt.axvline(
        303104,
        linestyle="--",
        color="grey",
        label="Extended training begins"
    )

    plt.axhline(
        200,
        linestyle="--",
        color="green",
        label="Solved benchmark"
    )

    plt.xlabel("Environment steps")
    plt.ylabel("Episode return (30-episode moving mean)")
    plt.title("Effect of extended PPO training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUT / "extended_training.png",
        dpi=160
    )
    plt.close()

    print("Extended training completed.")


if __name__ == "__main__":
    main()

"""LunarLander PPO architecture and learning-rate experiment.
Run: python train_lunar.py. Outputs are saved incrementally in lunar_results.
"""
from pathlib import Path
import time
import gymnasium as gym
import pandas as pd
import torch
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList

OUT = Path('lunar_results')
OUT.mkdir(exist_ok=True)
STEPS = 300_000
SEED = 42
N_ENVS = 4
CONFIGS = [('ppo_64', [64, 64], 3e-4), ('ppo_32', [32, 32], 3e-4), ('ppo_128', [128, 128], 3e-4),
           ('ppo_lr', [64, 64], 1e-4)]
CONDITIONS = {
    'standard': {},
    'low_gravity': {'gravity': -8.5},
    'high_gravity': {'gravity': -11.5},
    'wind': {'enable_wind': True}
}


def evaluate(model, condition, seeds):
    """Use identical evaluation seeds for each model; success proxy is return >= 200."""
    env = gym.make('LunarLander-v3', **CONDITIONS[condition])
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        total = 0.
        length = 0
        done = False
        while not done:
            action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
            obs, r, terminated, truncated, _ = env.step(action)
            total += r
            length += 1
            done = terminated or truncated
        rows.append(
            {'condition': condition, 'seed': seed, 'return': total, 'length': length, 'return_ge_200': total >= 200})
    env.close()
    return rows


class LearningLog(BaseCallback):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.rows = []

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.rows.append(
                    {'steps': self.num_timesteps, 'return': info['episode']['r'], 'length': info['episode']['l']})
        if self.n_calls % 1000 == 0:
            pd.DataFrame(self.rows).to_csv(OUT / f'{self.name}_learning.csv', index=False)
        return True

    def _on_training_end(self):
        pd.DataFrame(self.rows).to_csv(OUT / f'{self.name}_learning.csv', index=False)


def plots():
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, _, _ in CONFIGS:
        p = OUT / f'{name}_learning.csv'
        if p.exists():
            d = pd.read_csv(p)
            if len(d): ax.plot(d.steps, d['return'].rolling(30, min_periods=1).mean(), label=name)
    ax.set(xlabel='Environment steps', ylabel='Episode return (30-episode moving mean)', title='PPO training curves')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'learning_curves.png', dpi=160)
    plt.close(fig)
    d = pd.read_csv(OUT / 'evaluation.csv')
    s = d[d.condition == 'standard'].groupby('model')['return'].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(8, 5))
    s['mean'].plot.bar(yerr=s['std'].fillna(0), ax=ax, capsize=4)
    ax.set(ylabel='Mean episode return (± SD)', title='Standard environment evaluation')
    fig.tight_layout()
    fig.savefig(OUT / 'model_comparison.png', dpi=160)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    rows = []

    def save_eval(name, model, conditions, seeds):
        for c in conditions:
            rows.extend(dict(r, model=name) for r in evaluate(model, c, seeds))
        pd.DataFrame(rows).to_csv(OUT / 'evaluation.csv', index=False)
        print(pd.DataFrame(rows).groupby(['model', 'condition'])['return'].agg(['mean', 'std']).round(1), flush=True)

    save_eval('random', None, ['standard'], range(1000, 1020))
    for name, arch, lr in CONFIGS:
        print(f'Training {name}', flush=True)
        start = time.perf_counter()
        env = make_vec_env('LunarLander-v3', n_envs=N_ENVS, seed=SEED)
        model = PPO('MlpPolicy', env, device='cpu', seed=SEED, learning_rate=lr, n_steps=1024, batch_size=128,
                    policy_kwargs={'net_arch': dict(pi=arch, vf=arch)}, verbose=1)
        model.learn(total_timesteps=STEPS, callback=CallbackList(
            [LearningLog(name), CheckpointCallback(save_freq=12500, save_path=str(OUT), name_prefix=name)]))
        model.save(OUT / name)
        env.close()
        print(f'{name}: {(time.perf_counter() - start) / 60:.1f} minutes', flush=True)
        save_eval(name, model, ['standard'], range(1000, 1020))
        plots()
    d = pd.DataFrame(rows)
    best = d[(d.model != 'random') & (d.condition == 'standard')].groupby('model')['return'].mean().idxmax()
    model = PPO.load(OUT / best, device='cpu')
    save_eval(best, model, list(CONDITIONS), range(2000, 2030))
    # Independent robustness seeds, including a standard-condition reference.
    d = pd.DataFrame(rows)
    r = d[(d.model == best) & (d.seed >= 2000)].groupby('condition')['return'].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(8, 5))
    r['mean'].plot.bar(yerr=r['std'], ax=ax, capsize=4)
    ax.set(ylabel='Mean episode return (± SD)', title=f'Robustness: {best}')
    fig.tight_layout()
    fig.savefig(OUT / 'robustness.png', dpi=160)
    plt.close(fig)
    print('Finished. Selected model:', best, flush=True)


if __name__ == '__main__': main()

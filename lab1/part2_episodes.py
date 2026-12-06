import numpy as np
import matplotlib.pyplot as plt
import config as c
from config import env, nA


def equiprobable(state=None):
    return int(c.rng.integers(nA))


def get_episode(policy, env_, seed=None):
    s, _ = env_.reset(seed=seed)
    episode = []
    while True:
        a = policy(s)
        s2, r, terminated, truncated, _ = env_.step(a)
        episode.append((s, a, r, s2, terminated, truncated))
        s = s2
        if terminated or truncated:
            return episode


def run_episodes(policy, n, env_=env, seed=c.SEED):
    c.set_seed(seed)
    rewards, lengths = [], []
    for i in range(n):
        ep = get_episode(policy, env_, seed=seed if i == 0 else None)
        rewards.append(sum(t[2] for t in ep))
        lengths.append(len(ep))
    return np.array(rewards), np.array(lengths)


def plot_episodes(rewards, lengths, title, name):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    axs[0].bar(range(1, len(rewards) + 1), rewards, color="tab:green")
    axs[0].set_title("Reward per episode")
    axs[0].set_xlabel("episode")
    axs[0].set_ylim(0, 1.15)
    axs[1].plot(range(1, len(lengths) + 1), lengths, marker="o", ms=3, color="tab:blue")
    axs[1].set_title("Episode length")
    axs[1].set_xlabel("episode")
    fig.suptitle(title)
    plt.tight_layout()
    c.save(fig, name)


N_RANDOM = 75


def compute():
    return run_episodes(equiprobable, N_RANDOM)


def run():
    c.set_seed(c.SEED)
    ep = get_episode(equiprobable, env, seed=c.SEED)
    print("(s, a, r, s', terminated, truncated)")
    for t in ep[:10]:
        print(t)
    print("steps in the example episode:", len(ep))
    rewards, lengths = compute()
    plot_episodes(rewards, lengths, f"pi1 (equiprobable), {N_RANDOM} episodes", "episodes_random.png")
    print(f"successful episodes: {int(rewards.sum())}/{N_RANDOM} ({rewards.mean():.1%})")
    print(f"mean length: {lengths.mean():.2f}")


if __name__ == "__main__":
    run()

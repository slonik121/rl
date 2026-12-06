import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym

warnings.filterwarnings("ignore")

SEED = 42
GAMMA = 0.5
K = 3000
ALPHA = 0.1
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(SEED)


def set_seed(seed):
    global rng
    rng = np.random.default_rng(seed)


env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
P = env.unwrapped.P
nS = env.observation_space.n
nA = env.action_space.n
MAP = np.array([list(r) for r in env.unwrapped.desc.astype(str)])
terminal = np.array([MAP.flat[s] in "GH" for s in range(nS)])
ARROWS = ["<", "v", ">", "^"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_v(v, title, ax, fmt=".4f", cmap="viridis"):
    sns.heatmap(np.asarray(v).reshape(4, 4), annot=True, fmt=fmt, cmap=cmap, cbar=False,
                xticklabels=False, yticklabels=False, linewidths=1, ax=ax, annot_kws={"size": 9})
    for s in range(nS):
        i, j = divmod(s, 4)
        ax.text(j + 0.06, i + 0.22, MAP[i, j], fontsize=9, color="white", fontweight="bold")
    ax.set_title(title)


def plot_q(q, title, name, fmt=".3f", cmap="viridis"):
    fig, axs = plt.subplots(1, nA, figsize=(4 * nA, 4))
    for a in range(nA):
        plot_v(q[:, a], f"action {ARROWS[a]} ({a})", axs[a], fmt, cmap)
    fig.suptitle(title)
    plt.tight_layout()
    save(fig, name)


def plot_policy(pi, title, ax):
    ax.set_xlim(0, 4)
    ax.set_ylim(4, 0)
    ax.set_aspect("equal")
    colors = {"S": "#cfe8ff", "F": "#f5f5f5", "H": "#ffb3b3", "G": "#b8f0b8"}
    for s in range(nS):
        i, j = divmod(s, 4)
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=colors[MAP[i, j]], ec="k"))
        if terminal[s]:
            ax.text(j + .5, i + .5, MAP[i, j], ha="center", va="center", fontsize=16)
        else:
            best = np.flatnonzero(np.isclose(pi[s], pi[s].max()))
            ax.text(j + .5, i + .5, "".join(ARROWS[a] for a in best), ha="center", va="center", fontsize=16)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)

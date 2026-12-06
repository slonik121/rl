import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as c
from config import nS, nA, terminal, GAMMA
import part1_values as p1
import part2_episodes as p2

N_OPT = 12


def greedy_policy(q, atol=1e-9):
    pi = np.zeros((nS, nA))
    for s in range(nS):
        best = np.flatnonzero(np.isclose(q[s], q[s].max(), atol=atol, rtol=0))
        pi[s, best[0]] = 1.0
    return pi


def policy_iteration(pi0, v0=None, gamma=GAMMA, max_iter=100):
    pi = pi0.copy()
    v = p1.policy_evaluation(pi, gamma, v0=v0)
    for it in range(1, max_iter + 1):
        new_pi = greedy_policy(p1.q_from_v(v, gamma))
        if np.array_equal(new_pi, pi):
            return pi, v, it
        pi = new_pi
        v = p1.policy_evaluation(pi, gamma, v0=v)
    return pi, v, max_iter


def matrix_policy(pi):
    def policy(s):
        p = pi[s]
        return int(np.argmax(p)) if np.isclose(p.max(), 1.0) else int(c.rng.choice(nA, p=p))
    return policy


def compute():
    pi1, _, v_pi1, q_pi1 = p1.compute()
    pi_star, v_star, n_iter = policy_iteration(pi1, v0=v_pi1)
    q_star = p1.q_from_v(v_star)
    rewards_opt, lengths_opt = p2.run_episodes(matrix_policy(pi_star), N_OPT)
    return pi_star, v_star, q_star, n_iter, rewards_opt, lengths_opt


def run():
    pi1, _, v_pi1, q_pi1 = p1.compute()
    rewards_rnd, lengths_rnd = p2.compute()
    pi_star, v_star, q_star, n_iter, rewards_opt, lengths_opt = compute()

    print(f"policy iteration converged after {n_iter} improvement steps")
    print("v* (4x4):")
    print(np.round(v_star.reshape(4, 4), 5))
    diff = (v_star - v_pi1)[~terminal]
    print("v* - v_pi1: min", diff.min().round(5), "max", diff.max().round(5))
    print("v*(start) =", round(v_star[0], 6), "; gamma^5 =", GAMMA ** 5)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    c.plot_v(v_pi1, "v_pi1", axs[0], ".5f")
    c.plot_v(v_star, "v*", axs[1], ".5f")
    c.plot_policy(pi_star, "optimal policy", axs[2])
    plt.tight_layout()
    c.save(fig, "v_star_policy.png")

    p2.plot_episodes(rewards_opt, lengths_opt, f"pi* (optimal), {N_OPT} episodes", "episodes_optimal.png")
    print(f"pi*: successful {int(rewards_opt.sum())}/{N_OPT}, mean length {lengths_opt.mean():.2f}")
    print(f"pi1 (task 5): success {rewards_rnd.mean():.1%}, mean length {lengths_rnd.mean():.2f}")

    c.plot_q(q_star, "q*(s, a)", "q_star.png", ".4f")
    c.plot_q(q_star - q_pi1, "q* - q_pi1", "q_diff.png", ".4f", "magma")
    print("q* - q_pi1: max", (q_star - q_pi1).max().round(5), "min", (q_star - q_pi1).min().round(5))
    print("greedy w.r.t. q* equals pi*:", np.array_equal(greedy_policy(q_star), pi_star))
    print("q*:")
    print(pd.DataFrame(q_star, columns=c.ARROWS, index=[f"s{s} ({c.MAP.flat[s]})" for s in range(nS)]).round(5).to_string())


if __name__ == "__main__":
    run()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as c
from config import nS, nA, P, terminal, GAMMA


def policy_evaluation(pi, gamma=GAMMA, theta=1e-12, v0=None):
    v = np.zeros(nS) if v0 is None else v0.copy()
    v[terminal] = 0.0
    while True:
        delta = 0.0
        for s in range(nS):
            if terminal[s]:
                continue
            new = sum(pi[s, a] * sum(p * (r + gamma * v[s2] * (not done)) for p, s2, r, done in P[s][a])
                      for a in range(nA))
            delta = max(delta, abs(new - v[s]))
            v[s] = new
        if delta < theta:
            return v


def bellman_linear_solve(pi, gamma=GAMMA):
    A = np.eye(nS)
    b = np.zeros(nS)
    for s in range(nS):
        if terminal[s]:
            continue
        for a in range(nA):
            for p, s2, r, done in P[s][a]:
                A[s, s2] -= gamma * pi[s, a] * p * (not terminal[s2])
                b[s] += pi[s, a] * p * r
    return np.linalg.solve(A, b)


def q_from_v(v, gamma=GAMMA):
    q = np.zeros((nS, nA))
    for s in range(nS):
        if terminal[s]:
            continue
        for a in range(nA):
            q[s, a] = sum(p * (r + gamma * v[s2] * (not terminal[s2])) for p, s2, r, done in P[s][a])
    return q


def compute():
    pi1 = np.full((nS, nA), 1 / nA)
    v_iter = policy_evaluation(pi1)
    v_lin = bellman_linear_solve(pi1)
    q_pi1 = q_from_v(v_lin)
    return pi1, v_iter, v_lin, q_pi1


def run():
    pi1, v_iter, v_lin, q_pi1 = compute()
    print(f"gamma = {GAMMA}")
    print("max |v_iter - v_linear| =", np.abs(v_iter - v_lin).max())
    print("v_pi1 (4x4):")
    print(np.round(v_lin.reshape(4, 4), 5))

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    c.plot_v(v_iter, "Policy Evaluation", axs[0], ".5f")
    c.plot_v(v_lin, "Bellman linear system", axs[1], ".5f")
    plt.tight_layout()
    c.save(fig, "v_pi1.png")

    greedy = np.zeros((nS, nA))
    for s in range(nS):
        greedy[s, np.argmax(q_pi1[s])] = 1
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
    c.plot_policy(pi1, "pi1 equiprobable", axs[0])
    c.plot_policy(greedy, "greedy w.r.t. q_pi1", axs[1])
    plt.tight_layout()
    c.save(fig, "greedy_improvement.png")

    c.plot_q(q_pi1, "q_pi1(s, a)", "q_pi1.png", ".4f")
    print("q_pi1:")
    print(pd.DataFrame(q_pi1, columns=c.ARROWS, index=[f"s{s} ({c.MAP.flat[s]})" for s in range(nS)]).round(5).to_string())


if __name__ == "__main__":
    run()

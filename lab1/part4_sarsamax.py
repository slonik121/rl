import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as c
from config import env, nS, nA, terminal, GAMMA, ALPHA, K, SEED
import part1_values as p1
import part2_episodes as p2
import part3_policy_iteration as p3

EPS_LIST = [0.1, 0.5, 0.9]
N_SEEDS = 5
N_PI2 = 75


def eps_greedy_policy(q_s, eps, rng_=None):
    g = rng_ if rng_ is not None else c.rng
    if g.random() < eps:
        return int(g.integers(len(q_s)))
    best = np.flatnonzero(np.isclose(q_s, q_s.max()))
    return int(g.choice(best))


def sarsamax(q0, eps, n_episodes=K, alpha=ALPHA, gamma=GAMMA, seed=SEED, q_ref=None):
    g = np.random.default_rng(seed)
    q = q0.copy()
    q[terminal] = 0.0
    err_hist, ret_hist = [], []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        total = 0.0
        while True:
            a = eps_greedy_policy(q[s], eps, g)
            s2, r, terminated, truncated, _ = env.step(a)
            target = r + gamma * q[s2].max() * (not terminated)
            q[s, a] += alpha * (target - q[s, a])
            total += r
            s = s2
            if terminated or truncated:
                break
        ret_hist.append(total)
        if q_ref is not None:
            err_hist.append(np.abs(q - q_ref)[~terminal].max())
    return q, np.array(err_hist), np.array(ret_hist)


def greedy_reaches_goal(q):
    ep = p2.get_episode(lambda s: int(np.argmax(q[s])), env, seed=SEED)
    return ep[-1][2] == 1.0


def make_pi2(q, eps):
    return lambda s: eps_greedy_policy(q[s], eps)


def run():
    pi1, _, v_pi1, q_pi1 = p1.compute()
    rewards_rnd, lengths_rnd = p2.compute()
    pi_star, v_star, q_star, _, rewards_opt, lengths_opt = p3.compute()

    runs = {eps: [sarsamax(q_pi1, eps, seed=SEED + i, q_ref=q_star) for i in range(N_SEEDS)] for eps in EPS_LIST}
    rows = []
    for eps in EPS_LIST:
        qs = [r[0] for r in runs[eps]]
        mse_star = [np.mean((q - q_star)[~terminal] ** 2) for q in qs]
        mse_pi1 = [np.mean((q - q_pi1)[~terminal] ** 2) for q in qs]
        mx_star = [np.abs(q - q_star)[~terminal].max() for q in qs]
        reach = [greedy_reaches_goal(q) for q in qs]
        rows.append(dict(eps=eps, MSE_vs_q_star=np.mean(mse_star), maxabs_vs_q_star=np.mean(mx_star),
                         MSE_vs_q_pi1=np.mean(mse_pi1), greedy_reaches_goal=f"{sum(reach)}/{N_SEEDS}"))
    metrics = pd.DataFrame(rows).set_index("eps")
    best_eps = float(metrics["MSE_vs_q_star"].idxmin())
    q_hat = runs[best_eps][0][0]

    print(f"errors averaged over {N_SEEDS} seeds (non-terminal states):")
    print(metrics.apply(lambda col: col.map(lambda x: f"{x:.2e}") if pd.api.types.is_float_dtype(col) else col).to_string())
    print(f"baseline MSE(q_pi1, q*) = {np.mean((q_pi1 - q_star)[~terminal] ** 2):.6f}")
    print("best eps =", best_eps)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for eps in EPS_LIST:
        axs[0].plot(np.mean([r[1] for r in runs[eps]], axis=0), label=f"eps = {eps}")
        ret = np.mean([r[2] for r in runs[eps]], axis=0)
        axs[1].plot(pd.Series(ret).rolling(100, min_periods=1).mean(), label=f"eps = {eps}")
    axs[0].set_yscale("log")
    axs[0].set_title("max |q_hat - q*| during training")
    axs[0].set_xlabel("episode")
    axs[0].legend()
    axs[1].set_title("reward (moving average, 100 episodes)")
    axs[1].set_xlabel("episode")
    axs[1].legend()
    plt.tight_layout()
    c.save(fig, "sarsamax_training.png")

    c.plot_q(q_hat, f"q_hat, SARSAmax, eps = {best_eps}", "q_hat.png", ".4f")
    c.plot_q(q_hat - q_star, "q_hat - q*", "q_hat_diff.png", ".4f", "magma")

    pi2_matrix = np.zeros((nS, nA))
    for s in range(nS):
        pi2_matrix[s] = best_eps / nA
        pi2_matrix[s, np.argmax(q_hat[s])] += 1 - best_eps
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    c.plot_policy(pi2_matrix, f"pi2, eps = {best_eps}", ax)
    c.save(fig, "pi2.png")

    rewards_pi2, lengths_pi2 = p2.run_episodes(make_pi2(q_hat, best_eps), N_PI2)
    p2.plot_episodes(rewards_pi2, lengths_pi2, f"pi2 (eps = {best_eps}), {N_PI2} episodes", "episodes_pi2.png")
    summary = pd.DataFrame({
        "task 5, pi1": [len(rewards_rnd), rewards_rnd.mean(), lengths_rnd.mean()],
        "task 8, pi*": [len(rewards_opt), rewards_opt.mean(), lengths_opt.mean()],
        f"task 14, pi2 (eps={best_eps})": [len(rewards_pi2), rewards_pi2.mean(), lengths_pi2.mean()],
    }, index=["episodes", "success rate", "mean length"]).T
    print(summary.round(3).to_string())
    r0, l0 = p2.run_episodes(make_pi2(q_hat, 0.0), N_PI2)
    print(f"extra: pi2 with eps=0: success {r0.mean():.1%}, mean length {l0.mean():.2f}")


if __name__ == "__main__":
    run()

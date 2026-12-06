import nbformat as nbf, os
OUT = "/home/claude/lab1_pidgrupa2"
M = lambda s: ("md", s.strip("\n"), False)
C = lambda s: ("code", s.strip("\n"), False)      # показ / результати
D = lambda s: ("code", s.strip("\n"), True)       # визначення (експортуються як залежності)

# ───────────────────────── ЧАСТИНА 1: налаштування, завдання 0 ─────────────────────────
P1 = dict(file="01_task0_setup.ipynb", title="Частина 1 · Завдання 0 — Середовище та параметри", deps=[], cells=[
M("""
## Завдання 0. Встановлення Gymnasium, середовище FrozenLake 4×4

Параметри середовища: `map_name="4x4"`, `is_slippery=False`.
Параметри навчання: **K ≥ 2000** епізодів (беремо K = 3000), **α ∈ [0,02; 0,2]** (беремо α = 0,1).
Для підгрупи №2: **γ = 0,5**.
"""),
D("""
# !pip install gymnasium numpy matplotlib seaborn pandas
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym
import warnings; warnings.filterwarnings("ignore")

SEED  = 42
GAMMA = 0.5      # підгрупа №2
K     = 3000     # кількість навчальних епізодів (K >= 2000)
ALPHA = 0.1      # швидкість навчання, α ∈ [0.02; 0.2]

rng = np.random.default_rng(SEED)
def set_seed(seed):
    \"\"\"Перевстановлює глобальний генератор (для відтворюваності експериментів).\"\"\"
    global rng
    rng = np.random.default_rng(seed)

env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
P   = env.unwrapped.P                     # P[s][a] = [(prob, s', reward, done), ...]
nS, nA = env.observation_space.n, env.action_space.n
MAP = np.array([list(r) for r in env.unwrapped.desc.astype(str)])   # S F F F / F H F H / ...
terminal = np.array([MAP.flat[s] in "GH" for s in range(nS)])       # термінальні стани: ями та ціль
ARROWS = ["←", "↓", "→", "↑"]             # 0=Left, 1=Down, 2=Right, 3=Up

# ── допоміжні функції візуалізації ──
def plot_v(v, title, ax=None, fmt=".4f", cmap="viridis"):
    ax = ax or plt.gca()
    sns.heatmap(np.asarray(v).reshape(4, 4), annot=True, fmt=fmt, cmap=cmap, cbar=False,
                xticklabels=False, yticklabels=False, linewidths=1, ax=ax, annot_kws={"size": 9})
    for s in range(nS):
        i, j = divmod(s, 4)
        ax.text(j + 0.06, i + 0.22, MAP[i, j], fontsize=9, color="white", fontweight="bold")
    ax.set_title(title)

def plot_q(q, title, fmt=".3f", cmap="viridis"):
    fig, axs = plt.subplots(1, nA, figsize=(4 * nA, 4))
    for a in range(nA):
        plot_v(q[:, a], f"{ARROWS[a]}  (a={a})", axs[a], fmt, cmap)
    fig.suptitle(title, fontsize=13); plt.tight_layout(); plt.show()

def plot_policy(pi, title, ax=None):
    \"\"\"pi — матриця ймовірностей (nS×nA); малюємо стрілки для найімовірніших дій.\"\"\"
    ax = ax or plt.gca()
    ax.set_xlim(0, 4); ax.set_ylim(4, 0); ax.set_aspect("equal")
    for s in range(nS):
        i, j = divmod(s, 4)
        color = {"S": "#cfe8ff", "F": "#f5f5f5", "H": "#ffb3b3", "G": "#b8f0b8"}[MAP[i, j]]
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=color, ec="k"))
        if terminal[s]:
            ax.text(j + .5, i + .5, MAP[i, j], ha="center", va="center", fontsize=16)
        else:
            best = np.flatnonzero(np.isclose(pi[s], pi[s].max()))
            ax.text(j + .5, i + .5, "".join(ARROWS[a] for a in best), ha="center", va="center", fontsize=18)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
"""),
C("""
print("Карта:"); print("\\n".join("  " + " ".join(r) for r in MAP))
print(f"\\nСтанів: {nS}, дій: {nA}  (0=←, 1=↓, 2=→, 3=↑)")
print(f"γ = {GAMMA}, K = {K}, α = {ALPHA}")
print("\\nПерехідні ймовірності P[0] (стан 0):")
for a in range(nA): print(f"  a={a} {ARROWS[a]}:", P[0][a])
"""),
M("""
**Зауваження.** Для `is_slippery=False` середовище детерміноване: кожна дія з імовірністю 1 веде в один наступний стан
(при русі в стіну агент залишається на місці). Винагорода `1` видається лише при потраплянні в ціль `G`;
ями `H` і ціль `G` — термінальні. Обмеження на довжину епізоду (`TimeLimit`) — 100 кроків.
"""),
]) 

# ───────────────────────── ЧАСТИНА 2: завдання 1–2 ─────────────────────────
P2 = dict(file="02_task1-2_value_functions.ipynb", title="Частина 2 · Завдання 1–2 — v_π1 та q_π1", deps=[1], cells=[
M("""
## Завдання 1. Функція ціни стану $v_{\\pi_1}(s)$ для рівноймовірної стратегії, γ = 0,5

Рівноймовірна стратегія: $\\pi_1(a|s)=\\tfrac14$.
Рівняння Белмана:
$$v_\\pi(s)=\\sum_a \\pi(a|s)\\sum_{s',r} p(s',r|s,a)\\,[\\,r+\\gamma v_\\pi(s')\\,],\\qquad v_\\pi(s_{term})=0.$$
"""),
D("""
def policy_evaluation(pi, gamma=GAMMA, theta=1e-12, v0=None):
    \"\"\"Ітераційне Оцінювання стратегії (Policy Evaluation).\"\"\"
    v = np.zeros(nS) if v0 is None else v0.copy()
    v[terminal] = 0.0
    while True:
        delta = 0.0
        for s in range(nS):
            if terminal[s]:
                continue
            new = sum(pi[s, a] * sum(p * (r + gamma * v[s2] * (not done)) for p, s2, r, done in P[s][a])
                      for a in range(nA))
            delta = max(delta, abs(new - v[s])); v[s] = new
        if delta < theta:
            return v

def bellman_linear_solve(pi, gamma=GAMMA):
    \"\"\"Пряме розв'язання СЛАР Белмана (I - γ P_π) x = r_π, x_i = v_π(s_i).\"\"\"
    A = np.eye(nS); b = np.zeros(nS)
    for s in range(nS):
        if terminal[s]:
            continue                      # рядок одиничний, b=0  =>  v(s)=0
        for a in range(nA):
            for p, s2, r, done in P[s][a]:
                A[s, s2] -= gamma * pi[s, a] * p * (not terminal[s2])
                b[s]     += pi[s, a] * p * r
    return np.linalg.solve(A, b), A, b

def q_from_v(v, gamma=GAMMA):
    \"\"\"Рівняння Белмана для q: q(s,a)=Σ p (r + γ v(s')).\"\"\"
    q = np.zeros((nS, nA))
    for s in range(nS):
        if terminal[s]:
            continue
        for a in range(nA):
            q[s, a] = sum(p * (r + gamma * v[s2] * (not terminal[s2])) for p, s2, r, done in P[s][a])
    return q

pi1 = np.full((nS, nA), 1 / nA)                              # рівноймовірна стратегія π1
v_pi1_iter = policy_evaluation(pi1)                           # (а) ітераційно
v_pi1_lin, A_bell, b_bell = bellman_linear_solve(pi1)         # (б) СЛАР
v_pi1 = v_pi1_lin
q_pi1 = q_from_v(v_pi1)                                       # завдання 2
"""),
C("""
print("max |v_iter - v_linear| =", np.abs(v_pi1_iter - v_pi1_lin).max())
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
plot_v(v_pi1_iter, "(а) Policy Evaluation", axs[0], fmt=".5f")
plot_v(v_pi1_lin,  "(б) Розв'язок СЛАР Белмана", axs[1], fmt=".5f")
plt.suptitle("$v_{\\\\pi_1}(s)$, γ = 0.5"); plt.tight_layout(); plt.show()
print("Значення v_pi1 (матриця 4×4):"); print(np.round(v_pi1.reshape(4, 4), 5))
"""),
M("""
**Чи бачите Ви шляхи до покращення рівноймовірної стратегії?** Так. Значення $v_{\\pi_1}$ суттєво вищі в клітинках,
близьких до цілі (правий нижній кут), і нульові/мінімальні біля ям. Отже, стратегія, жадібна відносно $q_{\\pi_1}$
(у кожному стані обирати дію з найбільшим $q_{\\pi_1}(s,a)$ — крок покращення зі *Policy Improvement Theorem*), гарантовано не гірша за
рівноймовірну в кожному стані: наприклад, поруч із ціллю слід іти прямо в ціль, а не «блукати», і уникати дій, що ведуть у ями.
Це і є основа методу Ітерації стратегії (завдання 6).
"""),
C("""
pi_greedy_q1 = np.zeros((nS, nA))
for s in range(nS):
    pi_greedy_q1[s, np.argmax(q_pi1[s])] = 1
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
plot_policy(pi1, "π1 — рівноймовірна", axs[0])
plot_policy(pi_greedy_q1, "Жадібна відносно q_π1 (покращення)", axs[1])
plt.tight_layout(); plt.show()
"""),
M("""
## Завдання 2. Функція ціни дії-стану $q_{\\pi_1}(s,a)$

$$q_\\pi(s,a)=\\sum_{s',r}p(s',r|s,a)\\,[\\,r+\\gamma v_\\pi(s')\\,].$$
"""),
C("""
plot_q(q_pi1, "$q_{\\\\pi_1}(s,a)$, γ = 0.5", fmt=".4f")
pd.DataFrame(q_pi1, columns=ARROWS, index=[f"s{s} ({MAP.flat[s]})" for s in range(nS)]).round(5)
"""),
]) 

# ───────────────────────── ЧАСТИНА 3: завдання 3–5 ─────────────────────────
P3 = dict(file="03_task3-5_episodes_random.ipynb", title="Частина 3 · Завдання 3–5 — equiprobable, get_episode, 75 епізодів", deps=[1], cells=[
M("""
## Завдання 3. Функція `equiprobable`
Повертає номер дії, обраної випадково з множини допустимих дій $\\{0,1,2,3\\}$.

## Завдання 4. Функція `get_episode`
Приймає стратегію (функція `state → action`) та екземпляр середовища; повертає епізод — список кортежів
`(попередній стан, дія, винагорода, поточний стан, terminated, truncated)`.
"""),
D("""
def equiprobable(state=None):
    \"\"\"Рівноймовірна (випадкова) стратегія: дія обирається рівноймовірно з {0,1,2,3}.\"\"\"
    return int(rng.integers(nA))

def get_episode(policy, env, seed=None):
    \"\"\"Один епізод: список (s, a, r, s', terminated, truncated).\"\"\"
    s, _ = env.reset(seed=seed)
    episode = []
    while True:
        a = policy(s)
        s2, r, terminated, truncated, _ = env.step(a)
        episode.append((s, a, r, s2, terminated, truncated))
        s = s2
        if terminated or truncated:
            return episode

def run_episodes(policy, n, env=env, seed=SEED):
    \"\"\"Виконує n епізодів; повертає (сумарні винагороди, тривалості).\"\"\"
    set_seed(seed)
    rewards, lengths = [], []
    for i in range(n):
        ep = get_episode(policy, env, seed=seed if i == 0 else None)
        rewards.append(sum(t[2] for t in ep)); lengths.append(len(ep))
    return np.array(rewards), np.array(lengths)

def plot_episodes(rewards, lengths, title):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    axs[0].bar(range(1, len(rewards) + 1), rewards, color="tab:green")
    axs[0].set_title("Винагорода за епізод"); axs[0].set_xlabel("епізод"); axs[0].set_ylabel("R"); axs[0].set_ylim(0, 1.15)
    axs[1].plot(range(1, len(lengths) + 1), lengths, marker="o", ms=3, color="tab:blue")
    axs[1].set_title("Тривалість епізоду"); axs[1].set_xlabel("епізод"); axs[1].set_ylabel("кроків")
    fig.suptitle(title); plt.tight_layout(); plt.show()
"""),
C("""
# Приклад одного епізоду
set_seed(SEED)
ep = get_episode(equiprobable, env, seed=SEED)
print("(s, a, r, s', terminated, truncated)")
for t in ep[:10]: print(t)
print(f"... всього кроків: {len(ep)}")
"""),
M("""
## Завдання 5. 75 епізодів зі стратегією $\\pi_1$ (рівноймовірною)
"""),
D("""
N_EP = 75
rewards_random, lengths_random = run_episodes(equiprobable, N_EP)
"""),
C("""
plot_episodes(rewards_random, lengths_random, "Завдання 5: π1 (рівноймовірна), 75 епізодів")
print(f"Успішних епізодів: {int(rewards_random.sum())}/{N_EP}  ({rewards_random.mean():.1%})")
print(f"Середня тривалість: {lengths_random.mean():.2f} кроків")
"""),
M("""
**Висновок.** Випадкова стратегія лише зрідка доходить до цілі (більшість епізодів закінчується в ямі), а тривалість
епізодів малоінформативна: епізод коротко обривається при падінні в яму. Це базовий рівень для порівняння
із завданнями 8 і 14.
"""),
]) 

# ───────────────────────── ЧАСТИНА 4: завдання 6–9 ─────────────────────────
P4 = dict(file="04_task6-9_policy_iteration.ipynb", title="Частина 4 · Завдання 6–9 — Ітерація стратегії, π*, v*, q*", deps=[1, 2, 3], cells=[
M("""
## Завдання 6. Ітерація стратегії (Policy Iteration)
Чергуємо **оцінювання** (`policy_evaluation`) та **покращення** (жадібна стратегія відносно $q_\\pi$) до стабілізації стратегії.
Початкові параметри: стратегія $\\pi_1$ та функція $v_{\\pi_1}$.
"""),
D("""
def greedy_policy(q, atol=1e-9):
    \"\"\"Детермінована жадібна стратегія (матриця nS×nA); при рівності — перша дія.\"\"\"
    pi = np.zeros((nS, nA))
    for s in range(nS):
        best = np.flatnonzero(np.isclose(q[s], q[s].max(), atol=atol, rtol=0))
        pi[s, best[0]] = 1.0
    return pi

def policy_iteration(pi0, v0=None, gamma=GAMMA, max_iter=100):
    pi = pi0.copy(); v = policy_evaluation(pi, gamma, v0=v0)
    history = [(pi.copy(), v.copy())]
    for it in range(1, max_iter + 1):
        q = q_from_v(v, gamma)
        new_pi = greedy_policy(q)
        if np.array_equal(new_pi, pi):               # стратегія стабільна
            return pi, v, it, history
        pi = new_pi
        v = policy_evaluation(pi, gamma, v0=v)
        history.append((pi.copy(), v.copy()))
    return pi, v, max_iter, history

def matrix_policy(pi):
    \"\"\"Перетворює матрицю стратегії на функцію state→action.\"\"\"
    def policy(s):
        p = pi[s]
        return int(np.argmax(p)) if np.isclose(p.max(), 1.0) else int(rng.choice(nA, p=p))
    return policy
"""),
M("""
## Завдання 7. Оптимальна стратегія $\\pi_*$ та $v_*(s)$; порівняння з $v_{\\pi_1}$
"""),
D("""
pi_star, v_star, n_iter, pi_hist = policy_iteration(pi1, v0=v_pi1)
q_star = q_from_v(v_star)                                       # завдання 9
"""),
C("""
print(f"Ітерація стратегії збіглась за {n_iter} ітерацій(ї) покращення.")
fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
plot_v(v_pi1, "$v_{\\\\pi_1}$ (рівноймовірна)", axs[0], fmt=".5f")
plot_v(v_star, "$v_*$ (оптимальна)", axs[1], fmt=".5f")
plot_policy(pi_star, "Оптимальна стратегія π*", axs[2])
plt.tight_layout(); plt.show()
print("v* − v_π1  (мін / макс по нетермінальних станах):",
      (v_star - v_pi1)[~terminal].min().round(5), "/", (v_star - v_pi1)[~terminal].max().round(5))
print("Перевірка: v*(старт) = γ^5 =", GAMMA ** 5, "→", round(v_star[0], 6))
"""),
M("""
**Порівняння.** $v_*(s)\\ge v_{\\pi_1}(s)$ у всіх станах — оптимальна стратегія не гірша за рівноймовірну.
Найкоротший шлях від старту до цілі має 6 кроків, тому $v_*(s_0)=\\gamma^{5}=0{,}03125$ (винагорода 1 надходить на 6-му кроці
і дисконтується на $\\gamma^5$), тоді як $v_{\\pi_1}(s_0)$ на порядки менше. Також $v_*$ зростає монотонно уздовж найкоротшого шляху до цілі.
"""),
M("""
## Завдання 8. 12 епізодів зі стратегією $\\pi_*$
"""),
D("""
rewards_opt, lengths_opt = run_episodes(matrix_policy(pi_star), 12)
"""),
C("""
plot_episodes(rewards_opt, lengths_opt, "Завдання 8: π* (оптимальна), 12 епізодів")
print(f"Успішних епізодів: {int(rewards_opt.sum())}/12; середня тривалість {lengths_opt.mean():.2f} кроків")
print(f"Для порівняння (завдання 5, π1): успіх {rewards_random.mean():.1%}, середня тривалість {lengths_random.mean():.2f}")
"""),
M("""
**Порівняння із завданням 5.** Оптимальна стратегія в детермінованому середовищі досягає цілі в **кожному** епізоді
рівно за 6 кроків (мінімальна можлива довжина шляху), тоді як рівноймовірна стратегія лише зрідка досягає цілі.
"""),
M("""
## Завдання 9. Оптимальна функція $q_*(s,a)$ та порівняння з $q_{\\pi_1}$
$$q_*(s,a)=\\sum_{s',r}p(s',r|s,a)\\,[\\,r+\\gamma v_*(s')\\,].$$
"""),
C("""
plot_q(q_star, "$q_*(s,a)$, γ = 0.5", fmt=".4f")
plot_q(q_star - q_pi1, "$q_* - q_{\\\\pi_1}$", fmt=".4f", cmap="magma")
print("max (q* − q_π1) =", (q_star - q_pi1).max().round(5), "; min =", (q_star - q_pi1).min().round(5))
print("Жадібні дії за q* збігаються з π*:", np.array_equal(greedy_policy(q_star), pi_star))
pd.DataFrame(q_star, columns=ARROWS, index=[f"s{s} ({MAP.flat[s]})" for s in range(nS)]).round(5)
"""),
M("""
**Порівняння.** $q_*(s,a)\\ge q_{\\pi_1}(s,a)$ для всіх пар (s, a). Різниця найбільша для «правильних» дій на оптимальному шляху:
$q_*$ чітко виділяє одну дію (або кілька рівноцінних), тоді як $q_{\\pi_1}$ має близькі за величиною значення для всіх дій.
"""),
]) 

# ───────────────────────── ЧАСТИНА 5: завдання 10–14 ─────────────────────────
P5 = dict(file="05_task10-14_sarsamax.ipynb", title="Частина 5 · Завдання 10–14 — ε-жадібна стратегія, SARSAmax, π2", deps=[1, 2, 3, 4], cells=[
M("""
## Завдання 10. Функція `eps_greedy_policy`
Аргументи: масив значень $q(s,\\cdot)$ для поточного стану та параметр ε. З ймовірністю ε — випадкова дія,
з ймовірністю 1−ε — жадібна (при рівності — випадковий вибір серед найкращих).
"""),
D("""
def eps_greedy_policy(q_s, eps, rng_=None):
    g = rng_ if rng_ is not None else rng
    if g.random() < eps:
        return int(g.integers(len(q_s)))
    best = np.flatnonzero(np.isclose(q_s, q_s.max()))
    return int(g.choice(best))
"""),
M("""
## Завдання 11. Метод SARSAmax
Це TD-керування з **максимумом** по наступних діях (Q-learning):
$$q(s,a)\\leftarrow q(s,a)+\\alpha\\,[\\,r+\\gamma\\max_{a'}q(s',a')-q(s,a)\\,].$$
Дії під час навчання обираються ε-жадібно; початкова функція — $q_{\\pi_1}(s,a)$. Для термінальних станів $q=0$;
для `truncated` (але не `terminated`) бутстреп зберігається.
"""),
D("""
def sarsamax(q0, eps, n_episodes=K, alpha=ALPHA, gamma=GAMMA, seed=SEED, q_ref=None):
    \"\"\"Повертає (q, історія max|q−q_ref| по епізодах, історія винагород).\"\"\"
    g = np.random.default_rng(seed)
    q = q0.copy(); q[terminal] = 0.0
    err_hist, ret_hist = [], []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        total = 0.0
        while True:
            a = eps_greedy_policy(q[s], eps, g)
            s2, r, terminated, truncated, _ = env.step(a)
            target = r + gamma * q[s2].max() * (not terminated)
            q[s, a] += alpha * (target - q[s, a])
            total += r; s = s2
            if terminated or truncated:
                break
        ret_hist.append(total)
        if q_ref is not None:
            err_hist.append(np.abs(q - q_ref)[~terminal].max())
    return q, np.array(err_hist), np.array(ret_hist)
"""),
M("""
## Завдання 12. Оцінка $\\hat q(s,a)\\approx q_*(s,a)$ для ε ∈ {0,1; 0,5; 0,9}
Для надійності кожен ε запускаємо з 5 різними seed, порівнюємо усереднені похибки відносно $q_*$ (завдання 9) та $q_{\\pi_1}$ (завдання 2).
"""),
D("""
EPS_LIST, N_SEEDS = [0.1, 0.5, 0.9], 5
runs = {eps: [sarsamax(q_pi1, eps, seed=SEED + i, q_ref=q_star) for i in range(N_SEEDS)] for eps in EPS_LIST}

def greedy_reaches_goal(q):
    \"\"\"Чи доходить жадібна стратегія (за q) до цілі, і за скільки кроків.\"\"\"
    ep = get_episode(lambda s: int(np.argmax(q[s])), env, seed=SEED)
    return (ep[-1][2] == 1.0), len(ep)

rows = []
for eps in EPS_LIST:
    qs = [r[0] for r in runs[eps]]
    mse_star = [np.mean((q - q_star)[~terminal] ** 2) for q in qs]
    mse_pi1  = [np.mean((q - q_pi1)[~terminal] ** 2) for q in qs]
    mx_star  = [np.abs(q - q_star)[~terminal].max() for q in qs]
    reach    = [greedy_reaches_goal(q)[0] for q in qs]
    rows.append(dict(eps=eps, MSE_vs_q_star=np.mean(mse_star), std=np.std(mse_star),
                     maxabs_vs_q_star=np.mean(mx_star), MSE_vs_q_pi1=np.mean(mse_pi1),
                     greedy_reaches_goal=f"{sum(reach)}/{N_SEEDS}"))
metrics = pd.DataFrame(rows).set_index("eps")
best_eps = float(metrics["MSE_vs_q_star"].idxmin())
q_hat = runs[best_eps][0][0]
"""),
C("""
print("Похибки оцінок (усереднено за", N_SEEDS, "seed; нетермінальні стани):")
display(metrics.apply(lambda c: c.map(lambda x: f"{x:.2e}") if pd.api.types.is_float_dtype(c) else c))
print(f"\\nБазовий рівень: MSE(q_π1, q*) = {np.mean((q_pi1 - q_star)[~terminal] ** 2):.6f}")
print(f"► Найкраще значення ε = {best_eps}")

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for eps in EPS_LIST:
    axs[0].plot(np.mean([r[1] for r in runs[eps]], axis=0), label=f"ε = {eps}")
    ret = np.mean([r[2] for r in runs[eps]], axis=0)
    axs[1].plot(pd.Series(ret).rolling(100, min_periods=1).mean(), label=f"ε = {eps}")
axs[0].set_yscale("log"); axs[0].set_title("max|q̂ − q*| під час навчання"); axs[0].set_xlabel("епізод"); axs[0].legend()
axs[1].set_title("Винагорода (ковзне середнє, 100 епізодів)"); axs[1].set_xlabel("епізод"); axs[1].legend()
plt.tight_layout(); plt.show()
"""),
C("""
plot_q(q_hat, f"Оцінка q̂(s,a), SARSAmax, ε = {best_eps}", fmt=".4f")
plot_q(q_hat - q_star, "q̂ − q*", fmt=".4f", cmap="magma")
"""),
M("""
**Висновок щодо вибору ε.** Початкова $q_{\\pi_1}$ сильно відрізняється від $q_*$ (MSE ≈ 0,018), а SARSAmax (off-policy) наближає її до $q_*$
лише для тих пар (s, a), які агент реально відвідує. При ε = 0,1 дослідження слабке: віддалені та «погані» дії
(наприклад, кроки в стіну чи в яму) оновлюються рідко, тому залишаються похибки (MSE ≈ 9·10⁻⁴, max ≈ 0,10).
При ε = 0,5 та ε = 0,9 усі пари (s, a) відвідуються достатньо часто, і оцінка практично збігається з $q_*$ (max-похибка ~10⁻³ і ~10⁻⁴).
Оскільки середовище детерміноване, а SARSAmax навчається off-policy, **велике ε лише допомагає**: воно покращує покриття пар (s, a).
Кращою за критерієм мінімальної похибки відносно $q_*$ обрано **ε = 0,9** (визначається автоматично в `best_eps`; ε = 0,5 майже не відстає).
**Застереження:** найкращий ε для *оцінювання* $q_*$ не обов'язково найкращий для *поведінки* — див. завдання 14.
"""),
M("""
## Завдання 13. ε-жадібна стратегія $\\pi_2$ на основі $\\hat q(s,a)$
"""),
D("""
def make_pi2(q, eps):
    return lambda s: eps_greedy_policy(q[s], eps)
pi2 = make_pi2(q_hat, best_eps)
"""),
C("""
pi2_matrix = np.zeros((nS, nA))
for s in range(nS):
    pi2_matrix[s] = best_eps / nA
    pi2_matrix[s, np.argmax(q_hat[s])] += 1 - best_eps
plot_policy(pi2_matrix, f"π2: ε-жадібна за q̂, ε = {best_eps} (стрілка — найімовірніша дія)")
plt.show()
"""),
M("""
## Завдання 14. 75 епізодів зі стратегією $\\pi_2$ та порівняння із завданнями 5, 8
"""),
D("""
rewards_pi2, lengths_pi2 = run_episodes(pi2, 75)
"""),
C("""
plot_episodes(rewards_pi2, lengths_pi2, f"Завдання 14: π2 (ε = {best_eps}), 75 епізодів")
summary = pd.DataFrame({
    "Завд. 5 — π1 (рівноймовірна)": [len(rewards_random), rewards_random.mean(), lengths_random.mean()],
    "Завд. 8 — π* (оптимальна)":    [len(rewards_opt),    rewards_opt.mean(),    lengths_opt.mean()],
    f"Завд. 14 — π2 (ε={best_eps})": [len(rewards_pi2),    rewards_pi2.mean(),    lengths_pi2.mean()],
}, index=["епізодів", "частка успіху (середня винагорода)", "середня тривалість"]).T
display(summary.round(3))

# додатково: та сама q̂, але без дослідження (ε = 0) — для наочності
r0, l0 = run_episodes(make_pi2(q_hat, 0.0), 75)
print(f"Додатково: π2 з ε=0 (суто жадібна за q̂): успіх {r0.mean():.1%}, середня тривалість {l0.mean():.2f}")
"""),
M("""
**Порівняння.** Оцінка $\\hat q$ дуже точна (практично $q_*$), тому її *жадібна* стратегія оптимальна (додатковий рядок: 100 % успіху, 6 кроків).
Але вимога завдання — ε-жадібна π2 з обраним ε = 0,9: вона діє випадково в ~90 % кроків, тому в 75 епізодах лише трохи краща за
рівноймовірну π1 (завдання 5) і набагато гірша за π* (завдання 8: 100 % успіху за 6 кроків). Отже, ε = 0,9 — найкраще для *навчання/дослідження*,
а для *експлуатації* ε слід зменшувати (наприклад, до 0,1 або 0 після навчання).
"""),
]) 

PARTS = [P1, P2, P3, P4, P5]

def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    for kind, src, *_ in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return nb

HEADER = """# Лабораторна робота №1 — Навчання з підкріпленням (FrozenLake 4×4, `is_slippery=False`)
**Підгрупа №2** · γ = 0,5 · метод: Ітерація стратегії + **SARSAmax** · ε ∈ {{0,1; 0,5; 0,9}} · епізоди: 75 / 12 / 75

{title}
"""

for i, part in enumerate(PARTS):
    cells = [M(HEADER.format(title="### " + part["title"]))]
    if part["deps"]:
        cells.append(M("### ⚙️ Залежності — код із попередніх частин\nЦі клітинки лише визначають функції та рахують проміжні результати (виконайте їх зверху вниз). "
                       "Пояснення й виведення — у відповідних частинах: " + ", ".join(PARTS[d-1]["file"] for d in part["deps"])))
        for d in part["deps"]:
            cells += [c for c in PARTS[d - 1]["cells"] if c[2]]
        cells.append(M("---\n### ▶️ Основна частина"))
    cells += part["cells"]
    nbf.write(make_nb(cells), f"{OUT}/{part['file']}")

full = [M(HEADER.format(title="### Повний ноутбук (всі завдання 0–14)"))]
for part in PARTS:
    full.append(M(f"---\n# {part['title']}"))
    full += part["cells"]
nbf.write(make_nb(full), f"{OUT}/Lab1_full_subgroup2.ipynb")

menu = [M("""
# 📚 Лабораторна робота №1 · Підгрупа №2 — МЕНЮ
**FrozenLake 4×4, `is_slippery=False`** · γ = 0,5 · Policy Iteration · SARSAmax · ε ∈ {0,1; 0,5; 0,9} · епізоди: 75 / 12 / 75

Клікніть на частину, щоб відкрити її ноутбук (усі файли лежать в одній папці). Кожна частина **самодостатня**: потрібний код
з попередніх частин уже додано в блок «Залежності».

| № | Завдання | Ноутбук |
|---|----------|---------|
| 1 | **0** — середовище, параметри (K, α, γ) | [01_task0_setup.ipynb](01_task0_setup.ipynb) |
| 2 | **1–2** — $v_{\\pi_1}$ (Policy Evaluation + СЛАР Белмана), $q_{\\pi_1}$ | [02_task1-2_value_functions.ipynb](02_task1-2_value_functions.ipynb) |
| 3 | **3–5** — `equiprobable`, `get_episode`, 75 епізодів | [03_task3-5_episodes_random.ipynb](03_task3-5_episodes_random.ipynb) |
| 4 | **6–9** — Policy Iteration, $\\pi_*$, $v_*$, 12 епізодів, $q_*$ | [04_task6-9_policy_iteration.ipynb](04_task6-9_policy_iteration.ipynb) |
| 5 | **10–14** — `eps_greedy_policy`, SARSAmax, вибір ε, $\\pi_2$, 75 епізодів | [05_task10-14_sarsamax.ipynb](05_task10-14_sarsamax.ipynb) |
| ★ | **Усе в одному** (для здачі єдиним .ipynb) | [Lab1_full_subgroup2.ipynb](Lab1_full_subgroup2.ipynb) |

> Бонусні завдання виконувати не потрібно — лише завдання підгрупи №2.

### Параметри підгрупи №2
- γ = 0,5; K = 3000 (≥ 2000); α = 0,1 ∈ [0,02; 0,2]
- Завдання 5 — 75 епізодів; завдання 8 — 12 епізодів; завдання 14 — 75 епізодів
- Завдання 6–7 — **Ітерація стратегії** (початок: π₁ і $v_{\\pi_1}$)
- Завдання 11–12 — **SARSAmax**, ε ∈ {0,1; 0,5; 0,9}
"""),
C("""
# Швидка навігація (клікабельні посилання)
from IPython.display import display, Markdown
files = ["01_task0_setup.ipynb", "02_task1-2_value_functions.ipynb", "03_task3-5_episodes_random.ipynb",
         "04_task6-9_policy_iteration.ipynb", "05_task10-14_sarsamax.ipynb", "Lab1_full_subgroup2.ipynb"]
display(Markdown("\\n".join(f"- [{f}]({f})" for f in files)))
""")]
nbf.write(make_nb(menu), f"{OUT}/00_menu.ipynb")
print("built")

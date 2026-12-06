import io
import os
import sys
from contextlib import redirect_stdout
import config
import part1_values
import part2_episodes
import part3_policy_iteration
import part4_sarsamax

PARTS = {
    "1": ("Tasks 1-2: v_pi1, q_pi1", part1_values),
    "2": ("Tasks 3-5: equiprobable, get_episode, 75 episodes", part2_episodes),
    "3": ("Tasks 6-9: policy iteration, pi*, v*, q*, 12 episodes", part3_policy_iteration),
    "4": ("Tasks 10-14: eps-greedy, SARSAmax, pi2, 75 episodes", part4_sarsamax),
}


def execute(key):
    buf = io.StringIO()
    with redirect_stdout(buf):
        PARTS[key][1].run()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(config.OUT, f"part{key}.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def menu():
    while True:
        print("\nLab 1, subgroup 2 (FrozenLake 4x4, is_slippery=False)")
        for k, (title, _) in PARTS.items():
            print(f"  {k} - {title}")
        print("  a - run all")
        print("  q - quit")
        choice = input("> ").strip().lower()
        if choice == "q":
            return
        if choice == "a":
            for k in PARTS:
                execute(k)
        elif choice in PARTS:
            execute(choice)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        menu()
    elif args[0] == "all":
        for k in PARTS:
            execute(k)
    else:
        for k in args:
            execute(k)

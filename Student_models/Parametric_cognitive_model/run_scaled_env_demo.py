import os
import json
import numpy as np

from env.environment import make_default_env

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PARAM_PATH = os.path.join(DATA_DIR, "fitted_params.json")

# ---------------------------------------------------------------------
# Hyper-parameter scaling factors for RL experiments
# (You can tune these to make the dynamics more/less aggressive.)
# ---------------------------------------------------------------------
BETA_SCALE = 20.0     # e.g. amplify fatigue accumulation 20x
GAMMA_SCALE = 2.0     # e.g. double the attention decay rate
DELTA_F = 0.05        # fatigue recovery rate per hour during rest


def load_fitted_params():
    """Load fitted parameters from JSON; provide safe defaults if missing."""
    if not os.path.exists(PARAM_PATH):
        return {"lr": 0.05, "beta": 0.01, "gamma": 0.001, "lam": 0.001}
    with open(PARAM_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_scaled_env(max_steps: int = 10, seed: int = 0):
    """
    Construct a StudentEnv using:
      - fitted lr, lam
      - scaled beta, gamma
      - explicit delta_f for fatigue recovery
    """
    params = load_fitted_params()

    lr = params["lr"]
    beta = params["beta"] * BETA_SCALE
    gamma = params["gamma"] * GAMMA_SCALE
    lam = params["lam"]

    env = make_default_env(
        max_steps=max_steps,
        rng_seed=seed,
        fixed_delta_t=1.0,   # 1 hour per step for this demo
        lr=lr,
        lam=lam,
        beta=beta,
        gamma=gamma,
        delta_f=DELTA_F,
    )
    return env


def main():
    env = build_scaled_env(max_steps=10, seed=42)

    obs = env.reset()
    print("Initial obs:", obs)

    qids = list(env.question2difficulty.keys())
    rng = np.random.default_rng(123)

    for t in range(10):
        # Randomly pick a question ID from the pool
        qid = int(rng.choice(qids))

        obs, reward, done, info = env.step(qid)

        print(
            f"t={t}, qid={info['qid']}, "
            f"correct={info['correct']}, reward={reward}, "
            f"next_obs={obs}"
        )

        if done:
            break


if __name__ == "__main__":
    main()

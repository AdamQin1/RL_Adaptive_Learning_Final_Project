import os
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# ----------------------------------------------------
# File paths (relative to the project root directory)
# ----------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRAIN_FILE = os.path.join(DATA_DIR, "train_valid_sequences_quelevel_clean_time.xlsx")
OUT_PATH = os.path.join(DATA_DIR, "fitted_params.json")


# ----------------------------------------------------
# 1. Load sequence file (xlsx or csv)
# ----------------------------------------------------
def load_sequences(seq_path: str) -> pd.DataFrame:
    """Load student sequence data from an Excel or CSV file."""
    if not os.path.exists(seq_path):
        raise FileNotFoundError(f"File not found: {seq_path}")

    if seq_path.endswith(".xlsx"):
        return pd.read_excel(seq_path)
    return pd.read_csv(seq_path)


# ----------------------------------------------------
# 2. Build step-level dataframe with session segmentation
# ----------------------------------------------------
def build_step_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert sequence-level data into step-level data.
    Introduce the concept of 'study sessions' separated by long inactivity gaps.
    """
    rows = []

    # Session break threshold: 30 minutes (in ms)
    SESSION_GAP_MS = 30 * 60 * 1000

    for _, row in df.iterrows():
        uid = row["uid"]
        qs = list(map(int, str(row["questions"]).split(",")))
        rs = list(map(int, str(row["responses"]).split(",")))
        dts = list(map(int, str(row["timedelta"]).split(",")))

        n = min(len(qs), len(rs), len(dts))
        session_idx = 0  # index within one continuous session

        for i in range(n):
            dt = dts[i]

            # If the time gap is too large, start a new learning session
            if dt > SESSION_GAP_MS:
                session_idx = 0

            rows.append((uid, session_idx, qs[i], rs[i], dt))
            session_idx += 1

    return pd.DataFrame(
        rows,
        columns=["uid", "session_position", "question", "correct", "delta_t_ms"],
    )


# ----------------------------------------------------
# 3. Fit Beta (Fatigue accumulation)
# ----------------------------------------------------
def fit_beta(step_df: pd.DataFrame, max_pos: int = 50) -> float:
    """Fit fatigue rate based on accuracy decline within a study session."""
    subset = step_df[step_df["session_position"] < max_pos]
    agg = subset.groupby("session_position")["correct"].mean()

    xs = agg.index.to_numpy(float)
    ys = agg.values.astype(float)

    if len(xs) < 5:
        return 0.001

    m, b = np.polyfit(xs, ys, 1)
    beta = max(0.0, -m)
    return float(np.clip(beta, 0.0001, 0.05))


# ----------------------------------------------------
# 4. Fit Gamma (Attention decay) and Lambda (Forgetting)
# ----------------------------------------------------
def fit_gamma_lambda(step_df: pd.DataFrame) -> Tuple[float, float]:
    """
    Fit attention decay (gamma) using shorter intervals and
    fit long-term forgetting rate (lambda) using very long intervals.
    """
    df = step_df[step_df["delta_t_ms"] > 0].copy()
    df["delta_t_hours"] = df["delta_t_ms"] / 3_600_000

    # -------- Fit Gamma: within shorter time intervals --------
    ATTENTION_MAX_HOURS = 1.0
    att_df = df[df["delta_t_hours"] <= ATTENTION_MAX_HOURS]

    if len(att_df) < 50:
        gamma = 0.001
    else:
        q25, q75 = att_df["delta_t_hours"].quantile([0.25, 0.75])
        short = att_df[att_df["delta_t_hours"] <= q25]
        long_ = att_df[att_df["delta_t_hours"] >= q75]

        if len(short) < 10 or len(long_) < 10:
            gamma = 0.001
        else:
            acc_s = short["correct"].mean()
            acc_l = long_["correct"].mean()
            eps = 1e-6
            ratio = acc_l / max(acc_s, eps)

            if ratio >= 1.0:
                gamma = 0.001
            else:
                dt_diff = long_["delta_t_hours"].mean() - short["delta_t_hours"].mean()
                gamma = -np.log(ratio) / max(dt_diff, eps)

    # -------- Fit Lambda: long time intervals --------
    FORGET_MIN_HOURS = 24.0
    forget_df = df[df["delta_t_hours"] >= FORGET_MIN_HOURS]

    if len(forget_df) < 20 or len(att_df) < 20:
        lam = 0.0005
    else:
        base_acc = att_df["correct"].mean()
        forget_acc = forget_df["correct"].mean()

        dt_base = att_df["delta_t_hours"].mean()
        dt_forget = forget_df["delta_t_hours"].mean()

        ratio = forget_acc / max(base_acc, 1e-6)
        if ratio >= 1.0:
            lam = 0.0001
        else:
            lam = -np.log(ratio) / (dt_forget - dt_base)

    return float(np.clip(gamma, 1e-4, 1.0)), float(np.clip(lam, 1e-5, 0.1))


# ----------------------------------------------------
# 5. Fit Learning Rate (LR)
# ----------------------------------------------------
def fit_lr(step_df: pd.DataFrame) -> float:
    """Fit learning rate based on repeated attempts on the same question."""
    df = step_df.sort_values(["uid", "question", "session_position"])
    groups = df.groupby(["uid", "question"])

    first_acc = []
    last_acc = []
    repeats = []

    for (_, _), g in groups:
        if len(g) >= 2:
            g = g.sort_values("delta_t_ms")
            first_acc.append(g["correct"].iloc[0])
            last_acc.append(g["correct"].iloc[-1])
            repeats.append(len(g))

    if not first_acc:
        return 0.05

    m0 = np.mean(first_acc)
    mN = np.mean(last_acc)
    n_avg = np.mean(repeats)

    eps = 1e-6
    if mN <= m0:
        lr = 0.01
    else:
        lr = (mN - m0) / max((1.0 - m0) * n_avg, eps)

    return float(np.clip(lr, 0.001, 0.5))


# ----------------------------------------------------
# Main
# ----------------------------------------------------
def main():
    print(f"Loading data from {TRAIN_FILE} ...")
    df = load_sequences(TRAIN_FILE)

    print("Building session steps (splitting by 30min breaks)...")
    step_df = build_step_df(df)

    print("Fitting Beta (fatigue)...")
    beta = fit_beta(step_df)

    print("Fitting Gamma (attention) & Lambda (forgetting)...")
    gamma, lam = fit_gamma_lambda(step_df)

    print("Fitting Learning Rate...")
    lr = fit_lr(step_df)

    params = {"beta": beta, "gamma": gamma, "lam": lam, "lr": lr}

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    print("-" * 30)
    print("Fitted params:")
    for k, v in params.items():
        print(f"  {k}: {v:.6f}")
    print("-" * 30)
    print("Saved to:", OUT_PATH)


if __name__ == "__main__":
    main()

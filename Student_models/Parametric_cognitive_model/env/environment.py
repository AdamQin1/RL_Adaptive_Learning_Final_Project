import json
import os
from typing import Dict, Optional, Tuple

import numpy as np

from .student_state import StudentState
from .student_model import prob_correct, sample_response, update_state


class StudentEnv:
    """
    A lightweight RL environment simulating student learning dynamics.
    The environment exposes step() and reset() similar to OpenAI Gym.
    """

    def __init__(
        self,
        question2difficulty: Optional[Dict[int, float]] = None,
        max_steps: int = 50,
        rng_seed: Optional[int] = None,
        fixed_delta_t: float = 1.0,
        lr: float = 0.05,
        lam: float = 0.001,
        beta: float = 0.01,
        gamma: float = 0.001,
        delta_f: float = 0.02,              # fatigue recovery rate
    ) -> None:
        """
        Args:
            question2difficulty: Mapping from question ID to difficulty in [0,1].
            max_steps          : Maximum number of steps per episode.
            rng_seed           : Random seed for reproducibility.
            fixed_delta_t      : Time gap (hours) between steps (unless overridden).
            lr                 : Learning rate for mastery updates.
            lam                : Forgetting rate.
            beta               : Fatigue accumulation rate.
            gamma              : Attention decay rate.
            delta_f            : Fatigue recovery rate during rest.
        """
        self.question2difficulty = (
            question2difficulty if question2difficulty is not None else {}
        )
        self.qids = list(self.question2difficulty.keys())

        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(rng_seed)

        self.delta_t = float(fixed_delta_t)

        self.lr = float(lr)
        self.lam = float(lam)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.delta_f = float(delta_f)

        self.state: Optional[StudentState] = None
        self.step_count = 0

    # ----------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """
        Reset the environment and return the initial observation:
        [mastery, fatigue, attention, forget_rate, last_difficulty]
        """
        self.state = StudentState(
            mastery=0.5,
            fatigue=0.0,
            attention=1.0,
            forget_rate=1.0,
            last_difficulty=0.5,
        )
        self.step_count = 0
        return self.state.as_array()

    # ----------------------------------------------------------------------

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take one step in the environment.

        Args:
            action: An integer representing a question ID.

        Returns:
            obs     : Next state as a numpy array.
            reward  : Reward for this step.
            done    : Whether the episode has ended.
            info    : Extra diagnostic info.
        """
        if self.state is None:
            raise RuntimeError("Call reset() before step().")

        self.step_count += 1

        qid = action
        difficulty = self.question2difficulty.get(qid, 0.5)

        # Sample student response
        correct = sample_response(self.state, difficulty, self.rng)

        # Reward: 1 if correct; 0 otherwise
        reward = 1.0 if correct == 1 else 0.0

        # Update internal student state
        next_state = update_state(
            state=self.state,
            correct=correct,
            difficulty=difficulty,
            delta_t=self.delta_t,
            lr=self.lr,
            lam=self.lam,
            beta=self.beta,
            gamma=self.gamma,
            delta_f=self.delta_f,
        )

        self.state = next_state
        obs = next_state.as_array()

        done = self.step_count >= self.max_steps

        return obs, reward, done, {
            "qid": qid,
            "difficulty": difficulty,
            "correct": correct,
            "step": self.step_count,
        }

    # ----------------------------------------------------------------------

    def render(self) -> None:
        """
        Print the current state for inspection.
        """
        if self.state is None:
            print("Environment not initialized. Call reset().")
            return

        print(
            f"Step: {self.step_count} | "
            f"M={self.state.mastery:.3f}, "
            f"F={self.state.fatigue:.3f}, "
            f"A={self.state.attention:.3f}, "
            f"D_last={self.state.last_difficulty:.3f}"
        )


# ======================================================================
# Utility functions
# ======================================================================

def load_question_difficulty() -> Dict[int, float]:
    """
    Load question difficulty from:
        project/data/train_valid_sequences_question_stats.csv

    The function is robust to different column names. It will try, in order:
        - (count, correct) style columns
        - precomputed error_rate / difficulty columns
        - accuracy columns (difficulty = 1 - accuracy)
    If nothing is found, all questions default to difficulty = 0.5.
    """
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(
        base_dir, "data", "train_valid_sequences_question_stats.csv"
    )

    if not os.path.exists(data_path):
        return {}

    import pandas as pd

    df = pd.read_csv(data_path)
    q2d: Dict[int, float] = {}
    eps = 1e-6

    # Try to infer column names
    cols = set(df.columns)

    # Candidates for total-attempts and correct-attempts
    total_candidates = ["count", "total", "n_attempts", "attempts", "num_attempts"]
    correct_candidates = ["correct", "n_correct", "correct_count", "num_correct"]

    total_col = next((c for c in total_candidates if c in cols), None)
    correct_col = next((c for c in correct_candidates if c in cols), None)

    # Optional precomputed difficulty / error rate columns
    error_cols = ["error_rate", "difficulty", "avg_error"]
    accuracy_cols = ["accuracy", "acc", "avg_accuracy"]

    error_col = next((c for c in error_cols if c in cols), None)
    acc_col = next((c for c in accuracy_cols if c in cols), None)

    for _, row in df.iterrows():
        qid = int(row["question"])

        if total_col is not None and correct_col is not None:
            # Classic: difficulty = 1 - (#correct / #total)
            total = max(float(row[total_col]), 1.0)
            correct = float(row[correct_col])
            difficulty = 1.0 - (correct / max(total, eps))
        elif error_col is not None:
            # If an error_rate/difficulty column already exists, use it directly
            difficulty = float(row[error_col])
        elif acc_col is not None:
            # If we only have accuracy, convert it
            accuracy = float(row[acc_col])
            difficulty = 1.0 - accuracy
        else:
            # Fallback
            difficulty = 0.5

        q2d[qid] = float(np.clip(difficulty, 0.0, 1.0))

    return q2d


def make_default_env(
    max_steps: int = 50,
    rng_seed: Optional[int] = None,
    fixed_delta_t: float = 1.0,
    lr: float = 0.05,
    lam: float = 0.001,
    beta: float = 0.01,
    gamma: float = 0.001,
    delta_f: float = 0.02,
) -> StudentEnv:
    """
    Factory function to build a StudentEnv with default difficulty mapping
    and specified cognitive dynamics parameters.
    """
    q2d = load_question_difficulty()
    return StudentEnv(
        question2difficulty=q2d,
        max_steps=max_steps,
        rng_seed=rng_seed,
        fixed_delta_t=fixed_delta_t,
        lr=lr,
        lam=lam,
        beta=beta,
        gamma=gamma,
        delta_f=delta_f,
    )

import math
from typing import Optional

import numpy as np

from .student_state import StudentState

_GLOBAL_RNG = np.random.default_rng()


def prob_correct(state: StudentState, difficulty: float) -> float:
    """
    Compute the probability of answering correctly:

        P(correct) = mastery * attention * (1 - fatigue) * (1 - 0.1 * difficulty)

    All terms are clipped into a reasonable range to avoid degenerate probabilities.
    """
    p = (
        state.mastery
        * state.attention
        * (1.0 - state.fatigue)
        * (1.0 - 0.1 * difficulty)
    )
    return float(np.clip(p, 0.01, 0.99))


def sample_response(
    state: StudentState,
    difficulty: float,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """
    Sample a binary response (1 = correct, 0 = incorrect)
    given the current state and question difficulty.
    """
    if rng is None:
        rng = _GLOBAL_RNG

    p = prob_correct(state, difficulty)
    return int(rng.random() < p)


def update_state(
    state: StudentState,
    correct: int,
    difficulty: float,
    *,
    # delta_t is measured in HOURS to be consistent with parameter fitting
    delta_t: float = 1.0,
    lr: float = 0.05,
    lam: float = 0.001,
    beta: float = 0.01,
    gamma: float = 0.001,
    delta_f: float = 0.02,
) -> StudentState:
    """
    Update the student state from S_t to S_{t+1}.

    Args:
        state    : current student state S_t
        correct  : 1 if the student answered correctly, 0 otherwise
        difficulty: difficulty score of the current question in [0, 1]
        delta_t : time gap (in hours) since the last interaction
        lr      : learning rate for mastery
        lam     : forgetting rate
        beta    : fatigue accumulation rate per unit time
        gamma   : attention decay rate per unit time
        delta_f : fatigue recovery rate per unit time

    Returns:
        A new StudentState instance representing S_{t+1}.
    """

    # Treat long gaps as a "new study session".
    # Within a session, questions are considered consecutive.
    SESSION_THRESHOLD_HOURS = 0.5
    is_rest = delta_t > SESSION_THRESHOLD_HOURS

    # ---- 1) Mastery update (performance + forgetting) ----
    if correct == 1:
        mastery_new = state.mastery + lr * (1.0 - state.mastery)
    else:
        mastery_new = state.mastery - lr * 0.2

    mastery_new = float(np.clip(mastery_new, 0.0, 1.0))

    # Forgetting over time: ForgetFactor = exp(-lam * Δt)
    forget_factor = math.exp(-lam * max(delta_t, 0.0))
    mastery_next = mastery_new * forget_factor
    mastery_next = float(np.clip(mastery_next, 0.0, 1.0))

    # ---- 2) Fatigue update (explicitly tied to Δt) ----
    if is_rest:
        # Rest phase: exponential recovery
        # F_{t+1} = F_t * (1 - delta_f)^{Δt}
        recovery_factor = (1.0 - delta_f) ** max(delta_t, 0.0)
        fatigue_next = state.fatigue * recovery_factor
    else:
        # Continuous work: fatigue accumulates with time
        # F_{t+1} = min(1, F_t + beta * Δt)
        fatigue_next = state.fatigue + beta * max(delta_t, 0.0)
        fatigue_next = min(1.0, fatigue_next)

    fatigue_next = float(np.clip(fatigue_next, 0.0, 1.0))

    # ---- 3) Attention update (also tied to Δt) ----
    if is_rest:
        # After a long break, attention is refreshed.
        attention_next = 1.0
    else:
        # Within a session, attention decays exponentially with Δt.
        # A_{t+1} = exp(-gamma * Δt)
        attention_next = math.exp(-gamma * max(delta_t, 0.0))

    attention_next = float(np.clip(attention_next, 0.0, 1.0))

    return StudentState(
        mastery=mastery_next,
        fatigue=fatigue_next,
        attention=attention_next,
        forget_rate=forget_factor,
        last_difficulty=difficulty,
    )

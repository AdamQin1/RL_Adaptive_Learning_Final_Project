# Adaptive Learning RL Agent (Phase 1 - 2)

This project implements an AI Teacher based on cognitive modeling and reinforcement learning.  
The system models student learning dynamics (mastery, attention, fatigue, forgetting) using real data, fits population-level parameters, builds a virtual student simulator, evaluates predictive accuracy, and provides an RL-ready environment.

---

# Phase 1 — Data Preparation & Feature Engineering

## Objectives
Process raw student–question interaction logs and extract features required for parameter fitting and RL simulation.

## Key Components
- **Δt (time gap):** Millisecond-level difference between consecutive attempts.  
- **Difficulty (D):** Computed as the historical error rate for each question.

## Outputs
- Cleaned step-level dataset  
- Per-question difficulty mapping  
- Training and test sequence files  

---

# Phase 2 — Student Simulator & Parameter Fitting

## Objective
Fit population-level cognitive parameters and construct a time-dependent virtual student model.

## Fitted Parameters
- **β** — fatigue accumulation rate  
- **γ** — attention decay rate  
- **λ** — forgetting rate  
- **lr** — learning rate  

## Model Dynamics

### State Vector
```
S_t = [mastery, fatigue, attention, forget_rate, last_difficulty]
```

### State Transitions
- **Attention:**  
  `A_{t+1} = exp(-γ * Δt)`

- **Forgetting:**  
  `Forget = exp(-λ * Δt)`

- **Mastery Update:**  
  - Correct: `M_new = M_t + lr * (1 - M_t)`  
  - Incorrect: `M_new = M_t - 0.2 * lr`  
  - Final: `M_{t+1} = M_new * Forget`

- **Fatigue (new time-dependent model):**
  - Continuous work (small Δt):  
    `F_{t+1} = min(1, F_t + β * Δt)`
  - Long rest interval (> 0.5h):  
    `F_{t+1} = F_t * (1 - δF)^{Δt}`

### Correctness Model
```
P(correct) = mastery * attention * (1 - fatigue) * (1 - 0.1 * difficulty)
```

## Evaluation
Run AUC on unseen student sequences:

```bash
python evaluate_auc.py
```

Typical result:
```
AUC ≈ 0.69
```

---

# How to Run

### 1. Fit cognitive parameters
```bash
python parameter_fitting.py
```

### 2. Evaluate AUC on real test sequences
```bash
python evaluate_auc.py
```

---

# Requirements
- Python 3.9+
- NumPy  
- pandas  

---

# Notes
- All cognitive dynamics are Δt-driven and time-dependent.  
- Fatigue includes both accumulation and exponential recovery.  
- Scaled parameters are recommended for RL agent training.  

# DQN Intelligent Teacher System

An intelligent personalized teaching system based on Deep Q-Network (DQN), using Deep Knowledge Tracing (DKT) model to simulate students and train an AI teacher to select optimal question sequences.

## Quick Start

### Requirements
```bash
pip install torch numpy pandas matplotlib jupyter
```

### Run Training

1. Ensure required files exist:
   - `artifacts/artifacts/dkt_model.pth` - Pre-trained DKT model
   - `artifacts/artifacts/question_id_map.json` - Question ID mapping
   - `artifacts/artifacts/concept_id_map.json` - Concept ID mapping
   - `data/data/test.csv` - Test data

2. Open `dqn_with_new_dkt.ipynb` and execute all cells in order.

3. Training progress is displayed every 50 episodes. Best model is automatically saved to `best_model.pth`.

## Configuration

Main parameters in `CONFIG` dictionary:

```python
'MAX_STEPS': 20,          # Maximum questions per session
'LAMBDA': 10.0,           # Reward amplification
'RL_EPISODES': 1000,      # Training episodes
'RL_LR': 0.0001,          # Learning rate
'GAMMA': 0.99,            # Discount factor
'EPSILON_START': 1.0,     # Initial exploration rate
'EPSILON_END': 0.05,      # Final exploration rate
'MEMORY_SIZE': 50000,     # Replay buffer size
'TARGET_UPDATE': 100,     # Target network update frequency
```

## Features

- **Dueling DQN + Double DQN**: Separates value and advantage functions, reduces Q-value overestimation
- **Experience Replay**: Improves sample efficiency
- **Target Network**: Stabilizes training
- **Early Stopping**: Automatically saves best model
- **Learning Rate Decay**: Fine-tuning in later stages

## Project Structure

```
DQN_AGENT/
├── dqn_with_new_dkt.ipynb      # Main training notebook
├── artifacts/artifacts/         # Pre-trained DKT model and mappings
├── data/data/                  # Training/test data
├── dkt/dkt/                    # DKT model code
├── best_model.pth              # Best model (auto-saved)
└── dqn_training_history.pkl    # Training history
```

## Evaluation

After training, use evaluation cells in the notebook:
- Final evaluation: `run_final_evaluation_dqn()`
- Performance comparison: `plot_performance_comparison_dqn_vs_random()`
- Strategy visualization: `plot_long_term_strategy()`
- Training quality analysis: `analyze_training_quality()`

## References

- DQN: Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
- Double DQN: van Hasselt et al. (2016). Deep reinforcement learning with double q-learning. AAAI.
- Dueling DQN: Wang et al. (2016). Dueling network architectures for deep reinforcement learning. ICML.
- DKT: Piech et al. (2015). Deep knowledge tracing. NIPS.

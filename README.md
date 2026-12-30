# AlphaGPT

A quantitative research framework for automated **alpha factor discovery, evaluation, and backtesting**. AlphaGPT combines symbolic expression grammars, neural network models, imitation learning, and reinforcement learning (RL) to search for predictive alpha signals in financial time-series data.

---

## Overview

Traditional quantitative factor research relies heavily on manual hypothesis generation. **AlphaGPT** automates this workflow by representing alpha factors as symbolic expression trees/programs and training an RL agent (warm-started with imitation learning) to generate high-performing, low-correlation factors evaluated against a backtesting engine.

## Key Features

- **Symbolic Alpha Grammar** — Defines a structured grammar (`grammer.py`) and mathematical/time-series operators (`ops.py`) for constructing valid alpha expressions.
- **Imitation & Reinforcement Learning** — Supports both supervised imitation learning (`imitate.py`) and RL-based policy optimization (`rl.py`) to discover novel alpha factors.
- **Factor Pool Management** — Maintains and curates a pool of discovered alpha factors (`pool.py`) to track diversity and performance.
- **Evaluation & Backtesting** — Built-in factor evaluation (`evaluate.py`, `evaluator.py`) and backtesting (`backtest.py`) pipelines to measure signal quality.
- **Modular Architecture** — Clean separation between data loading (`data.py`), feature engineering (`features.py`), model definitions (`model.py`), and training loops.

## Project Structure

```text
AlphaGPT/
├── data/                   # Market and factor datasets
├── notebook/
│   └── 01.ipynb            # Interactive experimentation and analysis notebook
└── src/
    ├── alpha_factor.py     # Alpha factor representation and expression handling
    ├── backtest.py         # Backtesting engine for evaluating factor returns
    ├── data.py             # Data loading and preprocessing utilities
    ├── evaluate.py         # Factor evaluation scripts
    ├── evaluator.py        # Core evaluation metrics and scoring logic
    ├── features.py         # Feature engineering and technical indicators
    ├── grammer.py          # Symbolic grammar rules for alpha expressions
    ├── imitate.py          # Imitation learning pipeline
    ├── model.py            # Neural network architectures
    ├── ops.py              # Mathematical and time-series operators
    ├── pool.py             # Alpha factor pool management
    └── rl.py               # Reinforcement learning training loop
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/Sage4017/AlphaGPT.git
   cd AlphaGPT
   ```

2. **Install dependencies**
   Ensure you have Python 3.8+ and standard scientific/ML libraries installed (`numpy`, `pandas`, `torch`, `jupyter`).

3. **Explore & Run**
   - Open `notebook/01.ipynb` in Jupyter Notebook or VS Code to walk through the interactive workflow.
   - Or run the modules in `src/` directly depending on your training/backtesting target.

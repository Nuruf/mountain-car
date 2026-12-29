# MountainCar - Q-Learning

## Project Description

This project implements a Reinforcement Learning agent using the Q-Learning algorithm to solve the MountainCar-v0 environment from Gymnasium.

The objective is to train an agent to control a car and reach the flag located at the top of the mountain.

## Technologies Used

- Python
- Gymnasium
- NumPy
- Matplotlib
- Pickle

## Installation

Requirements: Python 3.10 or newer, and Git.

Anaconda or Miniconda is optional. To use a separate Conda environment (as we did), open Anaconda Prompt and run these two commands first:

```bash
conda create -n gymenv python=3.10
conda activate gymenv
```

Then, with or without Conda:

```bash
git clone https://github.com/Nuruf/mountain-car.git
cd mountain-car
pip install "gymnasium[classic-control]" numpy matplotlib
```

## Running the project

Run all commands from the `mountain-car` folder.

### Quick test (recommended, no training)

Tests the saved Q-table of experiment 7 on 100 episodes:

```bash
python -c "from mountaincar import run; run(episodes=100, is_training=False, bins=50, model_file='mountain_car_experiment7_best.pkl', results_name='quick_test')"
```

It prints the average score (-107.59) and creates `mountain_car_quick_test.png` and `mountain_car_quick_test_score.txt`.

### Full training of experiment 7

```bash
python mountaincar.py
```

This trains for 300,000 episodes (it takes a while), then runs two tests of 100 episodes. It overwrites the saved experiment 7 files.

## Files

- `mountaincar.py`: source code (training, testing, validation).
- `*.pkl`: saved Q-tables.
- `*.png`: graphs.
- `*_score.txt`: average scores.

## Dataset and resources

No external dataset: the agent creates its own data by interacting with the environment.

- [MountainCar-v0 documentation (Gymnasium)](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
- S. T. Chavali, C. T. Kandavalli, S. T. M. and J. Amudha, "Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization", IEEE MysuruCon, 2022. doi: 10.1109/MysuruCon55714.2022.9972352

## Results

| Experiment | Settings | Test score (100 episodes) |
|---|---|---|
| 1 | 5,000 episodes, 20 bins, alpha 0.9, gamma 0.9 | -167.20 |
| 2 | 10,000 episodes, 20 bins, alpha 0.9, gamma 0.9 | -156.07 |
| 3 | 10 / 30 bins (20 bins = experiment 2) | -181.78 / -199.91 |
| 4 | alpha 0.1 / 0.5 (0.9 = experiment 2) | -148.00 / -168.52 |
| 5 | alpha 0.1, gamma 0.99, 20 bins, 10,000 episodes | -134.49 |
| 6 | 50 bins, 300,000 episodes | -117.77 |
| 7 | experiment 6, keeping the best Q-table | -107.59 (-108.13 on new starting positions) |

Experiments 5 to 7 are based on a single training run each. A score closer to 0 is better.

## Team

Mariem Ben Dhafer, Nour El Houda Amamou, Salma Châabi, Mohamed Ben Aoun, Houcem Zaier, Anas Khlifi (class 4SSA12).
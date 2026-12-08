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

Install the required libraries:

```bash
pip install "gymnasium[classic-control]" numpy matplotlib
```

## Training

Run the Python file:

```bash
python mountaincar.py
```

The agent is trained for 5,000 episodes.

After training, the program saves:

- `mountain_car.pkl`: Trained Q-table.
- `mountain_car.png`: Learning curve.
- `mountain_car_score.txt`: Final average reward.

## Testing

To test the trained agent, disable the training section and enable the testing section at the bottom of `mountaincar.py`.

The agent loads the previously saved Q-table and interacts with the MountainCar environment without additional learning.

## Current Training Results

- Episodes: 5,000
- Average reward over the last 100 episodes: -168.36

## Team

MountainCar Reinforcement Learning Project
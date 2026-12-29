import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle

def evaluate_q(q, pos_space, vel_space, first_seed=500000, episodes=100):
    """Validation: test a Q-table without learning and return the average reward."""
    env = gym.make('MountainCar-v0')
    last = len(pos_space) - 1
    total = 0
    for i in range(episodes):
        state = env.reset(seed=first_seed + i)[0]
        terminated = False
        truncated = False
        while not terminated and not truncated:
            p = np.clip(np.digitize(state[0], pos_space), 0, last)
            v = np.clip(np.digitize(state[1], vel_space), 0, last)
            state, reward, terminated, truncated, _ = env.step(np.argmax(q[p, v, :]))
            total += reward
    env.close()
    return total / episodes

def run(
    episodes,
    is_training=True,
    render=False,
    bins=20,
    learning_rate_a=0.9,
    discount_factor_g=0.9,
    epsilon_start=1.0,
    seed=42,
    model_file='mountain_car.pkl',
    results_name=None,
    checkpoint_every=0
):
    """
    Train or test a tabular Q-Learning agent in MountainCar-v0.

    Parameters:
        episodes: Number of episodes to run.
        is_training: True to learn and save a Q-table; False to load and test one.
        render: True to display the environment while the agent runs.
        bins: Number of intervals used to discretize each observation.
        learning_rate_a (alpha): How strongly new information updates Q-values.
        discount_factor_g (gamma): Importance given to future rewards.
        epsilon_start: Initial probability of choosing a random action.
        seed: Starting random seed, used to make runs reproducible.
        model_file: File used to load or save the Q-table.
        results_name: Name used for the graph and score output files.
    """

    # 1. Create the MountainCar environment.
    env = gym.make(
    'MountainCar-v0',
    render_mode='human' if render else None
    )

    if render:
        # Use a smaller display window to reduce rendering memory usage.
        env.unwrapped.screen_width = 400
        env.unwrapped.screen_height = 300

    # 2. Set random seeds so that experiments can be reproduced.
    rng = np.random.default_rng(seed)
    env.action_space.seed(seed)

    # 3. Discretize the continuous observations.
    # MountainCar returns position and velocity as continuous numbers.
    # np.linspace creates the bin boundaries used to map them to table indexes.
    pos_space = np.linspace(
        env.observation_space.low[0],
        env.observation_space.high[0],
        bins
    )

    vel_space = np.linspace(
        env.observation_space.low[1],
        env.observation_space.high[1],
        bins
    )

    # 4. Prepare the Q-table.
    # During training, start with zero values for every state-action pair.
    # During testing, load the Q-table learned and saved during training.
    if is_training:
        q = np.zeros((bins, bins, env.action_space.n))
    else:
        with open(model_file, 'rb') as f:
            q = pickle.load(f)

    # 5. Initialize learning parameters and episode reward storage.
    epsilon = epsilon_start
    epsilon_decay_rate = 2 / episodes

    rewards_per_episode = np.zeros(episodes)
    # Best Q-table found so far.
    best_q = None
    best_score = -np.inf

    # 6. Run the requested number of episodes.
    for i in range(episodes):

        # Reset the environment at the start of each episode.
        # Using seed + episode number gives each episode a reproducible reset.
        state = env.reset(seed=seed + i)[0]

        # Convert the continuous position and velocity into discrete indexes.
        state_p = np.digitize(state[0], pos_space)
        state_v = np.digitize(state[1], vel_space)

        # Keep the indexes inside the valid Q-table range: 0 to bins - 1.
        state_p = np.clip(state_p, 0, bins - 1)
        state_v = np.clip(state_v, 0, bins - 1)

        terminated = False
        truncated = False
        rewards = 0

        # Continue until the goal is reached (terminated) or the time limit
        # is reached (truncated).
        while not terminated and not truncated:

            # Epsilon-greedy action selection:
            # explore with a random action, or exploit the best known Q-value.
            if is_training and rng.random() < epsilon:
                # Explore: choose a random action.
                action = env.action_space.sample()
            else:
                # Exploit: choose the action with the highest current Q-value.
                action = np.argmax(q[state_p, state_v, :])

            # Apply the action and receive the next observation and reward.
            new_state, reward, terminated, truncated, _ = env.step(action)

            # Convert the new continuous observation into discrete indexes.
            new_state_p = np.digitize(new_state[0], pos_space)
            new_state_v = np.digitize(new_state[1], vel_space)

            # Keep the new indexes inside the valid Q-table range.
            new_state_p = np.clip(new_state_p, 0, bins - 1)
            new_state_v = np.clip(new_state_v, 0, bins - 1)

            if is_training:
                # Q-Learning update:
                # old value + alpha * (target value - old value).
                # The target combines the immediate reward and the best
                # estimated future value, multiplied by gamma.
                q[state_p, state_v, action] = q[state_p, state_v, action] + learning_rate_a * (
                    reward
                    + discount_factor_g * np.max(q[new_state_p, new_state_v, :])
                    - q[state_p, state_v, action]
                )

            # Move to the next state before choosing the next action.
            state = new_state
            state_p = new_state_p
            state_v = new_state_v

            rewards += reward

        # Reduce exploration gradually during training.
        # Epsilon is never allowed to become negative.
        epsilon = max(epsilon - epsilon_decay_rate, 0)

        # Store the total reward collected during this episode.
        rewards_per_episode[i] = rewards 
        # Validate regularly and keep a copy of the best table.
        if (is_training and checkpoint_every and i >= episodes // 4
                and (i + 1) % checkpoint_every == 0):
            score = evaluate_q(q, pos_space, vel_space)
            if score > best_score:
                best_score = score
                best_q = q.copy()

    # Close the environment after all episodes are complete.
    env.close()

    # 7. Save the learned Q-table so it can be reused for testing.
    if is_training:
        if best_q is not None:
            q = best_q
            print(f'Best validation score: {best_score:.2f}')
        with open(model_file, 'wb') as f:
            pickle.dump(q, f)

    # 8. Calculate a moving average to make the learning trend easier to see.
    mean_rewards = np.zeros(episodes)

    for t in range(episodes):
        # Average the current episode and up to the previous 100 episodes.
        mean_rewards[t] = np.mean(
            rewards_per_episode[max(0, t - 100):(t + 1)]
        )

    # 9. Save the learning-curve graph and the average score.
    # Use different names for experiments so that their files do not overwrite
    # one another. If no custom name is supplied, use training/testing.
    mode = results_name if results_name else (
        'training' if is_training else 'testing'
    )

    # Plot the moving-average reward across episodes.
    plt.plot(mean_rewards)
    plt.xlabel('Episodes')
    plt.ylabel('Average reward')
    plt.title(f'MountainCar Q-Learning - {mode.capitalize()}')
    plt.savefig(f'mountain_car_{mode}.png')
    plt.close()

    # Final score = average reward over the last 100 episodes
    # (or all episodes when fewer than 100 were run).
    final_score = np.mean(rewards_per_episode[-min(100, episodes):])

    # Write the score to a text file and also display it in the terminal.
    with open(f'mountain_car_{mode}_score.txt', 'w') as f:
        f.write(f'Average score: {final_score:.2f}')

    print(f'{mode.capitalize()} average score: {final_score:.2f}')


if __name__ == '__main__':
    # Experiments 1 to 7 are already done: their results are saved in this folder.
    # Experiment 5: gamma = 0.99 (10,000 episodes, 20 bins, alpha = 0.1)
    # Experiment 6: 50 bins and 300,000 episodes
    # Experiment 7: same training as 6, but keep the best Q-table

    # Experiment 7: training (running this again takes a long time)
    run(episodes=300000, is_training=True, render=False, bins=50,
        learning_rate_a=0.1, discount_factor_g=0.99,
        checkpoint_every=2000,
        model_file='mountain_car_experiment7_best.pkl',
        results_name='experiment7_best_training')

    # Usual test
    run(episodes=100, is_training=False, render=False, bins=50,
        model_file='mountain_car_experiment7_best.pkl',
        results_name='experiment7_best_test_100')

    # Check on new starting positions
    run(episodes=100, is_training=False, render=False, bins=50, seed=1000000,
        model_file='mountain_car_experiment7_best.pkl',
        results_name='experiment7_best_test_nouveaux_departs')
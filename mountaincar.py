
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle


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
    results_name=None
):

    # Create environment
    env = gym.make(
    'MountainCar-v0',
    render_mode='human' if render else None
    )

    if render:
        env.unwrapped.screen_width = 400
        env.unwrapped.screen_height = 300

    # NEW: fixed seeds for reproducibility
    rng = np.random.default_rng(seed)
    env.action_space.seed(seed)

    # Divide position and velocity into segments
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

    if is_training:
        q = np.zeros((bins, bins, env.action_space.n))
    else:
        with open(model_file, 'rb') as f:
            q = pickle.load(f)

    # Learning parameters
    epsilon = epsilon_start
    epsilon_decay_rate = 2 / episodes

    rewards_per_episode = np.zeros(episodes)

    for i in range(episodes):

        # NEW: reset with a fixed seed
        state = env.reset(seed=seed + i)[0]

        state_p = np.digitize(state[0], pos_space)
        state_v = np.digitize(state[1], vel_space)

        # NEW: keep indexes inside the Q-table
        state_p = np.clip(state_p, 0, bins - 1)
        state_v = np.clip(state_v, 0, bins - 1)

        terminated = False
        truncated = False
        rewards = 0

        while not terminated and not truncated:

            if is_training and rng.random() < epsilon:
                # Choose a random action
                action = env.action_space.sample()
            else:
                # Choose the action with the highest Q-value
                action = np.argmax(q[state_p, state_v, :])

            new_state, reward, terminated, truncated, _ = env.step(action)

            new_state_p = np.digitize(new_state[0], pos_space)
            new_state_v = np.digitize(new_state[1], vel_space)

            # NEW: keep indexes inside the Q-table
            new_state_p = np.clip(new_state_p, 0, bins - 1)
            new_state_v = np.clip(new_state_v, 0, bins - 1)

            if is_training:
                # Q-Learning update (same formula as the tutorial)
                q[state_p, state_v, action] = q[state_p, state_v, action] + learning_rate_a * (
                    reward
                    + discount_factor_g * np.max(q[new_state_p, new_state_v, :])
                    - q[state_p, state_v, action]
                )

            state = new_state
            state_p = new_state_p
            state_v = new_state_v

            rewards += reward

        epsilon = max(epsilon - epsilon_decay_rate, 0)

        rewards_per_episode[i] = rewards

    env.close()

    # Save Q-table after training
    if is_training:
        with open('mountain_car.pkl', 'wb') as f:
            pickle.dump(q, f)

    # Calculate average reward over the last 100 episodes
    mean_rewards = np.zeros(episodes)

    for t in range(episodes):
        mean_rewards[t] = np.mean(
            rewards_per_episode[max(0, t - 100):(t + 1)]
        )

    # Save learning curve and final score

    # Save separate results for training and testing
    mode = results_name if results_name else (
        'training' if is_training else 'testing'
    )

    plt.plot(mean_rewards)
    plt.xlabel('Episodes')
    plt.ylabel('Average reward')
    plt.title(f'MountainCar Q-Learning - {mode.capitalize()}')
    plt.savefig(f'mountain_car_{mode}.png')
    plt.close()

    final_score = np.mean(rewards_per_episode[-min(100, episodes):])

    with open(f'mountain_car_{mode}_score.txt', 'w') as f:
        f.write(f'Average score: {final_score:.2f}')

    print(f'{mode.capitalize()} average score: {final_score:.2f}')



if __name__ == '__main__':

    # Test the 5000-episode model over 100 episodes
    run(
        episodes=100,
        is_training=False,
        render=False,
        #model_file='mountain_car_5000.pkl',
        #results_name='experiment1_5000_test_100'
        model_file='mountain_car_10000.pkl',
        results_name='experiment2_10000_test_100'
    )
    # After training, uncomment these lines to test the saved Q-table
    # run(
    #     episodes=10,
    #     is_training=False,
    #     render=True
    # )
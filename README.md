# 🐦 Flappy Bird AI using Deep Q-Network (DQN)

This project implements a **Deep Q-Network (DQN)** agent that learns to play Flappy Bird using Reinforcement Learning. The agent improves its performance over time by interacting with the environment, storing experiences, and updating its policy using neural networks.

---

## 🚀 Features

* Deep Q-Learning (DQN) implementation using PyTorch
* Experience Replay for stable training
* Target Network to reduce learning instability
* Epsilon-Greedy exploration strategy
* Configurable hyperparameters using YAML
* Automatic model saving and logging
* Supports CPU, GPU (CUDA), and Apple MPS

---

## 📁 Project Structure

```
.
├── agent.py               # Main training and testing script
├── dqn.py                 # Neural network (Q-network)
├── experience_replay.py   # Replay buffer implementation
├── parameters.yaml        # Hyperparameters configuration
├── runs/                  # Saved models and logs
└── README.md              # Project documentation
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone https://github.com/your-username/flappy-bird-dqn.git
cd flappy-bird-dqn
```

### 2. (Optional) Create virtual environment

```
conda create -n flappy_rl python=3.10
conda activate flappy_rl
```

### 3. Install dependencies

```
pip install torch gymnasium flappy-bird-gymnasium pyyaml
```

---

## 🧠 How It Works

The agent follows the **Deep Q-Learning algorithm**:

1. Observes the current state from the environment
2. Selects an action using epsilon-greedy policy
3. Receives reward and next state
4. Stores experience in replay memory
5. Samples mini-batches for training
6. Updates Q-values using Bellman Equation
7. Periodically syncs target network

---

## 🏗️ Model Architecture

The Q-network is a simple feedforward neural network:

* Input Layer → State representation
* Hidden Layer → 256 neurons (ReLU activation)
* Output Layer → Q-values for each action

---

## ▶️ How to Run

### 🔹 Train the agent

```
python agent.py flappybirdv0 --train
```

### 🔹 Test the trained model

```
python agent.py flappybirdv0
```

---

## ⚙️ Hyperparameters

All hyperparameters are defined in `parameters.yaml`:

* `epsilon_init`: Initial exploration rate
* `epsilon_min`: Minimum exploration rate
* `epsilon_decay`: Decay rate per episode
* `gamma`: Discount factor
* `alpha`: Learning rate
* `replay_memory_size`: Memory buffer size
* `min_batch_size`: Batch size for training
* `network_sync_rate`: Target network update frequency
* `reward_threshold`: Episode stopping condition

---

## 📊 Training Details

* Uses **Mean Squared Error (MSE)** loss
* Optimizer: **Adam**
* Batch training from replay memory
* Target Q-value:

  ```
  target = reward + gamma * max(Q_target(next_state))
  ```

---

## 📈 Output

* Best model saved in `runs/` directory
* Training logs stored as `.txt` files
* Console prints episode rewards and epsilon

---

## ⚠️ Notes

* You may see warnings like:

  ```
  obs returned by reset() is not within observation space
  ```

  This is due to the environment implementation and does not affect training.

---

## 🔮 Future Improvements

* Replace DQN with Double DQN / Dueling DQN
* Add Prioritized Experience Replay
* Improve state normalization
* Tune hyperparameters for better performance
* Add visualization (TensorBoard / graphs)

---

## 🤝 Contributing

Feel free to fork this repository and improve the project.

---


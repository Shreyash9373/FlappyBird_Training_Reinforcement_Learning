import flappy_bird_gymnasium
import gymnasium
from dqn import DQN
import torch
import torch.nn as nn
import torch.optim as optim
from experience_replay import ReplayMemory
import itertools
import yaml
import os 
import argparse
import random

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent():
   def __init__(self,param_set):
      self.param_set = param_set
      with open("parameters.yaml","r") as f:
         all_params=yaml.safe_load(f)
         params=all_params[param_set]
      print("Available keys:", all_params.keys())
      self.epsilon_init = params["epsilon_init"]
      self.epsilon_min = params["epsilon_min"]
      self.epsilon_decay = params["epsilon_decay"]
      self.replay_memory_size = params["replay_memory_size"]
      self.min_batch_size = params["min_batch_size"]
      self.network_sync_rate = params["network_sync_rate"]
      self.alpha = params["alpha"]
      self.gamma = params["gamma"]
      self.reward_threshold = params["reward_threshold"]
      self.loss_fn = nn.MSELoss()
      self.optimizer = None
      self.LOG_FILE = os.path.join(RUNS_DIR,f"{self.param_set}_log.txt")
      self.MODEL_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.pt")


   def run(self,is_training=True,render=False):
    env = gymnasium.make("FlappyBird-v0", render_mode="human" if render else None)
    num_states = env.observation_space.shape[0] #input dimension
    num_actions = env.action_space.n #output dimension
    policy_dqn = DQN(num_states,num_actions).to(device)
    
    if is_training:
       memory = ReplayMemory(self.replay_memory_size)
       epsilon = self.epsilon_init
       target_dqn =DQN(num_states,num_actions).to(device)
       #copying the weights and bias value of policy_dqn to target_dqn
       target_dqn.load_state_dict(policy_dqn.state_dict())
       steps = 0
       self.optimizer = optim.Adam(policy_dqn.parameters(),lr = self.alpha)
       best_reward = float("-inf")
    else:
       #best policy load
       policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
       policy_dqn.eval()


    for episode in itertools.count():#itertools used to run the loop indefinitely  
       state, _ = env.reset()
       state = torch.tensor(state,dtype = torch.float,device=device)
       terminated = False
       episode_reward=0
       while (not terminated and episode_reward < self.reward_threshold):
           if is_training and random.random() < epsilon:
              action = env.action_space.sample()
              action = torch.tensor(action, dtype=torch.long,device=device)
           else:
              action= policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()
           next_state, reward, terminated, _,_ = env.step(action.item())
           episode_reward+=reward
           next_state = torch.tensor(next_state,dtype=torch.float,device=device)
           reward = torch.tensor(reward,dtype=torch.float,device=device)
       
           if is_training:
              memory.append((state,action,next_state,reward,terminated))
              steps+=1
           
           state = next_state
       print(f"Episode:{episode+1}, Reward:{episode_reward}, Epsilon:{epsilon}")

       #Epsilon decay
       if is_training:
         epsilon = max(epsilon * self.epsilon_decay,self.epsilon_min)
         if episode_reward > best_reward:
            log_msg = f"Episode:{episode+1}, Best_Reward:{episode_reward}\n"
            with open(self.LOG_FILE,"a") as f:
               f.write(log_msg + "\n")
            torch.save(policy_dqn.state_dict(),self.MODEL_FILE)
            best_reward = episode_reward

       if is_training and len(memory) > self.min_batch_size:
          mini_batch = memory.sample(self.min_batch_size)
          self.optimize(mini_batch,policy_dqn,target_dqn)
          #sync the network
          if steps > self.network_sync_rate:
             target_dqn.load_state_dict(policy_dqn.state_dict())
             steps = 0

   def optimize(self,mini_batch,policy_dqn,target_dqn):
      #As the below technique is training the network for one experience at a time, training will be slower so we get the experience batchwise(training 32 experience at a time) and then train the network
      # for state,action,next_state,reward,terminated in mini_batch:
      #    if terminated:
      #       target = reward
      #    else:
      #       with torch.no_grad():
      #          target_q = reward + self.gamma * target_dqn(next_state).max()
      #    current_q=policy_dqn(state)
      #    loss=self.loss_fn(current_q,target_q)
      #    self.optimizer.zero_grad()
      #    loss.backward()
      #    self.optimizer.step()
      states,actions,next_states,rewards,terminations = zip(*mini_batch)
      states = torch.stack(states)
      actions = torch.stack(actions)
      next_states = torch.stack(next_states)
      rewards = torch.stack(rewards)
      terminations = torch.tensor(terminations).float().to(device)
      with torch.no_grad():
         target_q= rewards + (1-terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0] # y-value
      current_q = policy_dqn(states).gather(dim=1,index=actions.unsqueeze(dim=1)).squeeze() # y-predicted
      loss = self.loss_fn(current_q,target_q)
      self.optimizer.zero_grad()
      loss.backward()
      self.optimizer.step()

    

    # env.close()

if __name__ == "__main__":
     #Parse command line inputs
     parser=argparse.ArgumentParser (description='Train or test model.')
     parser.add_argument('hyperparameters', help='')
     parser.add_argument('--train', help='Training mode', action='store_true')
     args =parser.parse_args()
     dql=Agent(param_set=args.hyperparameters)
     if args.train:
       dql.run(is_training=True)
     else:
        dql.run(is_training=False, render=True)
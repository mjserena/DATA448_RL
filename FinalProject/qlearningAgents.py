# qlearningAgents.py
# ------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from game import *
#from backend import ReplayMemory
from featureExtractors import *

import random,util,math
import numpy as np
import copy

# for storing Q-values when using tabular
from collections import defaultdict
# for storing replay buffers
from collections import deque


import csv, os, time, datetime

# -----------------------------
# Imports for DQN
# -----------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from copy import deepcopy

from game import Directions, Actions
from learningAgents import ReinforcementAgent
from featureExtractors import SimpleExtractor
import util



class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


# Direction to Index
action_to_index = {
    Directions.NORTH: 0,
    Directions.SOUTH: 1,
    Directions.EAST: 2,
    Directions.WEST: 3,
    Directions.STOP: 4
}

# -----------------------------
# Class Definition for DQN
# -----------------------------
class DQNAgent(ReinforcementAgent):
    def __init__(self, extractor='SimpleExtractor',
                 epsilon=0.3, gamma=0.8, alpha=0.0001,
                 numTraining=0, **args):
    
        # override defaults to match ApproximateQAgent
        args['epsilon'] = epsilon
        args['gamma'] = gamma
        args['alpha'] = alpha
        args['numTraining'] = numTraining
    
        super().__init__(**args)

        # ----------------------------------------
        # Epsilon scheduling 
        # ----------------------------------------
        self.epsilon_start = epsilon       # from command line
        self.epsilon_end = 0.05            # final epsilon
        self.epsilon_decay_steps = 20000   # how many env steps to decay over
        self.epsilon = self.epsilon_start  # current epsilon (will be updated)

        
        # ----------------------------------------
        # 1. Feature extractor setup
        # ----------------------------------------
        self.featExtractor = util.lookup(extractor, globals())()
        self.device = 'cpu'

        # ----------------------------------------
        # 2. Define feature keys and input dimension
        # ----------------------------------------
        # Fixed ordering of feature names (must match extractor)
        self.FEATURE_KEYS = [
            'bias',
            'closest-food',
            'eats-food',
            '#-of-ghosts-1-step-away',
            'closest-scared-ghost',
            'closest-dangerous-ghost',
            '#-of-scared-ghosts-1-step-away',
            'eats-scared-ghost'
        ]

        self.input_dim = len(self.FEATURE_KEYS)

        # ----------------------------------------
        # 3. Define number of actions
        # ----------------------------------------
        self.num_actions = 5  # Up, Down, Left, Right, Stop

        # ----------------------------------------
        # 4. Build Q-network and Target-network
        # ----------------------------------------
        self.qnet = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)   # scalar Q-value
        )
        self.tnet = deepcopy(self.qnet)


        # ----------------------------------------
        # 5. Training setup
        # ----------------------------------------
        self.optimizer = Adam(self.qnet.parameters(), lr=1e-4)
        self.target_update_every = 500
        self.step_count = 0

        # ----------------------------------------
        # 6. Replay buffer + minibatch settings
        # ----------------------------------------
        self.memory = ReplayMemory(capacity=10000)
        self.batch_size = 32
        self.train_every = 1   # train each step once we have enough samples
        
        # ----------------------------------------
        # 7. Debugging aids
        # ----------------------------------------
        self.episode_length = 0
        self.episode_counter = 0

    def registerInitialState(self, state):
        # Let the base class reset its episode bookkeeping
        super().registerInitialState(state)
        self.episode_length = 0

    
    def _phi(self, state, action):
        """
        Turn features for (state, action) into a fixed-order tensor.
        """
        feats = self.featExtractor.getFeatures(state, action)
    
        # Build dense, ordered feature vector
        vec = []
        for k in self.FEATURE_KEYS:
            vec.append(feats.get(k, 0.0))
    
        x = torch.tensor(vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        return x

        
    def _q_value(self, state, action):
        with torch.no_grad():
            x = self._phi(state, action)   # (1, input_dim)
            q = self.qnet(x)               # (1, 1)
            return q.item()


    def getAction(self, state):
        legal = self.getLegalActions(state)
        if not legal:
            return None

        # ----------------------------------------
        # Epsilon scheduling happens here
        # ----------------------------------------
        if self.episodesSoFar < self.numTraining:
            # Still training: decay epsilon from start -> end
            frac = min(1.0, float(self.step_count) / float(self.epsilon_decay_steps))
            # linear interpolation between start and end
            self.epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac
        else:
            # Testing: go greedy
            self.epsilon = 0.0
    
        # ε-greedy exploration
        if util.flipCoin(self.epsilon):
            action = random.choice(legal)
        else:
            # Evaluate Q(s,a) for each legal action
            q_vals = [(a, self._q_value(state, a)) for a in legal]
            # Pick argmax
            action = max(q_vals, key=lambda x: x[1])[0]
    
        self.doAction(state, action)
        self.episode_length += 1
        return action
    


    def update(self, state, action, nextState, reward):
        """
        Store transition (s,a,r,s',done) in replay memory, then
        sample a minibatch and do one DQN update with a scalar Q(s,a) network.
        """
    
        # 1. Scale reward and detect terminal
        r = reward / 100.0  # keep rewards reasonably sized
        next_legal = self.getLegalActions(nextState) or []
        done = (len(next_legal) == 0)
    
        # 2. Push transition into replay buffer
        self.memory.push(state, action, r, nextState, done)
        self.step_count += 1
    
        # 3. Don't start training until we have enough samples
        if len(self.memory) < self.batch_size:
            return
    
        # Optionally train only every N environment steps
        if self.step_count % self.train_every != 0:
            return
    
        # 4. Sample a minibatch
        transitions = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*transitions)
    
        # 5. Build tensors for current batch
        # φ(s,a) for each (s,a) in batch
        x = torch.cat([self._phi(s, a) for (s, a) in zip(states, actions)], dim=0)  # (B, input_dim)
    
        r_batch = torch.tensor(rewards, dtype=torch.float32, device=self.device)    # (B,)
        done_batch = torch.tensor(dones, dtype=torch.bool, device=self.device)      # (B,)
    
        # 6. Compute Q(s,a) for current batch
        q_sa = self.qnet(x).squeeze(1)  # (B, 1) -> (B,)
    
        # 7. Compute targets using target network and max over actions at next state
        with torch.no_grad():
            max_next_list = []
            for s2, d in zip(next_states, dones):
                if d:
                    # Terminal: no bootstrap
                    max_next_list.append(0.0)
                else:
                    legal = self.getLegalActions(s2) or []
                    if not legal:
                        max_next_list.append(0.0)
                    else:
                        q_vals = []
                        for a2 in legal:
                            x2 = self._phi(s2, a2)     # (1, input_dim)
                            q2 = self.tnet(x2)         # (1, 1)
                            q_vals.append(q2.item())
                        max_next_list.append(max(q_vals))
    
            max_next = torch.tensor(max_next_list, dtype=torch.float32, device=self.device)  # (B,)
    
            # Bellman target: r + γ * max_a' Q_target(s', a')
            target = r_batch + self.discount * max_next
            # If done, target = r only
            target = torch.where(done_batch, r_batch, target)
    
        # 8. Optimize Q-network
        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qnet.parameters(), 5.0)
        self.optimizer.step()
    
        # 9. Periodically sync target network
        if self.step_count % self.target_update_every == 0:
            self.tnet.load_state_dict(self.qnet.state_dict())

    
    def final(self, state):
        super().final(state)  # keeps your nice training summary
        




# Following functions have been modified:
# QLearningAgent.__init__, 
# getQValue, 
# computeValueFromQValues, 
# computeActionFromQValues, 
# getAction, 
# update
# PacmanQAgent
# ApproximateQAgent

class QLearningAgent(ReinforcementAgent):
    """
      Q-Learning Agent
      Functions you should fill in:
        - computeValueFromQValues
        - computeActionFromQValues
        - getQValue
        - getAction
        - update
      Instance variables you have access to
        - self.epsilon (exploration prob)
        - self.alpha (learning rate)
        - self.discount (discount rate)
      Functions you should use
        - self.getLegalActions(state)
          which returns legal actions for a state
    """
    def __init__(self, **args):
        "You can initialize Q-values here..."
        ReinforcementAgent.__init__(self, **args)

        # Q-table (state, action) -> value
        self.qValues = defaultdict(float)

    def getQValue(self, state, action):
        """
        Returns the learned Q-value for the given (state, action) pair.
    
        Q(s, a) represents the agent's current estimate of how good it is
        to take action 'a' when in state 's'.
    
        If this (state, action) pair has never been seen before, it returns 0.0
        automatically — because qValues is a defaultdict(float).
        """
        # Q-values are stored in a Python dictionary where the key is (state, action).
        # Example: self.qValues[(state, action)] = 0.42
        # If the key does not exist, defaultdict(float) returns 0.0 by default.
    
        # Retrieve and return the stored Q-value.
        # This provides a safe lookup that will never raise a KeyError.
        return self.qValues[(state, action)]

    def computeValueFromQValues(self, state):
        """
          Returns max_action Q(state,action)
          where the max is over legal actions.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return a value of 0.0.
        """
        # Computes the state value V(s) from the current Q-values.
        # V(s) = max_a Q(s, a)
        
        # Get all legal actions available from this state.
        # In Pac-Man, these come from the environment and exclude illegal moves.
        actions = self.getLegalActions(state)
    
        # Handle the terminal state case (no legal actions).
        # When the game is over, the value is defined as 0.
        if not actions: # if no legal actions
            value = 0.0
    
        else:
            # Compute Q(s, a) for every legal action from this state.
            # This creates a list of Q-values for all possible next moves.
            q_values = [self.getQValue(state, action) for action in actions]
    
            # The value of the state V(s) is the maximum Q-value over all actions.
            value = max(q_values)
    
        # Return the computed state value.
        return value


    def computeActionFromQValues(self, state):
        """
          Compute the best action to take in a state.  Note that if there
          are no legal actions, which is the case at the terminal state,
          you should return None.
        """
        # Get all legal actions for this state.
        # If the state is terminal, there will be no legal actions.
        actions = self.getLegalActions(state)
    
        # Were any actions returned?
        # If length equals zero then no legal actions
        if len(actions) == 0:
            return None
    
        # Compute the Q-value for each possible action from this state.
        q_values = []
        for action in actions:
            q_value = self.getQValue(state, action)
            q_values.append(q_value)
            
        # Find the highest Q-value.
        best_value = max(q_values)
    
        # Collect all actions that share this best Q-value (to handle ties).
        best_actions = []
        for action, value in zip(actions, q_values):
            if value == best_value:
                best_actions.append(action)
    
        # Randomly break ties among equally good actions.
        best_action = random.choice(best_actions)
    
        # Return the selected best action.
        return best_action
        
    def getAction(self, state):
        """
          Compute the action to take in the current state.  With
          probability self.epsilon, we should take a random action and
          take the best policy action otherwise.  Note that if there are
          no legal actions, which is the case at the terminal state, you
          should choose None as the action.
          HINT: You might want to use util.flipCoin(prob)
          HINT: To pick randomly from a list, use random.choice(list)
        """
        # Pick Action
        legalActions = self.getLegalActions(state)
        action = None
        actions = self.getLegalActions(state)
        if not actions:
            return None
        # epsilon-greedy
        if util.flipCoin(self.epsilon):   # or: random.random() < self.epsilon
            return random.choice(actions)
        return self.computeActionFromQValues(state)
        
        return action

    def update(self, state, action, nextState, reward: float):
        """
          The parent class calls this to observe a
          state = action => nextState and reward transition.
          You should do your Q-Value update here
          NOTE: You should never call this function,
          it will be called on your behalf
        """
        # Q(s,a) <- (1-alpha)Q(s,a) + alpha * [r + gamma * max_a' Q(s',a')]

        # Look ahead: estimate the best possible future Q-value from the next state.
        # This is max_a' Q(s', a') — the value of the best action available in the next state.
        best_next_q = self.computeValueFromQValues(nextState)
    
        # Compute the Bellman target (the "ideal" updated value for Q(s,a)).
        # target = r + γ * max_a' Q(s', a')
        # This represents what the Q-value *should* move toward after seeing this transition.
        target = reward + self.discount * best_next_q
    
        # Get the current Q-value estimate for the (state, action) pair.
        # current = Q(s, a)
        # This is our old knowledge before learning from the new experience.
        current = self.getQValue(state, action)
    
        # Apply the Q-learning update rule.
        # new_value = Q(s,a) + α * (target - Q(s,a))
        # The term (target - current) is the "temporal difference" error —
        # how far off our current prediction was from the new sample.
        new_value = current + self.alpha * (target - current)
    
        # Store the updated Q-value back into the Q-table 
        # (a dictionary in this implementation).
        # Q(s,a) ← new_value
        self.qValues[(state, action)] = new_value


    def getPolicy(self, state):
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        return self.computeValueFromQValues(state)


class PacmanQAgent(QLearningAgent):
    "Exactly the same as QLearningAgent, but with different default parameters"

    def __init__(self, epsilon=0.05,gamma=0.8,alpha=0.1, numTraining=0, log=None, **args):
        """
        These default parameters can be changed from the pacman.py command line.
        For example, to change the exploration rate, try:
            python pacman.py -p PacmanQLearningAgent -a epsilon=0.1
        alpha    - learning rate
        epsilon  - exploration rate
        gamma    - discount factor
        numTraining - number of training episodes, i.e. no learning after these many episodes
        """
        args['epsilon'] = epsilon
        args['gamma'] = gamma
        args['alpha'] = alpha
        args['numTraining'] = numTraining
        self.index = 0  # This is always Pacman

        # IMPORTANT: use super(), pass log upward
        super().__init__(log=log, **args)
        


    def registerInitialState(self, state):
        # Call parent (if any) to keep baseline behavior
        super().registerInitialState(state)


    def observeTransition(self, state, action, nextState, deltaReward):
        # Preserve original behavior
        super().observeTransition(state, action, nextState, deltaReward)



    def getAction(self, state):
        """
        Simply calls the getAction method of QLearningAgent and then
        informs parent of action for Pacman.  Do not change or remove this
        method.
        """
        action = QLearningAgent.getAction(self,state)
        self.doAction(state,action)

        return action

    def final(self, state):
        """
        Called at the end of each game. We just delegate to the parent
        (QLearningAgent → ReinforcementAgent), which handles all the
        stats and CSV logging.
        """
        super().final(state)
        
class ApproximateQAgent(PacmanQAgent):
    """
       ApproximateQLearningAgent
       You should only have to overwrite getQValue
       and update.  All other QLearningAgent functions
       should work as is.
    """
    def __init__(self, extractor='IdentityExtractor', **args):
        self.featExtractor = util.lookup(extractor, globals())()
  
        PacmanQAgent.__init__(self, **args)
        self.weights = util.Counter()
        self.episode_length = 0



    def getWeights(self):
        return self.weights


    def getQValue(self, state, action):
        """
        Returns the approximate Q-value for (state, action).
    
        Q(s,a) = w * f(s,a)
        where:
            where * is the dotProduct operator
            w = learned weights (self.weights)
            f(s,a) = feature vector from the feature extractor
    
        If a feature or weight hasn’t been seen before,
        defaultdict(float) ensures it defaults to 0.0.
        """
        # Get the feature vector for this (state, action) pair.
        # Example: {'bias': 1.0, 'closest-ghost': 0.5, 'food-dist': -1.2}
        features = self.featExtractor.getFeatures(state, action)
    
        # Compute the dot product of weights and feature values.
        q_value = 0.0
        for feature, value in features.items():
            q_value += self.weights[feature] * value
    
        # Return the final Q-value estimate.
        return q_value

    def update(self, state, action, nextState, reward):
        """
        Updates feature weights for approximate Q-learning.
    
        Each feature weight w_i is updated using the TD error:
            temporal_diff_err = [r + γ * V(nextState)] - Q(state, action)
            w_i ← w_i + α * difference * f_i(state, action)
        """
        # Get feature vector for this (state, action) pair.
        features = self.featExtractor.getFeatures(state, action)
    
        # Compute the current Q-value (our prediction).
        prediction = self.getQValue(state, action)
    
        # Compute the target value using the Bellman equation.
        target = reward + self.discount * self.computeValueFromQValues(nextState)
    
        # Calculate the temporal-difference error (difference between target and prediction).
        temporal_diff_err = target - prediction
    
        # Update each feature weight proportionally to its contribution and the TD error.
        for feature, value in features.items():
            self.weights[feature] += self.alpha * temporal_diff_err * value


    def final(self, state):
        """Called at the end of each game."""
        # Call the super-class final method
        PacmanQAgent.final(self, state)

        # Did we finish training?      
        if self.episodesSoFar == self.numTraining:
            from heapq import nlargest
            print("\nTop weights (by |value|):")
            # Sorts weights by their absolute magnitude (strongest influence first)
            top = nlargest(10, self.weights.items(), key=lambda kv: abs(kv[1]))
            # Displays each feature name and its final learned weight
            for feat, w in top:
                print(f"  {str(feat):>30} : {w: .6f}")


# learningAgents.py
# -----------------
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


from game import Directions, Agent, Actions

import random, util, time, os, csv, os, datetime

class ValueEstimationAgent(Agent):
    """
      Abstract agent which assigns values to (state,action)
      Q-Values for an environment. As well as a value to a
      state and a policy given respectively by,

      V(s) = max_{a in actions} Q(s,a)
      policy(s) = arg_max_{a in actions} Q(s,a)

      Both ValueIterationAgent and QLearningAgent inherit
      from this agent. While a ValueIterationAgent has
      a model of the environment via a MarkovDecisionProcess
      (see mdp.py) that is used to estimate Q-Values before
      ever actually acting, the QLearningAgent estimates
      Q-Values while acting in the environment.
    """

    def __init__(self, alpha=1.0, epsilon=0.05, gamma=0.8, numTraining = 10):
        """
        Sets options, which can be passed in via the Pacman command line using -a alpha=0.5,...
        alpha    - learning rate
        epsilon  - exploration rate
        gamma    - discount factor
        numTraining - number of training episodes, i.e. no learning after these many episodes
        """
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.discount = float(gamma)
        self.numTraining = int(numTraining)

    ####################################
    #    Override These Functions      #
    ####################################
    def getQValue(self, state, action):
        """
        Should return Q(state,action)
        """
        util.raiseNotDefined()

    def getValue(self, state):
        """
        What is the value of this state under the best action?
        Concretely, this is given by

        V(s) = max_{a in actions} Q(s,a)
        """
        util.raiseNotDefined()

    def getPolicy(self, state):
        """
        What is the best action to take in the state. Note that because
        we might want to explore, this might not coincide with getAction
        Concretely, this is given by

        policy(s) = arg_max_{a in actions} Q(s,a)

        If many actions achieve the maximal Q-value,
        it doesn't matter which is selected.
        """
        util.raiseNotDefined()

    def getAction(self, state):
        """
        state: can call state.getLegalActions()
        Choose an action and return it.
        """
        util.raiseNotDefined()

class ReinforcementAgent(ValueEstimationAgent):
    """
      Abstract Reinforcemnt Agent: A ValueEstimationAgent
            which estimates Q-Values (as well as policies) from experience
            rather than a model

        What you need to know:
                    - The environment will call
                      observeTransition(state,action,nextState,deltaReward),
                      which will call update(state, action, nextState, deltaReward)
                      which you should override.
        - Use self.getLegalActions(state) to know which actions
                      are available in a state
    """
    ####################################
    #    Override These Functions      #
    ####################################

    def update(self, state, action, nextState, reward):
        """
                This class will call this function, which you write, after
                observing a transition and reward
        """
        util.raiseNotDefined()

    ####################################
    #    Read These Functions          #
    ####################################

    def getLegalActions(self,state):
        """
          Get the actions available for a given
          state. This is what you should use to
          obtain legal actions for a state
        """
        return self.actionFn(state)

    def observeTransition(self, state,action,nextState,deltaReward):
        """
            Called by environment to inform agent that a transition has
            been observed. This will result in a call to self.update
            on the same arguments

            NOTE: Do *not* override or call this function
        """
        # update episode trackers for ALL RL agents
        self._episode_reward += float(deltaReward)
        self._episode_steps  += 1
        
        self.episodeRewards += deltaReward
        self.update(state,action,nextState,deltaReward)

    def startEpisode(self):
        """
          Called by environment when new episode is starting
        """
        self.lastState = None
        self.lastAction = None
        self.episodeRewards = 0.0
        # Reset logging / per-episode trackers here
        self._episode_reward = 0.0
        self._episode_steps  = 0
        self._episode_start_time = time.time()
        self.episode_length = 0


    def stopEpisode(self):
        """
          Called by environment when episode is done
        """
        if self.episodesSoFar < self.numTraining:
            self.accumTrainRewards += self.episodeRewards
        else:
            self.accumTestRewards += self.episodeRewards
        self.episodesSoFar += 1
        if self.episodesSoFar >= self.numTraining:
            # Take off the training wheels
            self.epsilon = 0.0    # no exploration
            self.alpha = 0.0      # no learning

    def isInTraining(self):
        return self.episodesSoFar < self.numTraining

    def isInTesting(self):
        return not self.isInTraining()

    def __init__(self, actionFn=None, numTraining=100, epsilon=0.5,
                 alpha=0.5, gamma=1, layoutName=None, log=None, **args):
        """
        actionFn: Function which takes a state and returns list of legal actions
        alpha    - learning rate
        epsilon  - exploration rate
        gamma    - discount factor
        numTraining - number of training episodes
        log      - optional CSV log file path
        """

        # --- Keep existing functionality ---
        if actionFn is None:
            actionFn = lambda state: state.getLegalActions()
        self.actionFn = actionFn

        self.episodesSoFar = 0
        self.accumTrainRewards = 0.0
        self.accumTestRewards = 0.0

        self.numTraining = int(numTraining)
        self.layout_name = layoutName 
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.discount = float(gamma)

        # --- NEW: logging support ---
        self.log_path = log    # <- NOW VALID PARAMETER
        if self.log_path:
            if os.path.exists(self.log_path):
                pass
            else:
                with open(self.log_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "timestamp", "episode", "phase", "reward", "steps", "elapsed_sec",
                        "epsilon", "alpha", "gamma", "agent", "extractor", "layout"
                    ])
                print(self.log_path, "created")

        # Per-episode trackers
        self._episode_reward = 0.0
        self._episode_steps = 0
        self._episode_start_time = None
        self.episode_length = 0

    ################################
    # Controls needed for Crawler  #
    ################################
    def setEpsilon(self, epsilon):
        self.epsilon = epsilon

    def setLearningRate(self, alpha):
        self.alpha = alpha

    def setDiscount(self, discount):
        self.discount = discount

    def doAction(self,state,action):
        """
            Called by inherited class when
            an action is taken in a state
        """
        self.lastState = state
        self.lastAction = action
        self.episode_length += 1

    ###################
    # Pacman Specific #
    ###################
    def observationFunction(self, state):
        """
            This is where we ended up after our last action.
            The simulation should somehow ensure this is called
        """
        if not self.lastState is None:
            reward = state.getScore() - self.lastState.getScore()
            self.observeTransition(self.lastState, self.lastAction, state, reward)
        return state

    def registerInitialState(self, state): 
        self.startEpisode() 
        if (self.episodesSoFar == 0): 
            print('Beginning Training episodes')
            print(f"  numTraining  = {self.numTraining}")
            print(f"  epsilon = {self.epsilon}")
            print(f"  alpha   = {self.alpha}")
            print(f"  gamma   = {self.discount}")
        

    def final(self, state):
        """
          Called by Pacman game at the terminal state
        """
        deltaReward = state.getScore() - self.lastState.getScore()
        self.observeTransition(self.lastState, self.lastAction, state, deltaReward)
        self.stopEpisode()
    
        # Make sure we have this var
        if not 'episodeStartTime' in self.__dict__:
            self.episodeStartTime = time.time()
        if not 'lastWindowAccumRewards' in self.__dict__:
            self.lastWindowAccumRewards = 0.0
        if not 'lastWindowAccumLengths' in self.__dict__:
            self.lastWindowAccumLengths = 0.0
            
        # Accumulate reward and length for this window
        self.lastWindowAccumRewards += state.getScore()
        self.lastWindowAccumLengths += getattr(self, "episode_length", 0.0)
    
        NUM_EPS_UPDATE = 100
        if self.episodesSoFar % NUM_EPS_UPDATE == 0:
            print('Reinforcement Learning Status:')
            windowAvgReward = self.lastWindowAccumRewards / float(NUM_EPS_UPDATE)
            windowAvgLength = self.lastWindowAccumLengths / float(NUM_EPS_UPDATE)
            if self.episodesSoFar <= self.numTraining:
                trainAvg = self.accumTrainRewards / float(self.episodesSoFar)
                print('\tCompleted %d training episodes' % (self.episodesSoFar))
                print('\tAverage Rewards over all training: %.2f' % trainAvg)
            else:
                testAvg = float(self.accumTestRewards) / (self.episodesSoFar - self.numTraining)
                print('\tCompleted %d test episodes' % (self.episodesSoFar - self.numTraining))
                print('\tAverage Rewards over testing: %.2f' % testAvg)
                    
            print('\tAverage Rewards for last %d episodes: %.2f'  % (
                    NUM_EPS_UPDATE, windowAvgReward))
    
            print('\tAverage Length  for last %d episodes: %.2f'  % (
                    NUM_EPS_UPDATE, windowAvgLength))
    
            # timing: compute total elapsed for the window and the per-episode average
            elapsed = time.time() - self.episodeStartTime
            avg_time = elapsed / float(NUM_EPS_UPDATE)
            print(f'\tAverage Time per episode (last {NUM_EPS_UPDATE}): {avg_time:.4f} seconds')
    
            self.lastWindowAccumRewards = 0.0
            self.lastWindowAccumLengths = 0.0
            self.episodeStartTime = time.time()
    
        if self.episodesSoFar == self.numTraining:
            msg = 'Training Done (turning off epsilon and alpha)'
            print('%s\n%s' % (msg,'-' * len(msg)))

            # Pause before starting test episodes
            input("Press Enter to begin Testing games...")
    
        # ------------------------------------------------------
        # CSV Logging
        # ------------------------------------------------------
        if self.log_path:
            # Compute elapsed time for *this episode*
            if self._episode_start_time is not None:
                ep_elapsed = time.time() - self._episode_start_time
            else:
                ep_elapsed = 0.0
    
            # Determine train/test phase
            if self.episodesSoFar <= self.numTraining:
                phase = "train"  
            else:
                phase = "test"
    
            # Extractor name if present
            if hasattr(self, "featExtractor"):
                extractor_name = self.featExtractor.__class__.__name__
            else:
                extractor_name = "None"
    
            # Append CSV row
            with open(self.log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.datetime.now().isoformat(timespec="milliseconds"),
                    self.episodesSoFar,
                    phase,
                    f"{self._episode_reward:.6f}",
                    self._episode_steps,
                    f"{ep_elapsed:.6f}",
                    f"{self.epsilon:.6f}",
                    f"{self.alpha:.6f}",
                    f"{self.discount:.6f}",   # ReinforcementAgent uses gamma
                    type(self).__name__,
                    extractor_name,
                    self.layout_name, 
                ])

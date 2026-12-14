# featureExtractors.py
# --------------------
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


"Feature extractors for Pacman game states"

from game import Directions, Actions
import util

class FeatureExtractor:
    def getFeatures(self, state, action):
        """
          Returns a dict from features to counts
          Usually, the count will just be 1.0 for
          indicator functions.
        """
        util.raiseNotDefined()

class IdentityExtractor(FeatureExtractor):
    def getFeatures(self, state, action):
        feats = util.Counter()
        feats[(state,action)] = 1.0
        return feats

class CoordinateExtractor(FeatureExtractor):
    def getFeatures(self, state, action):
        feats = util.Counter()
        feats[state] = 1.0
        feats['x=%d' % state[0]] = 1.0
        feats['y=%d' % state[0]] = 1.0
        feats['action=%s' % action] = 1.0
        return feats

def closestFood(pos, food, walls):
    """
    closestFood -- this is similar to the function that we have
    worked on in the search project; here its all in one place
    """
    fringe = [(pos[0], pos[1], 0)]
    expanded = set()
    while fringe:
        pos_x, pos_y, dist = fringe.pop(0)
        if (pos_x, pos_y) in expanded:
            continue
        expanded.add((pos_x, pos_y))
        # if we find a food at this location then exit
        if food[pos_x][pos_y]:
            return dist
        # otherwise spread out from the location to its neighbours
        nbrs = Actions.getLegalNeighbors((pos_x, pos_y), walls)
        for nbr_x, nbr_y in nbrs:
            fringe.append((nbr_x, nbr_y, dist+1))
    # no food found
    return None

class SimpleExtractor(FeatureExtractor):
    """
    Extended SimpleExtractor with scared-ghost features.
    """

    def getFeatures(self, state, action):
        features = util.Counter()
        features["bias"] = 1.0

        # --- basic references ---
        food = state.getFood()
        walls = state.getWalls()
        ghostStates = state.getGhostStates()
        ghosts = [g.getPosition() for g in ghostStates]

        # --- pacman's next position after taking action ---
        x, y = state.getPacmanPosition()
        dx, dy = Actions.directionToVector(action)
        next_x, next_y = int(x + dx), int(y + dy)

        # =====================================================
        # 1. Standard features you already had
        # =====================================================

        # number of ANY ghosts (dangerous or scared) one step away
        features["#-of-ghosts-1-step-away"] = sum(
            (next_x, next_y) in Actions.getLegalNeighbors(g, walls)
            for g in ghosts
        )

        # food eaten?
        if food[next_x][next_y] and features["#-of-ghosts-1-step-away"] == 0:
            features["eats-food"] = 1.0

        # closest-food distance
        dist = closestFood((next_x, next_y), food, walls)
        if dist is not None:
            features["closest-food"] = float(dist) / (walls.width * walls.height)

        # =====================================================
        # 2. Scared-ghost and dangerous-ghost features
        # =====================================================

        scaredGhosts = []
        dangerousGhosts = []

        for g in ghostStates:
            pos = g.getPosition()
            if g.scaredTimer > 0:
                scaredGhosts.append(pos)
            else:
                dangerousGhosts.append(pos)

        # --- closest scared ghost ---
        if scaredGhosts:
            d = min(manhattanDistance((next_x, next_y), g) for g in scaredGhosts)
            features["closest-scared-ghost"] = 1.0 / (1.0 + d)
        else:
            features["closest-scared-ghost"] = 0.0

        # --- closest dangerous ghost ---
        if dangerousGhosts:
            d = min(manhattanDistance((next_x, next_y), g) for g in dangerousGhosts)
            features["closest-dangerous-ghost"] = 1.0 / (1.0 + d)
        else:
            features["closest-dangerous-ghost"] = 0.0

        # --- scared ghost one step away ---
        features["#-of-scared-ghosts-1-step-away"] = sum(
            (next_x, next_y) in Actions.getLegalNeighbors(g, walls)
            for g in scaredGhosts
        )

        # --- eating a scared ghost? ---
        features["eats-scared-ghost"] = 1.0 if (next_x, next_y) in scaredGhosts else 0.0

        # =====================================================
        # 3. Normalize
        # =====================================================
        features.divideAll(10.0)
        return features



from game import Directions
from featureExtractors import FeatureExtractor, SimpleExtractor
from game import Directions
import util
from util import Counter, manhattanDistance

class CustomExtractor(FeatureExtractor):
    """
    Extends SimpleExtractor with additional strategically useful features:
    - distance to closest ghost
    - number of capsules left
    - distance to closest capsule
    - fraction of food remaining
    """

    def __init__(self):
        super().__init__()
        self.simple = SimpleExtractor()

    def getFeatures(self, state, action):
        # Start with SimpleExtractor's features
        base_feats = self.simple.getFeatures(state, action)
        feats = util.Counter()
        feats.update(base_feats)

        # Basic info
        food = state.getFood()
        walls = state.getWalls()
        ghosts = state.getGhostPositions()
        capsules = state.getCapsules()

        # Location after taking action
        x, y = state.getPacmanPosition()
        dx, dy = Actions.directionToVector(action)
        nx, ny = int(x + dx), int(y + dy)

        width, height = walls.width, walls.height
        norm = float(width + height)  # for distance normalization

        # ---------------------------------------
        # 1. Distance to closest ghost
        # ---------------------------------------
        ghost_dists = []
        for gx, gy in ghosts:
            ghost_dists.append( abs(gx - nx) + abs(gy - ny) )

        if ghost_dists:
            feats["dist-closest-ghost"] = min(ghost_dists) / norm
        else:
            feats["dist-closest-ghost"] = 0.0

        # ---------------------------------------
        # 2. Capsule count
        # ---------------------------------------
        feats["#-capsules-left"] = float(len(capsules)) / 10.0  
        # (10.0 keeps values <= 1; typical boards have << 10 capsules)

        # ---------------------------------------
        # 3. Distance to closest capsule
        # ---------------------------------------
        if capsules:
            cap_dists = [
                abs(cx - nx) + abs(cy - ny) for (cx, cy) in capsules
            ]
            feats["dist-closest-capsule"] = min(cap_dists) / norm
        else:
            feats["dist-closest-capsule"] = 0.0

        # ---------------------------------------
        # 4. Fraction of food remaining
        # ---------------------------------------
        total_food = food.count()  # total pellets remaining
        initial_food = getattr(self, "_initial_food", None)

        # Store initial food count on first call
        if initial_food is None:
            self._initial_food = total_food
            initial_food = total_food

        if initial_food > 0:
            feats["food-fraction"] = float(total_food) / float(initial_food)
        else:
            feats["food-fraction"] = 0.0

        # ---------------------------------------
        # Optional normalization (keep within ~[0,1])
        # ---------------------------------------
        # SimpleExtractor already divides by 10 -> preserve consistency
        feats.divideAll(10.0)

        return feats



# ==========================================
# (5) Q-LEARNING (SELF-PLAY) ALGORITHM
# ==========================================
# Unlike the four algorithms above (all hand-coded rules/search), this is
# the only agent that actually "trained itself" — it played thousands of
# games against a copy of itself (self-play) and updated the weights of
# a state-evaluation function via TD-Learning.
#
# There are no hand-coded "smart play" rules here; the model learned on
# its own that "fewer pips in hand" and "more move flexibility" are good
# things, purely through trial and error — nobody told it that directly.
#
# Run train_rl_agent.py first to generate the rl_weights.json file,
# then this class will load and use it here.

import json
import os
import numpy as np

from helpers import get_possible_moves, apply_move
from rl_features import extract_features, FEATURE_DIM

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "rl_weights.json")


class QLearningMixin:
    def _load_rl_weights(self):
        if os.path.exists(WEIGHTS_PATH):
            with open(WEIGHTS_PATH) as f:
                data = json.load(f)
            return np.array(data["weights"], dtype=np.float64)
        # If nobody has trained the model yet, fall back to zero weights
        # (roughly equivalent to random moves)
        return np.zeros(FEATURE_DIM)

    def ai_qlearning(self):
        """
        Tries every legal move, computes the resulting state after each one,
        turns it into a feature vector, and scores it with the equation
        the model learned:
            Q(state) = weights . features(state)
        Then picks whichever move leads to the highest score.
        """
        if not hasattr(self, "_rl_weights"):
            self._rl_weights = self._load_rl_weights()

        moves = get_possible_moves(self.ai_hand, self.board)
        if not moves:
            return None

        best_score = -1e18
        best_tile = None

        for tile, direction in moves:
            new_board = apply_move(self.board, tile, direction)
            new_hand = [t for t in self.ai_hand if t != tile]
            feats = extract_features(new_board, new_hand, len(self.player_hand), len(self.pool))
            score = float(self._rl_weights.dot(feats))
            if score > best_score:
                best_score = score
                best_tile = tile

        return best_tile

"""
Turns a game state (after some candidate move) into a feature vector,
so the model can score it with a simple linear equation:
    Q(state) = weights . features(state)

This is the same idea behind the famous TD-Gammon (Backgammon): instead
of building a giant lookup table for every possible state (infeasible
for domino given the huge number of states), we extract a handful of
meaningful features from the state and let the model learn a "weight"
for each feature on its own.
"""

import numpy as np

FEATURE_DIM = 8


def extract_features(board, hand, opp_count, pool_count):
    """
    board: list of tiles on the table [(a,b), ...]
    hand: the hand we're evaluating (list of tiles)
    opp_count: number of tiles the opponent has (we don't know their values, just the count)
    pool_count: number of tiles left in the draw pool
    """
    if board:
        left, right = board[0][0], board[-1][1]
        mobility = sum(1 for t in hand if t[0] in (left, right) or t[1] in (left, right))
    else:
        mobility = len(hand)

    pip_sum = sum(t[0] + t[1] for t in hand)
    hand_size = len(hand)
    doubles = sum(1 for t in hand if t[0] == t[1])

    features = np.array([
        1.0,                      # bias term
        pip_sum / 50.0,           # total pips in hand (lower is better)
        hand_size / 7.0,          # tiles remaining (lower is better)
        doubles / 7.0,            # doubles in hand (strategically important)
        mobility / 7.0,           # moves available to us right now (higher = more flexibility)
        opp_count / 7.0,          # opponent's tile count (higher is better for us)
        pool_count / 28.0,        # game phase (early / late)
        len(board) / 28.0,        # length of the chain on the table
    ], dtype=np.float64)

    return features

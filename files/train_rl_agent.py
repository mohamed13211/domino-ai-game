"""
Training the domino model via Self-Play + TD-Learning
==================================================
Idea (exactly like TD-Gammon):

1. The same set of weights plays both side A and side B at once.
2. Every time a player makes a move, we compute the value of the new state Q(next_state).
3. We update the evaluation of "that same player's previous state" so it moves
   closer to the new value (TD error = new value - previously predicted value).
4. When the game ends (someone empties their hand, or it gets blocked), we give
   it a real reward (+1 win / -1 loss) and update its last state with it.
5. Repeat thousands of times -> the weights gradually improve on their own,
   with nobody telling the model "play like this" — it discovers the strategy
   purely from experience.

Result: an rl_weights.json file holding the final weights,
which qlearning.py reads and uses during actual gameplay.

Run: python train_rl_agent.py
"""

import random
import json
import os
import numpy as np

from helpers import get_possible_moves, apply_move
from rl_features import extract_features, FEATURE_DIM

ALPHA = 0.1          # learning rate
EPISODES = 200000       # number of self-play training games
EPSILON_START = 0.30   # exploration rate at the start
EPSILON_END = 0.02     # exploration rate at the end (once it's more confident)
SAFETY_TURNS = 200     # hard cap on turns per game (prevents any infinite loop)

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "rl_weights.json")


def has_valid_move(hand, board):
    if not board:
        return True
    l, r = board[0][0], board[-1][1]
    return any(t[0] in (l, r) or t[1] in (l, r) for t in hand)


def new_deal():
    tiles = [(i, j) for i in range(7) for j in range(i, 7)]
    random.shuffle(tiles)
    return tiles[:7], tiles[7:14], tiles[14:]


def choose_move(weights, hand, board, opp_count, pool_count, epsilon):
    """Returns (score, features, tile, direction, new_board, new_hand) for the best move
    (or a random one during exploration)"""
    moves = get_possible_moves(hand, board)
    if not moves:
        return None, None, None, None, None, None

    candidates = []
    for tile, direction in moves:
        new_board = apply_move(board, tile, direction)
        new_hand = [t for t in hand if t != tile]
        feats = extract_features(new_board, new_hand, opp_count, pool_count)
        score = float(weights.dot(feats))
        candidates.append((score, feats, tile, direction, new_board, new_hand))

    if random.random() < epsilon:
        return random.choice(candidates)
    return max(candidates, key=lambda c: c[0])


def play_episode(weights, epsilon):
    """Runs one full self-play game, updating `weights` in place via TD-Learning"""
    hands = {"A": None, "B": None}
    hands["A"], hands["B"], pool = new_deal()
    board = []
    turn = "A"
    prev_feats = {"A": None, "B": None}

    for _ in range(SAFETY_TURNS):
        hand = hands[turn]
        opp_hand = hands["B" if turn == "A" else "A"]

        # No legal move -> draw from the pool until one appears or the pool runs out
        while pool and not has_valid_move(hand, board):
            hand.append(pool.pop())

        score, feats, tile, direction, new_board, new_hand = choose_move(
            weights, hand, board, len(opp_hand), len(pool), epsilon
        )

        if tile is None:
            # Still no legal move even after drawing -> pass the turn
            if not pool and not has_valid_move(hands["A"], board) and not has_valid_move(hands["B"], board):
                # Game is blocked: whoever has fewer pips wins
                pA = sum(t[0] + t[1] for t in hands["A"])
                pB = sum(t[0] + t[1] for t in hands["B"])
                reward = {"A": 0.0, "B": 0.0}
                if pA < pB:
                    reward["A"], reward["B"] = 1.0, -1.0
                elif pB < pA:
                    reward["A"], reward["B"] = -1.0, 1.0
                for side in ("A", "B"):
                    if prev_feats[side] is not None:
                        error = reward[side] - weights.dot(prev_feats[side])
                        weights += ALPHA * error * prev_feats[side]
                return
            turn = "B" if turn == "A" else "A"
            continue

        # TD update: move "the last state from this same player" closer to the new value
        if prev_feats[turn] is not None:
            td_error = score - weights.dot(prev_feats[turn])
            weights += ALPHA * td_error * prev_feats[turn]
        prev_feats[turn] = feats

        board = new_board
        hands[turn] = new_hand

        if not new_hand:
            # Current player emptied their hand = win! Update both sides with the real reward
            other = "B" if turn == "A" else "A"
            error_win = 1.0 - weights.dot(prev_feats[turn])
            weights += ALPHA * error_win * prev_feats[turn]
            if prev_feats[other] is not None:
                error_lose = -1.0 - weights.dot(prev_feats[other])
                weights += ALPHA * error_lose * prev_feats[other]
            return

        turn = "B" if turn == "A" else "A"

    # If the safety cap is hit with no result, just skip this episode (extremely rare)


def train():
    weights = np.zeros(FEATURE_DIM)
    for ep in range(EPISODES):
        epsilon = EPSILON_START - (EPSILON_START - EPSILON_END) * (ep / EPISODES)
        play_episode(weights, epsilon)
        if (ep + 1) % 2000 == 0:
            print(f"  episode {ep + 1}/{EPISODES} ... current weights: {np.round(weights, 3)}")
    return weights


if __name__ == "__main__":
    print(f"Starting training: {EPISODES} self-play episodes...")
    final_weights = train()
    with open(WEIGHTS_PATH, "w") as f:
        json.dump({"weights": final_weights.tolist()}, f, indent=2)
    print("\nTraining complete. Final weights saved to rl_weights.json:")
    print(np.round(final_weights, 4))

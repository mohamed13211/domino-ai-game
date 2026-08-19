# MONTE CARLO ALGORITHM

import random
import copy
from helpers import get_possible_moves, apply_move


class MonteCarlMixin:
    def simulate_random_game(self, board, ai_hand, player_hand, pool):
        """
        Plays out a full game completely randomly from a given point.
        Returns:  1  if the AI wins
                 -1  if the player wins
        """
        board = copy.deepcopy(board)
        ai_hand = list(ai_hand)
        player_hand = list(player_hand)
        pool = list(pool)
        turn = "AI"

        for _ in range(30):  # hard cap of 30 turns to prevent an infinite loop
            # Check if the game has ended
            if not ai_hand:
                return 1   # AI's hand is empty -> AI wins
            if not player_hand:
                return -1  # Player's hand is empty -> player wins

            if turn == "AI":
                moves = get_possible_moves(ai_hand, board)
                if moves:
                    # Pick a random move from the available ones
                    tile, direction = random.choice(moves)
                    board = apply_move(board, tile, direction)
                    ai_hand.remove(tile)
                elif pool:
                    ai_hand.append(pool.pop())
                turn = "PLAYER"
            else:
                moves = get_possible_moves(player_hand, board)
                if moves:
                    tile, direction = random.choice(moves)
                    board = apply_move(board, tile, direction)
                    player_hand.remove(tile)
                elif pool:
                    player_hand.append(pool.pop())
                turn = "AI"

        # If the game got blocked, whoever has fewer pips wins
        ai_s = sum(t[0] + t[1] for t in ai_hand)
        p_s = sum(t[0] + t[1] for t in player_hand)
        return 1 if ai_s <= p_s else -1

    def ai_montecarlo(self, simulations=80):
        """
        For every legal move:
          - runs 80 random simulations
          - counts how many times the AI won
        Picks whichever move has the highest win rate.
        """
        moves = get_possible_moves(self.ai_hand, self.board)
        if not moves:
            return None

        # Collect distinct tiles (avoid double-counting the same tile)
        unique_tiles = list({t for t, _ in moves})

        best_tile = None
        best_wins = -1

        for tile in unique_tiles:
            wins = 0
            direction = next(d for t, d in moves if t == tile)
            new_board = apply_move(self.board, tile, direction)
            new_ai = [t for t in self.ai_hand if t != tile]

            # Run `simulations` random playouts
            for _ in range(simulations):
                result = self.simulate_random_game(new_board, new_ai,
                                                   self.player_hand, self.pool)
                if result == 1:
                    wins += 1

            # Keep the move with the most wins
            if wins > best_wins:
                best_wins = wins
                best_tile = tile

        return best_tile

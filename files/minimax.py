# ==========================================
# (2) MINIMAX ALGORITHM
# ==========================================
# Idea: think `depth` moves ahead over all possible moves.
# MAX = AI's turn (tries to increase its value)
# MIN = player's turn (tries to decrease AI's value)

from helpers import get_possible_moves, apply_move, evaluate_state


class MinimaxMixin:
    def minimax(self, board, ai_hand, player_hand, pool, depth, is_maximizing):
        """
        Minimax with no pruning — thinks `depth` moves ahead.

        Base cases:
          - AI's hand is empty     -> +100 + player's remaining pips  (AI won!)
          - Player's hand is empty -> -100 - AI's remaining pips      (AI lost!)
          - depth == 0              -> evaluate_state()                (evaluate current state)
        """
        # Base cases
        if not ai_hand:
            return 100 + sum(t[0] + t[1] for t in player_hand)
        if not player_hand:
            return -(100 + sum(t[0] + t[1] for t in ai_hand))
        if depth == 0:
            return evaluate_state(ai_hand, player_hand)

        if is_maximizing:
            # AI's turn — tries to pick the highest value
            moves = get_possible_moves(ai_hand, board)
            if not moves:
                # No legal move -> draw from the pool
                if pool:
                    return self.minimax(board, ai_hand + [pool[-1]], player_hand, pool[:-1], depth - 1, False)
                return evaluate_state(ai_hand, player_hand)

            best = -9999
            for tile, direction in moves:
                new_board = apply_move(board, tile, direction)
                new_ai = [t for t in ai_hand if t != tile]
                val = self.minimax(new_board, new_ai, player_hand, pool, depth - 1, False)
                best = max(best, val)
            return best

        else:
            # Player's turn — tries to pick the lowest value (worst for the AI)
            moves = get_possible_moves(player_hand, board)
            if not moves:
                if pool:
                    return self.minimax(board, ai_hand, player_hand + [pool[-1]], pool[:-1], depth - 1, True)
                return evaluate_state(ai_hand, player_hand)

            best = 9999
            for tile, direction in moves:
                new_board = apply_move(board, tile, direction)
                new_player = [t for t in player_hand if t != tile]
                val = self.minimax(new_board, ai_hand, new_player, pool, depth - 1, True)
                best = min(best, val)
            return best

    def ai_minimax(self):
        """
        Tries every legal move, calls minimax on each one,
        and picks the move that returns the highest score.
        depth=3 -> looks 3 moves ahead.
        """
        moves = get_possible_moves(self.ai_hand, self.board)
        if not moves:
            return None

        best_score = -9999
        best_tile = None
        depth = 3  # lookahead depth

        for tile, direction in moves:
            new_board = apply_move(self.board, tile, direction)
            new_ai = [t for t in self.ai_hand if t != tile]
            score = self.minimax(new_board, new_ai, self.player_hand, self.pool, depth, False)
            if score > best_score:
                best_score = score
                best_tile = tile

        return best_tile

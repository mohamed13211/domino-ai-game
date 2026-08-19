# ==========================================
# (3) ALPHA-BETA PRUNING ALGORITHM
# ==========================================
# Idea: exactly like Minimax, but it cuts off branches that can't matter.
# Alpha = best value found so far for the AI (MAX)
# Beta  = best value found so far for the player (MIN)
# If Beta <= Alpha -> prune the branch and save time!

from helpers import get_possible_moves, apply_move, evaluate_state


class AlphaBetaMixin:
    def alphabeta(self, board, ai_hand, player_hand, pool, depth, alpha, beta, is_maximizing):
        """
        Minimax with Alpha-Beta Pruning.
        Faster than plain Minimax because it prunes branches that won't matter.
        """
        # Base cases (same as Minimax)
        if not ai_hand:
            return 100 + sum(t[0] + t[1] for t in player_hand)
        if not player_hand:
            return -(100 + sum(t[0] + t[1] for t in ai_hand))
        if depth == 0:
            return evaluate_state(ai_hand, player_hand)

        if is_maximizing:
            # AI's turn (MAX)
            moves = get_possible_moves(ai_hand, board)
            if not moves:
                if pool:
                    return self.alphabeta(board, ai_hand + [pool[-1]], player_hand,
                                         pool[:-1], depth - 1, alpha, beta, False)
                return evaluate_state(ai_hand, player_hand)

            best = -9999
            for tile, direction in moves:
                new_board = apply_move(board, tile, direction)
                new_ai = [t for t in ai_hand if t != tile]
                val = self.alphabeta(new_board, new_ai, player_hand, pool,
                                     depth - 1, alpha, beta, False)
                best = max(best, val)
                alpha = max(alpha, best)
                if beta <= alpha:
                    break  # Alpha pruning — the player would never let this branch happen
            return best

        else:
            # Player's turn (MIN)
            moves = get_possible_moves(player_hand, board)
            if not moves:
                if pool:
                    return self.alphabeta(board, ai_hand, player_hand + [pool[-1]],
                                         pool[:-1], depth - 1, alpha, beta, True)
                return evaluate_state(ai_hand, player_hand)

            best = 9999
            for tile, direction in moves:
                new_board = apply_move(board, tile, direction)
                new_player = [t for t in player_hand if t != tile]
                val = self.alphabeta(new_board, ai_hand, new_player, pool,
                                     depth - 1, alpha, beta, True)
                best = min(best, val)
                beta = min(beta, best)
                if beta <= alpha:
                    break  # Beta pruning — the AI would never choose this branch
            return best

    def ai_alphabeta(self):
        """
        Picks the best move using Alpha-Beta Pruning.
        depth=4 -> can search deeper than Minimax in the same time budget!
        """
        moves = get_possible_moves(self.ai_hand, self.board)
        if not moves:
            return None

        best_score = -9999
        best_tile = None
        depth = 4  # deeper than Minimax, thanks to pruning

        for tile, direction in moves:
            new_board = apply_move(self.board, tile, direction)
            new_ai = [t for t in self.ai_hand if t != tile]
            score = self.alphabeta(new_board, new_ai, self.player_hand, self.pool,
                                   depth, -9999, 9999, False)
            if score > best_score:
                best_score = score
                best_tile = tile

        return best_tile

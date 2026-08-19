# ==========================================
# (1) GREEDY ALGORITHM
# ==========================================
# Idea: pick the heaviest legal tile right now, with no lookahead at all.

class GreedyMixin:
    def ai_greedy(self):
        """
        Picks the heaviest legal tile (highest pip sum).
        Decides in a single immediate step — the fastest and simplest strategy.
        """
        if not self.board:
            return None
        l, r = self.board[0][0], self.board[-1][1]
        possible = [t for t in self.ai_hand if t[0] in (l, r) or t[1] in (l, r)]
        if possible:
            return max(possible, key=lambda x: x[0] + x[1])
        return None

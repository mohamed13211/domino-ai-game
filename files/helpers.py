import copy

# ==========================================
# Helper functions shared by all algorithms
# ==========================================

def get_possible_moves(hand, board):
    """Return every legal move together with its direction (right/left)"""
    if not board:
        return [(t, "right") for t in hand]
    l, r = board[0][0], board[-1][1]
    moves = []
    for t in hand:
        if t[1] == r or t[0] == r:
            moves.append((t, "right"))
        if t[0] == l or t[1] == l:
            moves.append((t, "left"))
    return moves


def apply_move(board, tile, direction):
    """Apply a move to a copy of the board (without mutating the original)"""
    board = copy.deepcopy(board)
    if not board:
        board.append(tile)
        return board
    l, r = board[0][0], board[-1][1]
    if direction == "right":
        if tile[0] == r:
            board.append(tile)
        elif tile[1] == r:
            board.append((tile[1], tile[0]))
    else:
        if tile[1] == l:
            board.insert(0, tile)
        elif tile[0] == l:
            board.insert(0, (tile[1], tile[0]))
    return board


def evaluate_state(ai_hand, player_hand):
    """
    Evaluate the current game state:
    player's pips - AI's pips -> the higher this is, the better for the AI
    (fewer pips in the AI's hand = better for the AI)
    """
    ai_score = sum(t[0] + t[1] for t in ai_hand)
    player_score = sum(t[0] + t[1] for t in player_hand)
    return player_score - ai_score

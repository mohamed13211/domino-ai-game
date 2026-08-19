import tkinter as tk
from tkinter import messagebox
import random
import copy

from helpers import get_possible_moves, apply_move, evaluate_state
from greedy import GreedyMixin
from minimax import MinimaxMixin
from alphabeta import AlphaBetaMixin
from montecarlo import MonteCarlMixin
from qlearning import QLearningMixin


class DominoGame(GreedyMixin, MinimaxMixin, AlphaBetaMixin, MonteCarlMixin, QLearningMixin):
    """
    Main game class — inherits from all the AI Mixins:
      - GreedyMixin     -> ai_greedy()
      - MinimaxMixin    -> ai_minimax()
      - AlphaBetaMixin  -> ai_alphabeta()
      - MonteCarlMixin  -> ai_montecarlo()
      - QLearningMixin  -> ai_qlearning()   (the only one that "trained itself" via self-play)
    """

    def __init__(self, root):
        self.root = root
        self.root.title("domino ai project AboHamada")
        self.root.geometry("1150x900")
        self.root.configure(bg="#1e272e")

        # Total match score
        self.player_total_score = 0
        self.ai_total_score = 0
        self.winning_limit = 101

        # Selected AI algorithm
        self.selected_algorithm = tk.StringVar(value="Greedy")

        self.init_game_data()
        self.setup_ui()
        self.render_all()

    def init_game_data(self):
        """Initialize a new round's data"""
        self.tiles = [(i, j) for i in range(7) for j in range(i, 7)]
        random.shuffle(self.tiles)
        self.player_hand = self.tiles[:7]
        self.ai_hand = self.tiles[7:14]
        self.pool = self.tiles[14:]
        self.board = []
        self.turn = "PLAYER"

    def setup_ui(self):
        # Total score panel
        self.score_frame = tk.Frame(self.root, bg="#34495e", pady=10)
        self.score_frame.pack(fill="x")

        self.score_label = tk.Label(self.score_frame,
                                    text="",
                                    font=("Arial", 20, "bold"), fg="#f1c40f", bg="#34495e")
        self.score_label.pack()

        tk.Label(self.root, text="Domino AI", font=("Arial", 26, "bold"),
                 fg="#f5f6fa", bg="#1e272e").pack(pady=5)

        # ========== Algorithm selector ==========
        algo_frame = tk.Frame(self.root, bg="#2c3e50", pady=8)
        algo_frame.pack(fill="x", padx=20)

        tk.Label(algo_frame, text="🧠 Choose AI algorithm:", font=("Arial", 13, "bold"),
                 fg="#f1c40f", bg="#2c3e50").pack(side="right", padx=10)

        algorithms = [
            ("Greedy (original)", "Greedy"),
            ("Minimax", "Minimax"),
            ("Alpha-Beta", "AlphaBeta"),
            ("Monte Carlo", "MonteCarlo"),
            ("Q-Learning (self-trained)", "QLearning"),
        ]
        colors = {"Greedy": "#e67e22", "Minimax": "#27ae60",
                  "AlphaBeta": "#8e44ad", "MonteCarlo": "#2980b9",
                  "QLearning": "#e84393"}

        for text, val in algorithms:
            rb = tk.Radiobutton(algo_frame, text=text, variable=self.selected_algorithm,
                                value=val, font=("Arial", 11, "bold"),
                                fg=colors[val], bg="#2c3e50",
                                selectcolor="#1e272e", activebackground="#2c3e50")
            rb.pack(side="right", padx=8)

        # Opponent's tiles area
        self.ai_canvas = tk.Canvas(self.root, width=1000, height=60,
                                   bg="#1e272e", highlightthickness=0)
        self.ai_canvas.pack()

        # Play area (the chain / board)
        self.canvas = tk.Canvas(self.root, width=1100, height=260, bg="#2f3640",
                                highlightthickness=2, highlightbackground="#dcdde1")
        self.canvas.pack(pady=10)

        # Info + draw area
        self.info_frame = tk.Frame(self.root, bg="#1e272e")
        self.info_frame.pack(fill="x", padx=50)

        self.status_label = tk.Label(self.info_frame, text="Your turn",
                                     font=("Arial", 16, "bold"), fg="#00a8ff", bg="#1e272e")
        self.status_label.pack(side="right")

        self.pool_canvas = tk.Canvas(self.info_frame, width=180, height=50,
                                     bg="#1e272e", highlightthickness=0)
        self.pool_canvas.pack(side="left")

        # Buttons
        self.btn_frame = tk.Frame(self.root, bg="#1e272e")
        self.btn_frame.pack(pady=5)

        tk.Button(self.btn_frame, text="Draw tile", command=self.player_draw,
                  bg="#e67e22", fg="white", font=("Arial", 12, "bold"), width=15).pack(side="right", padx=10)
        tk.Button(self.btn_frame, text="New game", command=self.full_reset,
                  bg="#c23616", fg="white", font=("Arial", 12, "bold"), width=15).pack(side="right", padx=10)

        # Player's hand area
        tk.Label(self.root, text="Your tiles (click to play):", font=("Arial", 12),
                 fg="#bdc3c7", bg="#1e272e").pack()
        self.hand_canvas = tk.Canvas(self.root, width=1050, height=120,
                                     bg="#1e272e", highlightthickness=0)
        self.hand_canvas.pack(pady=5)

    def draw_domino(self, canvas, x, y, val1, val2, hidden=False, is_board=False, scale=1.0):
        w, h = 60 * scale, 30 * scale
        if hidden:
            canvas.create_rectangle(x, y, x + w, y + h, fill="#7f8c8d", outline="#2c3e50", width=2)
            canvas.create_text(x + w // 2, y + h // 2, text="?", fill="#bdc3c7",
                               font=("Arial", int(14 * scale), "bold"))
        else:
            color = "#fbc531" if is_board else "#ffffff"
            canvas.create_rectangle(x, y, x + w, y + h, fill=color, outline="#2f3640", width=2)
            canvas.create_line(x + w // 2, y, x + w // 2, y + h, fill="#2f3640", width=1)
            canvas.create_text(x + w // 4, y + h // 2, text=str(val1),
                               font=("Arial", int(11 * scale), "bold"))
            canvas.create_text(x + 3 * w // 4, y + h // 2, text=str(val2),
                               font=("Arial", int(11 * scale), "bold"))

    def render_all(self):
        self.canvas.delete("all")
        self.hand_canvas.delete("all")
        self.ai_canvas.delete("all")
        self.pool_canvas.delete("all")
        self.score_label.config(text=f"You: {self.player_total_score}  |  Computer: {self.ai_total_score}")

        # Current algorithm name shown on the board
        algo_names = {"Greedy": "🟠 Greedy", "Minimax": "🟢 Minimax",
                      "AlphaBeta": "🟣 Alpha-Beta", "MonteCarlo": "🔵 Monte Carlo",
                      "QLearning": "🩷 Q-Learning"}
        algo = self.selected_algorithm.get()
        self.canvas.create_text(10, 15, anchor="w",
                                text=f"Algorithm: {algo_names.get(algo, algo)}",
                                fill="#f1c40f", font=("Arial", 11, "bold"))

        # Opponent's tiles
        for i in range(len(self.ai_hand)):
            self.draw_domino(self.ai_canvas, 350 + (i * 65), 10, 0, 0, hidden=True)

        # Draw pool
        if self.pool:
            self.draw_domino(self.pool_canvas, 10, 10, 0, 0, hidden=True)
            self.pool_canvas.create_text(110, 25, text=f"Pool: {len(self.pool)}",
                                         fill="white", font=("Arial", 10, "bold"))

        # Draw the chain
        if self.board:
            num_tiles = len(self.board)
            spacing = 62 if num_tiles <= 12 else (1000 / num_tiles)
            scale = 1.0 if num_tiles <= 15 else 0.8
            total_w = num_tiles * spacing
            start_x = (1100 - total_w) // 2
            for i, tile in enumerate(self.board):
                self.draw_domino(self.canvas, start_x + (i * spacing), 130,
                                 tile[0], tile[1], is_board=True, scale=scale)

        # Player's hand
        for i, tile in enumerate(self.player_hand):
            x_pos = 50 + (i * 70)
            self.draw_domino(self.hand_canvas, x_pos, 20, tile[0], tile[1])
            if self.turn == "PLAYER":
                area = self.hand_canvas.create_rectangle(x_pos, 20, x_pos + 60, 50,
                                                         fill="", outline="", tags="tile")
                self.hand_canvas.tag_bind(area, "<Button-1>", lambda e, t=tile: self.player_move(t))

    def check_game_over(self):
        round_winner = None
        points = 0

        if not self.player_hand:
            round_winner = "PLAYER"
            points = sum(t[0] + t[1] for t in self.ai_hand)
        elif not self.ai_hand:
            round_winner = "AI"
            points = sum(t[0] + t[1] for t in self.player_hand)
        elif not self.pool and not self.has_valid_move(self.player_hand) and not self.has_valid_move(self.ai_hand):
            p_s = sum(t[0] + t[1] for t in self.player_hand)
            a_s = sum(t[0] + t[1] for t in self.ai_hand)
            if p_s < a_s:
                round_winner = "PLAYER"; points = a_s
            elif a_s < p_s:
                round_winner = "AI"; points = p_s
            else:
                messagebox.showinfo("Draw", "Blocked game — tied on points!")
                self.init_game_data(); self.render_all(); return True

        if round_winner:
            if round_winner == "PLAYER":
                self.player_total_score += points
                msg = f"You win the round! +{points} points"
            else:
                self.ai_total_score += points
                msg = f"The computer wins the round! +{points} points"

            messagebox.showinfo("Round over", msg)

            if self.player_total_score >= self.winning_limit:
                messagebox.showinfo("Champion!", "You beat the computer!"); self.full_reset()
            elif self.ai_total_score >= self.winning_limit:
                messagebox.showinfo("Tough luck", "The computer beat you!"); self.full_reset()
            else:
                self.init_game_data()
            self.render_all()
            return True
        return False

    def has_valid_move(self, hand):
        if not self.board: return True
        l, r = self.board[0][0], self.board[-1][1]
        return any(t[0] in (l, r) or t[1] in (l, r) for t in hand)

    def place_tile_on_board(self, tile):
        """Place a tile onto the actual self.board"""
        if not self.board:
            self.board.append(tile)
            return
        l, r = self.board[0][0], self.board[-1][1]
        if tile[0] == r: self.board.append(tile)
        elif tile[1] == r: self.board.append((tile[1], tile[0]))
        elif tile[1] == l: self.board.insert(0, tile)
        elif tile[0] == l: self.board.insert(0, (tile[1], tile[0]))

    # ==========================================
    # Main ai_turn function (dispatches to the selected algorithm)
    # ==========================================
    def ai_turn(self):
        if not self.board: return

        algo = self.selected_algorithm.get()
        chosen_tile = None

        if algo == "Greedy":
            chosen_tile = self.ai_greedy()
        elif algo == "Minimax":
            chosen_tile = self.ai_minimax()
        elif algo == "AlphaBeta":
            chosen_tile = self.ai_alphabeta()
        elif algo == "MonteCarlo":
            chosen_tile = self.ai_montecarlo()
        elif algo == "QLearning":
            chosen_tile = self.ai_qlearning()

        if chosen_tile:
            self.place_tile_on_board(chosen_tile)
            self.ai_hand.remove(chosen_tile)
        else:
            while self.pool and not self.has_valid_move(self.ai_hand):
                drawn = self.pool.pop()
                self.ai_hand.append(drawn)
                self.render_all()
                if self.has_valid_move([drawn]):
                    self.place_tile_on_board(drawn)
                    self.ai_hand.remove(drawn)
                    break

        self.turn = "PLAYER"
        self.status_label.config(text="Your turn", fg="#00a8ff")
        self.render_all()
        self.check_game_over()

    def player_move(self, tile):
        if not self.board:
            self.board.append(tile); self.player_hand.remove(tile)
        else:
            l, r = self.board[0][0], self.board[-1][1]
            if tile[0] == r: self.board.append(tile)
            elif tile[1] == r: self.board.append((tile[1], tile[0]))
            elif tile[1] == l: self.board.insert(0, tile)
            elif tile[0] == l: self.board.insert(0, (tile[1], tile[0]))
            else:
                messagebox.showwarning("Invalid move", "That tile doesn't fit either end."); return
            self.player_hand.remove(tile)

        self.render_all()
        if self.check_game_over(): return
        self.turn = "AI"
        self.status_label.config(text="Thinking...", fg="#e74c3c")
        self.root.after(800, self.ai_turn)

    def player_draw(self):
        if self.turn == "PLAYER" and self.pool:
            self.player_hand.append(self.pool.pop())
            self.render_all(); self.check_game_over()

    def full_reset(self):
        self.player_total_score = 0; self.ai_total_score = 0
        self.init_game_data(); self.render_all()

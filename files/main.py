import tkinter as tk
from domino_game import DominoGame

# ==========================================
# Main entry point of the program
# ==========================================

if __name__ == "__main__":
    root = tk.Tk()
    app = DominoGame(root)
    root.mainloop()

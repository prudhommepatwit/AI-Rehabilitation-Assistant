"""Launch screen for the rehabilitation assistant research prototype."""
from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[2]
NAVY, TEAL, BG, INK, MUTED = "#123047", "#087e78", "#f2f6f7", "#193746", "#617786"


def main() -> None:
    root = tk.Tk()
    root.title("Rehab Assistant | Research prototype")
    root.geometry("860x650")
    root.minsize(760, 590)
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.configure("TButton", font=("Segoe UI", 11, "bold"), padding=(14, 10))
    style.configure("Card.TLabel", background="white", foreground=INK, font=("Segoe UI", 11))

    shell = tk.Frame(root, bg=BG)
    shell.pack(fill="both", expand=True, padx=40, pady=32)
    tk.Label(shell, text="REHABILITATION  /  RESEARCH PROTOTYPE", bg=BG, fg=TEAL,
             font=("Segoe UI", 10, "bold")).pack(anchor="w")
    tk.Label(shell, text="A clearer starting point\nfor movement and recovery", bg=BG, fg=NAVY,
             font=("Segoe UI", 27, "bold"), justify="left").pack(anchor="w", pady=(12, 7))
    tk.Label(shell, text="Explore a transparent intake baseline and a webcam movement demo.", bg=BG,
             fg=MUTED, font=("Segoe UI", 12)).pack(anchor="w", pady=(0, 22))

    cards = tk.Frame(shell, bg=BG)
    cards.pack(fill="x")
    for column in range(2):
        cards.columnconfigure(column, weight=1, uniform="card")
    for col, (eyebrow, title, body, script, button) in enumerate((
        ("01  /  INTAKE", "Share what matters", "Enter a goal, symptoms, and activities that feel difficult. Review the phrases the baseline found.", "goal_intake.py", "Open intake"),
        ("02  /  MOVEMENT", "Try the live demo", "Use a webcam to explore two movement labels and an experimental score estimate.", "live_exercise_score.py", "Open movement demo"),
    )):
        card = tk.Frame(cards, bg="white", padx=22, pady=20, highlightthickness=1, highlightbackground="#dce6e8")
        card.grid(row=0, column=col, sticky="nsew", padx=(0, 9) if col == 0 else (9, 0))
        tk.Label(card, text=eyebrow, bg="white", fg=TEAL, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(card, text=title, bg="white", fg=NAVY, font=("Segoe UI", 17, "bold")).pack(anchor="w", pady=(12, 5))
        tk.Label(card, text=body, bg="white", fg=MUTED, font=("Segoe UI", 10), wraplength=295,
                 justify="left", height=4).pack(anchor="w", fill="x", pady=(0, 12))
        ttk.Button(card, text=button, command=lambda name=script: subprocess.Popen(
            [sys.executable, str(ROOT / "codes" / "prototype" / name)], cwd=str(ROOT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        )).pack(anchor="w")

    tk.Label(shell, text="WHAT THE RESEARCH SHOWS", bg=BG, fg=NAVY,
             font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(26, 10))
    stats = tk.Frame(shell, bg=BG)
    stats.pack(fill="x")
    for col, (value, label) in enumerate((("95 / 95", "held-out exercise videos classified correctly"),
                                          ("8.95 pts", "EAAQ mean absolute error; R² 0.192"),
                                          ("0.763 F1", "fact extraction on 50 held-out messages"))):
        box = tk.Frame(stats, bg="#e6eff0", padx=13, pady=12)
        box.grid(row=0, column=col, sticky="nsew", padx=(0, 8) if col < 2 else 0)
        stats.columnconfigure(col, weight=1)
        tk.Label(box, text=value, bg="#e6eff0", fg=TEAL, font=("Segoe UI", 17, "bold")).pack(anchor="w")
        tk.Label(box, text=label, bg="#e6eff0", fg=INK, font=("Segoe UI", 9), wraplength=190,
                 justify="left").pack(anchor="w", pady=(3, 0))

    tk.Label(shell, text="Research demonstration only · Not for diagnosis, treatment, or exercise decisions · Review all extracted details",
             bg=BG, fg=MUTED, font=("Segoe UI", 9), wraplength=760, justify="left").pack(anchor="w", pady=(22, 0))
    root.mainloop()


if __name__ == "__main__":
    main()

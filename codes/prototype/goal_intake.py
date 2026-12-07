"""Desktop goal and condition intake prototype using the project's fact extractor."""
from __future__ import annotations

import re
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes" / "analysis"))
from fact_extraction import extract_facts  # noqa: E402


def extract_goals(text: str) -> list[str]:
    """Return explicitly stated goal phrases; this deliberately avoids inference."""
    goals = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        match = re.search(r"\b(?:my goal is to|i want to|i would like to|hope to|aim to)\s+(.+)", sentence, re.I)
        if match:
            goals.append(match.group(1).strip(" .!?"))
    return goals


def main() -> None:
    root = tk.Tk()
    root.title("Rehab Assistant | Goal & Condition Intake")
    root.geometry("960x760")
    root.minsize(820, 650)
    root.configure(bg="#f2f6f7")
    navy, teal, muted = "#123047", "#087e78", "#617786"
    style = ttk.Style(root)
    style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=(12, 8))
    shell = tk.Frame(root, bg="#f2f6f7")
    shell.pack(fill="both", expand=True, padx=32, pady=24)
    tk.Label(shell, text="01  /  GOAL & CONDITION INTAKE", bg="#f2f6f7", fg=teal,
             font=("Segoe UI", 10, "bold")).pack(anchor="w")
    tk.Label(shell, text="Start with your own words", bg="#f2f6f7", fg=navy,
             font=("Segoe UI", 25, "bold")).pack(anchor="w", pady=(8, 3))
    tk.Label(shell, text="Share a goal, a symptom, or an activity that feels difficult. The prototype highlights what it can identify.",
             bg="#f2f6f7", fg=muted, font=("Segoe UI", 11), wraplength=880,
             justify="left").pack(anchor="w", pady=(0, 16))

    entry_card = tk.Frame(shell, bg="white", padx=16, pady=13, highlightthickness=1, highlightbackground="#dce6e8")
    entry_card.pack(fill="x")
    tk.Label(entry_card, text="YOUR DESCRIPTION", bg="white", fg=navy,
             font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 8))
    entry = tk.Text(entry_card, height=5, wrap="word", font=("Segoe UI", 11), padx=9, pady=8,
                    relief="flat", bg="#f7fafb", undo=True)
    entry.pack(fill="x")
    entry.insert("1.0", "My goal is to walk for 20 minutes. I have pain in my left knee and difficulty climbing stairs.")
    actions = tk.Frame(entry_card, bg="white")
    actions.pack(fill="x", pady=(10, 0))

    def analyze() -> None:
        text = entry.get("1.0", "end").strip()
        if not text:
            messagebox.showinfo("Add a description", "Enter a goal or condition description first.")
            return
        facts = extract_facts(text)
        goals = extract_goals(text)
        lines = ["REVIEW YOUR DESCRIPTION", "", "GOALS"]
        lines.extend([f"• {goal}" for goal in goals] or ["• No explicit goal phrase detected. Try ‘My goal is to…’ or ‘I want to…’."])
        lines += ["", "CONDITION AND FUNCTION FACTS"]
        if facts:
            for f in facts:
                status = {"present": "reported", "absent": "explicitly denied", "uncertain": "uncertain"}.get(f["status"], f["status"])
                label = "Symptom" if f["type"] == "symptom" else "Activity limitation"
                detail = f"{label}: {f['value']} ({status})"
                if f.get("body_site"):
                    detail += f" at {f['body_site']}"
                if f.get("affected_side"):
                    detail += f" ({f['affected_side']} side)"
                lines.append("• " + detail)
        else:
            lines.append("• No supported symptom or activity limitation was detected.")
        lines += ["", "Review these extracted phrases for accuracy. This prototype does not diagnose or recommend exercises."]
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("1.0", "\n".join(lines))
        output.configure(state="disabled")

    result_card = tk.Frame(shell, bg="white", padx=16, pady=13, highlightthickness=1, highlightbackground="#dce6e8")
    result_card.pack(fill="both", expand=True, pady=(14, 0))
    tk.Label(result_card, text="EXTRACTED DETAILS", bg="white", fg=navy,
             font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 8))
    output = tk.Text(result_card, height=15, wrap="word", font=("Segoe UI", 10), padx=10, pady=9,
                     relief="flat", bg="#f7fafb", state="disabled", spacing1=2, spacing3=2)
    output.pack(fill="both", expand=True)
    def clear() -> None:
        entry.delete("1.0", "end")
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("1.0", "Your reviewed extraction will appear here.")
        output.configure(state="disabled")
    ttk.Button(actions, text="Clear", command=clear).pack(side="left")
    ttk.Button(actions, text="Review details", command=analyze).pack(side="right")
    output.configure(state="normal")
    output.insert("1.0", "Your reviewed extraction will appear here.")
    output.configure(state="disabled")
    root.mainloop()


if __name__ == "__main__":
    main()

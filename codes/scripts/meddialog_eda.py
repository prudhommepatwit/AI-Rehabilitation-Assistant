"""Aggregate EDA and a transparent lexical baseline for MedDialog.

No patient text is written to disk. Pass the parent Data directory with --data-root.
The lexical baseline is an exploratory mention counter, not a medical classifier.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


LEXICON = {
    "pain_or_discomfort": [
        "pain", "ache", "aching", "sore", "soreness", "hurt", "hurts", "hurting",
    ],
    "sensory": ["numb", "numbness", "tingling", "pins and needles", "burning sensation"],
    "weakness": ["weak", "weakness", "loss of strength"],
    "stiffness_or_rom": ["stiff", "stiffness", "range of motion", "difficulty bending", "difficulty moving"],
    "swelling": ["swelling", "swollen", "inflammation"],
    "body_region": [
        "back", "lower back", "upper back", "neck", "shoulder", "shoulders", "arm", "arms",
        "elbow", "elbows", "wrist", "wrists", "hand", "hands", "finger", "fingers",
        "hip", "hips", "knee", "knees", "leg", "legs", "ankle", "ankles", "foot", "feet",
        "heel", "heels", "spine", "muscle", "muscles",
    ],
    "function_or_activity": [
        "walking", "standing", "sitting", "climbing stairs", "lifting", "bending",
        "cannot walk", "can't walk", "difficulty walking", "difficulty standing",
        "difficulty sleeping", "limited mobility",
    ],
    "temporal_or_course": [
        "for the past", "for the last", "since", "started", "began", "yesterday", "last week",
        "months ago", "years ago", "getting worse", "worsening", "improving", "comes and goes",
    ],
    "rehab_or_goal": [
        "physical therapy", "physiotherapy", "rehabilitation", "exercise", "exercises",
        "recover", "recovery", "get back to", "build strength", "improve mobility",
    ],
    "affected_side": ["left", "right", "inner", "outer", "inside", "outside", "upper", "lower", "back of", "front of", "top", "bottom"]
}

TERM_TO_CATEGORY = {
    term: category 
    for category, terms in LEXICON.items() 
    for term in terms
}
TERMS = sorted(TERM_TO_CATEGORY, key=len, reverse=True)
COMBINED_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(term) for term in TERMS) + r")(?!\w)", re.I
)


def summarize_split(path: Path) -> tuple[int, Counter, Counter, list[int], list[int]]:
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)

    found_docs: Counter = Counter()
    term_docs: Counter = Counter()
    char_lengths: list[int] = []
    word_lengths: list[int] = []
    for row in rows:
        message = row.get("patient_message") or ""
        char_lengths.append(len(message))
        word_lengths.append(len(message.split()))
        message_categories = set()
        message_terms = set()
        for match in COMBINED_PATTERN.finditer(message):
            term = match.group(1).lower()
            category = TERM_TO_CATEGORY[term]
            message_categories.add(category)
            message_terms.add((category, term))
        found_docs.update(message_categories)
        term_docs.update(message_terms)
    return len(rows), found_docs, term_docs, char_lengths, word_lengths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=ROOT / "data", type=Path, help="Parent folder containing MedDialogs/")
    args = parser.parse_args()

    for split in ("train", "validation"):
        path = args.data_root / "MedDialogs" / f"{split}.json"
        n, found_docs, term_docs, chars, words = summarize_split(path)
        print(f"[{split}] examples={n:,} patient_chars_median={statistics.median(chars):,.0f} "
              f"patient_words_median={statistics.median(words):,.0f}")
        for category in LEXICON:
            docs = found_docs[category]
            top_terms = sorted(
                ((term, count) for (group, term), count in term_docs.items() if group == category),
                key=lambda item: (-item[1], item[0]),
            )[:5]
            print(f"  {category}: {docs:,} docs ({docs / n:.1%}); frequent terms={top_terms}")


if __name__ == "__main__":
    main()

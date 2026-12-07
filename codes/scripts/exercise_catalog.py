"""Small searchable index for the MobiPhysio rehabilitation exercise classes.

This database returns movement-relevant candidates for human review; it does
not prescribe exercises or establish patient-specific safety or efficacy.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

DEFAULT_DATABASE = Path(__file__).resolve().parents[2] / "data" / "ExerciseCatalog" / "exercise_catalog.json"
def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()
def load_database(path: str | Path = DEFAULT_DATABASE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
def search_exercises(body_region: str | None = None, activity_limitation: str | None = None, problem_type: str | None = None, movement: str | None = None, database: dict | None = None) -> list[dict]:
    """Return exercise records matching every supplied filter (case-insensitive substring)."""
    db = database or load_database()
    filters = [(body_region, "body_regions"), (activity_limitation, "activity_limitation_targets"), (problem_type, "source_problem_types"), (movement, "joint_movements")]
    found=[]
    for exercise in db["exercises"]:
        ok=True
        for query, field in filters:
            if query and not any(_norm(query) in _norm(value) for value in exercise[field]):
                ok=False; break
        if ok: found.append(exercise)
    return found
def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body-region"); ap.add_argument("--activity-limitation"); ap.add_argument("--problem-type"); ap.add_argument("--movement"); ap.add_argument("--database",type=Path,default=DEFAULT_DATABASE)
    args=ap.parse_args()
    results=search_exercises(args.body_region,args.activity_limitation,args.problem_type,args.movement,load_database(args.database))
    print(json.dumps(results,indent=2,ensure_ascii=False))
if __name__ == "__main__": main()

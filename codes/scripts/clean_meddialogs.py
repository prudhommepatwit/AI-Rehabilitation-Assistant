"""Clean optional MedDialog train and validation JSON files in place."""
import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
def clean(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows: row.pop("dialogue_context", None)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, default=[ROOT/"data"/"MedDialogs"/"train.json", ROOT/"data"/"MedDialogs"/"validation.json"])
    for path in parser.parse_args().files:
        clean(path); print(f"Cleaned {path}")
if __name__ == "__main__": main()

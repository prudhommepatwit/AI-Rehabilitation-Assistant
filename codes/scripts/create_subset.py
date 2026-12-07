import argparse, json, random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a deterministic random sample from a MedDialog JSON split or project sample bundle.")
    parser.add_argument("input", type=Path, help="Source JSON file containing a list or an object with a rows list.")
    parser.add_argument("output", type=Path, help="Destination JSON file for the sample.")
    parser.add_argument("--limit", type=int, default=100, help="Number of records to sample (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or greater")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        records = payload
        wrap = lambda sample: sample
    elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        records = payload["rows"]
        wrap = lambda sample: {**payload, "rows": sample}
    else:
        parser.error("input JSON must contain a record list or an object with a rows list")
    if args.limit > len(records):
        parser.error(f"--limit ({args.limit}) exceeds input size ({len(records)})")
    sample = random.Random(args.seed).sample(records, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(wrap(sample), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(sample)} of {len(records)} records to {args.output}")

if __name__ == "__main__":
    main()

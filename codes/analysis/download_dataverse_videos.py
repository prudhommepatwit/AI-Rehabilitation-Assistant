#!/usr/bin/env python3
"""Resumably download the video files from a Harvard Dataverse dataset."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SERVER = "https://dataverse.harvard.edu"
PID = "doi:10.7910/DVN/XSI0QN"
VIDEO_EXTENSIONS = {
    ".3gp", ".asf", ".avi", ".flv", ".m2ts", ".m4v", ".mkv", ".mov",
    ".mp4", ".mpeg", ".mpg", ".mts", ".ogv", ".ts", ".webm", ".wmv",
}


def request(url: str, timeout: int = 90, headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": "DataverseDatasetDownloader/1.0", **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def dataset_files() -> list[dict]:
    query = urllib.parse.urlencode({"persistentId": PID})
    url = f"{SERVER}/api/datasets/:persistentId/versions/:latest-published/files?{query}"
    with request(url) as response:
        payload = json.load(response)
    if payload.get("status") != "OK":
        raise RuntimeError(f"Dataverse API returned {payload.get('status')}: {payload.get('message', '')}")
    files = []
    for entry in payload.get("data", []):
        df = entry.get("dataFile", {})
        name = df.get("filename") or entry.get("label")
        if not name:
            continue
        mime = (df.get("contentType") or "").lower()
        if mime.startswith("video/") or Path(name).suffix.lower() in VIDEO_EXTENSIONS:
            files.append({
                "id": df["id"],
                "name": name,
                "directory": entry.get("directoryLabel") or "",
                "size": int(df.get("filesize") or 0),
                "checksum": (df.get("checksum") or {}).get("value"),
            })
    return files


def safe_component(value: str) -> str:
    # Preserve ordinary Unicode names while removing Windows-invalid/control chars.
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip().rstrip(".")
    return value or "unnamed"


def target_path(root: Path, item: dict) -> Path:
    parts = [safe_component(p) for p in item["directory"].replace("\\", "/").split("/") if p and p != "."]
    parts.append(safe_component(item["name"]))
    path = root.joinpath(*parts).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"Unsafe path from dataset metadata: {item['name']}")
    return path


def format_storage(byte_count: int) -> str:
    return (
        f"{byte_count:,} bytes "
        f"({byte_count / 1_000_000_000:,.2f} GB; "
        f"{byte_count / (1024 ** 3):,.2f} GiB)"
    )


def download(item: dict, path: Path, retries: int, delay: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    url = f"{SERVER}/api/access/datafile/{item['id']}"
    for attempt in range(retries + 1):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with request(url, timeout=180, headers=headers) as response:
                # If the server ignored Range, restart rather than appending a full copy.
                append = offset > 0 and response.status == 206
                if offset and not append:
                    offset = 0
                mode = "ab" if append else "wb"
                with partial.open(mode) as out:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            actual = partial.stat().st_size
            if item["size"] and actual != item["size"]:
                raise IOError(f"size mismatch (expected {item['size']:,}, got {actual:,} bytes)")
            partial.replace(path)
            if delay:
                time.sleep(delay)
            return
        except Exception as exc:
            if attempt >= retries:
                raise RuntimeError(f"{item['name']}: {exc}") from exc
            wait = min(60, 2 ** attempt)
            print(f"  Retry {attempt + 1}/{retries} in {wait}s: {exc}", flush=True)
            time.sleep(wait)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=None,
                        help="Output folder (default: repository data/MobiPhysio/)")
    parser.add_argument("--list-only", action="store_true", help="List matching video files and exit")
    parser.add_argument("--total-size", action="store_true",
                        help="Print total storage needed for all listed video files and exit")
    parser.add_argument("--limit", type=int, default=0, help="Download only the first N files (useful for a trial run)")
    parser.add_argument("--exercises", nargs="+", metavar="E01", help="Restrict downloads to exercise codes such as E06 E07")
    parser.add_argument("--delay", type=float, default=0.25, help="Pause between successful downloads in seconds (default: 0.25)")
    parser.add_argument("--retries", type=int, default=5, help="Retries per file (default: 5)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent downloads (default: 1)")
    args = parser.parse_args()

    try:
        files = dataset_files()
    except Exception as exc:
        print(f"Could not read the public dataset file list: {exc}", file=sys.stderr)
        return 2

    if args.exercises:
        selected = {code.upper() for code in args.exercises}
        invalid = selected - {f"E{i:02d}" for i in range(1, 10)}
        if invalid:
            parser.error(f"Unknown exercise code(s): {', '.join(sorted(invalid))}")
        files = [f for f in files if Path(f["name"]).stem.split("_")[0].upper() in selected]
        print(f"Selected exercises: {', '.join(sorted(selected))} ({len(files):,} videos).")

    print(f"Found {len(files):,} video files in the latest published version.")
    if len(files) != 3688:
        print("Note: the dataset currently lists a different number than 3,688; the API list is used as the source of truth.")
    if args.total_size:
        total_bytes = sum(f["size"] for f in files)
        print(f"Total storage required: {format_storage(total_bytes)}")
        return 0
    if args.list_only:
        for f in files:
            print(f"{f['id']}\t{f['size']}\t{f['directory']}\\{f['name']}")
        return 0

    destination = args.destination
    if destination is None:
        destination = ROOT / "data" / "MobiPhysio"
    destination = destination.expanduser().resolve()

    if args.limit > 0:
        files = files[:args.limit]
    print(f"Destination: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    completed = skipped = failed = 0
    pending = []
    for index, item in enumerate(files, 1):
        path = target_path(destination, item)
        if path.exists() and (not item["size"] or path.stat().st_size == item["size"]):
            skipped += 1
            continue
        pending.append((index, item, path))
    print(f"{skipped:,} already complete; {len(pending):,} files remaining; workers={max(1,args.workers)}.", flush=True)
    def fetch(entry):
        index, item, path = entry
        download(item, path, args.retries, max(args.delay, 0))
        return index, item["name"]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(fetch, entry): entry for entry in pending}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                index, name = future.result()
                completed += 1
                print(f"[{n}/{len(pending)}] Downloaded: {name}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
    print(f"Finished. Downloaded {completed:,}; already complete {skipped:,}; failed {failed:,}.")
    if failed:
        print("Run the same command again to retry failures; completed files will be skipped and .part files will resume.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


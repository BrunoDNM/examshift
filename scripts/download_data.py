#!/usr/bin/env python3
"""Data acquisition helper for official INEP ENEM microdata.

The INEP site may block automated downloads or require manual acceptance of
terms. This script therefore supports three explicit paths:

1. ``--check`` inspects the local collection and prints a manifest.
2. ``--url URL`` downloads an official archive that the user has chosen.
3. ``--archive PATH`` registers an archive already downloaded manually.

No access control is bypassed. No checksum is invented: the script computes
SHA-256 locally and records it in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.manifest import (
    AGGREGATE_ONLY_YEARS,
    INDIVIDUAL_YEARS,
    OFFICIAL_PAGE,
    build_manifest,
    discover_edition,
    extract_zip_members,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {destination}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as sink:
        shutil.copyfileobj(response, sink, length=8 * 1024 * 1024)
    print(f"SHA-256: {sha256(destination)}")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="ExamShift data acquisition")
    parser.add_argument("--year", type=int, choices=sorted(INDIVIDUAL_YEARS + AGGREGATE_ONLY_YEARS))
    parser.add_argument("--url", help="Official archive URL chosen by the user")
    parser.add_argument("--archive", help="Path to a manually downloaded official ZIP")
    parser.add_argument("--extract", action="store_true", help="Extract required CSV members")
    parser.add_argument("--check", action="store_true", help="Print the local manifest")
    parser.add_argument("--no-hash", action="store_true", help="Skip SHA-256 in the manifest")
    parser.add_argument("--raw-dir", default=".")
    parser.add_argument("--manifests-dir", default="data/manifests")
    args = parser.parse_args()

    print(f"Official source page: {OFFICIAL_PAGE}")
    if args.check or not (args.url or args.archive):
        manifest = build_manifest(
            raw_dir=args.raw_dir,
            manifests_dir=args.manifests_dir,
            hash_files=not args.no_hash,
        )
        print(json.dumps(manifest, indent=2)[:8000])
        return 0

    if not args.year:
        parser.error("--year is required with --url or --archive")

    archive_path = Path(args.archive) if args.archive else Path(args.raw_dir) / f"microdados_enem_{args.year}.zip"
    if args.url:
        archive_path = download(args.url, archive_path)
    else:
        if not archive_path.exists():
            parser.error(f"archive not found: {archive_path}")
        print(f"SHA-256: {sha256(archive_path)}")

    if args.extract:
        extracted = extract_zip_members(archive_path, args.year, raw_dir=args.raw_dir)
        print("Extracted:")
        for path in extracted:
            print(f"  {path}")

    edition = discover_edition(
        args.year,
        raw_dir=args.raw_dir,
        manifests_dir=args.manifests_dir,
        hash_files=not args.no_hash,
    )
    print(json.dumps(edition.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

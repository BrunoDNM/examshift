"""Official-source manifest, local discovery, and integrity metadata.

The project never bypasses access controls and does not redistribute raw
microdata. This module records where each edition came from, whether it is
available locally, and a SHA-256 digest of the local artifact. Downloads are
opt-in: the caller must provide the official URL (or use ``--url`` in the
CLI). No checksum is invented when INEP does not publish one.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.config import PROJECT_ROOT

OFFICIAL_PAGE = (
    "https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem"
)

INDIVIDUAL_YEARS = (2018, 2020, 2021, 2022, 2023)
AGGREGATE_ONLY_YEARS = (2024, 2025)
MISSING_YEARS = (2019,)


@dataclass
class LocalEdition:
    year: int
    status: str  # available | available_aggregate_only | archive_available | missing
    format: str  # monolithic_csv | split_csv | zip
    files: List[str] = field(default_factory=list)
    sizes_bytes: Dict[str, int] = field(default_factory=dict)
    sha256: Dict[str, str] = field(default_factory=dict)
    note: str = ""
    official_page: str = OFFICIAL_PAGE


def _candidate_paths(raw_dir: Path, year: int) -> List[Path]:
    base = raw_dir / f"microdados_enem_{year}"
    if year in INDIVIDUAL_YEARS:
        return [
            base / "DADOS" / f"MICRODADOS_ENEM_{year}.csv",
            base / f"MICRODADOS_ENEM_{year}.csv",
            raw_dir / "data" / "raw" / f"MICRODADOS_ENEM_{year}.csv",
        ]
    if year in AGGREGATE_ONLY_YEARS:
        return [
            base / "DADOS" / f"PARTICIPANTES_{year}.csv",
            base / "DADOS" / f"RESULTADOS_{year}.csv",
            base / f"PARTICIPANTES_{year}.csv",
            base / f"RESULTADOS_{year}.csv",
        ]
    return []


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _cached_digest(path: Path, cache_path: Path) -> str:
    """Hash a large file once, cached by (path, size, mtime)."""
    cache: Dict[str, dict] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    key = str(path.resolve())
    stat = path.stat()
    record = cache.get(key)
    if record and record.get("size") == stat.st_size and record.get("mtime") == stat.st_mtime:
        return record["sha256"]
    digest = _sha256_file(path)
    cache[key] = {"size": stat.st_size, "mtime": stat.st_mtime, "sha256": digest}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return digest


def discover_edition(
    year: int,
    raw_dir: Path | str = ".",
    manifests_dir: Path | str = "data/manifests",
    hash_files: bool = True,
) -> LocalEdition:
    """Discover one edition and return an auditable local record."""
    raw_dir = Path(raw_dir)
    manifests_dir = Path(manifests_dir)
    candidates = _candidate_paths(raw_dir, year)

    existing = [p for p in candidates if p.exists() and p.is_file()]
    if year in INDIVIDUAL_YEARS:
        if existing:
            path = existing[0]
            digest = {}
            if hash_files:
                digest[str(path)] = _cached_digest(path, manifests_dir / "sha256_cache.json")
            return LocalEdition(
                year=year,
                status="available",
                format="monolithic_csv",
                files=[str(path)],
                sizes_bytes={str(path): path.stat().st_size},
                sha256=digest,
                note="Individual-level microdata with pre-exam and score fields.",
            )
        archive = raw_dir / f"microdados_enem_{year}.zip"
        if archive.exists():
            return LocalEdition(
                year=year,
                status="archive_available",
                format="zip",
                files=[str(archive)],
                sizes_bytes={str(archive): archive.stat().st_size},
                note="Archive found but not extracted; run scripts/download_data.py --extract.",
            )
        return LocalEdition(
            year=year,
            status="missing",
            format="none",
            note="Not found locally. Download manually from the official INEP page.",
        )

    if year in AGGREGATE_ONLY_YEARS:
        expected = [
            raw_dir / f"microdados_enem_{year}" / "DADOS" / f"PARTICIPANTES_{year}.csv",
            raw_dir / f"microdados_enem_{year}" / "DADOS" / f"RESULTADOS_{year}.csv",
        ]
        if all(p.exists() for p in expected):
            digest = {}
            sizes = {}
            for path in expected:
                sizes[str(path)] = path.stat().st_size
                if hash_files:
                    digest[str(path)] = _cached_digest(path, manifests_dir / "sha256_cache.json")
            return LocalEdition(
                year=year,
                status="available_aggregate_only",
                format="split_csv",
                files=[str(p) for p in expected],
                sizes_bytes=sizes,
                sha256=digest,
                note=(
                    "PARTICIPANTES and RESULTADOS are not linkable at the individual "
                    "level (NU_SEQUENCIAL is not NU_INSCRICAO). Aggregate use only."
                ),
            )
        archive = raw_dir / f"microdados_enem_{year}.zip"
        if archive.exists():
            return LocalEdition(
                year=year,
                status="archive_available",
                format="zip",
                files=[str(archive)],
                sizes_bytes={str(archive): archive.stat().st_size},
                note="Archive found; extract PARTICIPANTES/RESULTADOS for aggregate analysis.",
            )
        return LocalEdition(
            year=year,
            status="missing",
            format="none",
            note="Not found locally.",
        )

    return LocalEdition(
        year=year,
        status="missing",
        format="none",
        note="Edition is not part of the local collection and is documented as a gap.",
    )


def extract_zip_members(
    archive: Path | str,
    year: int,
    raw_dir: Path | str = ".",
    members: Optional[Iterable[str]] = None,
) -> List[Path]:
    """Extract only the CSV members needed for analysis from an official ZIP.

    The 2025 archive uses non-UTF-8 folder names, so members are matched by
    basename and written into a predictable local layout.
    """
    archive = Path(archive)
    raw_dir = Path(raw_dir)
    target_dir = raw_dir / f"microdados_enem_{year}" / "DADOS"
    target_dir.mkdir(parents=True, exist_ok=True)

    if members is None:
        if year in INDIVIDUAL_YEARS:
            members = [f"MICRODADOS_ENEM_{year}.csv"]
        else:
            members = [f"PARTICIPANTES_{year}.csv", f"RESULTADOS_{year}.csv"]
    wanted = set(members)
    extracted: List[Path] = []

    try:
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                basename = Path(info.filename).name
                if basename not in wanted or info.is_dir():
                    continue
                destination = target_dir / basename
                with zf.open(info) as source, destination.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=8 * 1024 * 1024)
                extracted.append(destination)
    except NotImplementedError:
        # Some official archives use a compression method that Python's
        # zipfile does not implement (e.g. Zstandard). Fall back to the
        # system `unzip`, which is widely available and only writes the
        # explicitly requested CSV members.
        import subprocess

        for basename in sorted(wanted):
            result = subprocess.run(
                ["unzip", "-o", "-j", str(archive), f"*/{basename}", "-d", str(target_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            destination = target_dir / basename
            if result.returncode != 0 or not destination.exists():
                raise RuntimeError(
                    f"Could not extract {basename} from {archive}: {result.stderr.strip()}"
                )
            extracted.append(destination)
    return extracted


def build_manifest(
    years: Optional[Iterable[int]] = None,
    raw_dir: Path | str = ".",
    manifests_dir: Path | str = "data/manifests",
    hash_files: bool = True,
) -> Dict[str, object]:
    years = list(years or (INDIVIDUAL_YEARS + AGGREGATE_ONLY_YEARS + MISSING_YEARS))
    editions = [
        discover_edition(year, raw_dir=raw_dir, manifests_dir=manifests_dir, hash_files=hash_files)
        for year in sorted(years)
    ]
    archives = []
    for archive in sorted(Path(raw_dir).glob("microdados_enem_*.zip")):
        record = {
            "path": str(archive),
            "size_bytes": archive.stat().st_size,
            "sha256": None,
        }
        if hash_files:
            record["sha256"] = _cached_digest(
                archive, Path(manifests_dir) / "sha256_cache.json"
            )
        archives.append(record)

    payload = {
        "official_page": OFFICIAL_PAGE,
        "generated_at_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "editions": [asdict(edition) for edition in editions],
        "archives": archives,
        "notes": [
            "SHA-256 hashes are of local artifacts, not official published checksums.",
            "2019 is absent from the local collection.",
            "2024 and 2025 are aggregate-only because the public files cannot be linked.",
            "2025 was available locally as a ZIP previously downloaded from the official source.",
        ],
    }
    manifests_dir = Path(manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "data_manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the ExamShift data manifest")
    parser.add_argument("--raw-dir", default=".")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--no-hash", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest(
        raw_dir=args.raw_dir,
        manifests_dir=args.manifests_dir,
        hash_files=not args.no_hash,
    )
    print(json.dumps(manifest, indent=2)[:4000])

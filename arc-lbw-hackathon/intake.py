"""Inventory an Arc data drop without changing its files."""
import argparse
import csv
import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory(source, output):
    source = source.resolve(strict=True)
    output = output.resolve()
    if not source.is_dir():
        raise ValueError("Supply the directory containing the raw Arc delivery")
    if output.is_relative_to(source):
        raise ValueError("Inventory output must be outside the raw directory")
    files = sorted(path for path in source.rglob("*") if path.is_file())
    rows, schemas = [], []
    for path in files:
        relative = path.relative_to(source).as_posix()
        if not path.resolve().is_relative_to(source):
            raise ValueError(f"Raw path points outside the data directory: {relative}")
        before = path.stat()
        digest = file_hash(path)
        if path.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
            try:
                wal = path.with_name(path.name + "-wal")
                journal = path.with_name(path.name + "-journal")
                if any(sidecar.is_file() and sidecar.stat().st_size for sidecar in (wal, journal)):
                    raise sqlite3.DatabaseError("journal present; request a consistent SQLite export")
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                    db.execute("PRAGMA query_only = ON")
                    for kind, name, definition in db.execute(
                        "SELECT type, name, sql FROM sqlite_schema "
                        "WHERE type IN ('table', 'view') AND sql IS NOT NULL ORDER BY type, name"
                    ):
                        schemas.extend((f"### {relative} / {kind} {name}", "", "```sql",
                                        definition, "```", ""))
            except sqlite3.DatabaseError as error:
                schemas.extend((f"### {relative}", "", f"Schema unavailable ({error}).", ""))
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source changed during inventory: {relative}")
        rows.append({"relative_path": relative, "extension": path.suffix.lower(),
                     "size_bytes": before.st_size,
                     "modified_utc": datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
                     "sha256": digest})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "file_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ("relative_path", "extension", "size_bytes",
                                       "modified_utc", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    report = ["# Arc data inventory", "", f"Source directory: `{source}`", "",
              f"Files inventoried: {len(rows)}. See [the manifest](file_manifest.csv).", "",
              "Confirm delivery joins, field meanings, units, sensor placement and clock sources",
              "with Arc. File extensions and schema names alone do not establish these.", "",
              "## SQLite schemas", "", *(schemas or ["No SQLite schema was identified.", ""])]
    (output / "data_inventory.md").write_text("\n".join(report), encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Inventoried {inventory(args.source, args.output)} files")

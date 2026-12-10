"""Package trained checkpoints and essential run metadata for Colab download."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


def create_checkpoint_archive(run_dir: str | Path, output_path: str | Path | None = None) -> Path:
    """Zip model checkpoints and compact provenance files from one run tree.

    Large prediction arrays and cached preprocessing arrays are intentionally
    excluded. Keep the run directory on mounted Google Drive during training;
    this archive is a portable copy for download or transfer.
    """
    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {root}")

    members = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".pt", ".pth"}:
            members.append(path)
        elif path.name in {"run_config.json", "metrics.json", "training_history.npz"}:
            members.append(path)
        elif path.name.endswith(".log"):
            members.append(path)
    if not members:
        raise FileNotFoundError(f"No checkpoints or run metadata found under {root}")

    archive = Path(output_path).expanduser().resolve() if output_path else root.parent / f"{root.name}_checkpoints.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive == root or root in archive.parents:
        raise ValueError("Write the ZIP outside the run directory to avoid archiving it recursively.")

    temporary = archive.with_suffix(archive.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(set(members)):
                bundle.write(path, arcname=path.relative_to(root).as_posix())
        os.replace(temporary, archive)
    finally:
        if temporary.exists():
            temporary.unlink()
    return archive


def download_in_colab(archive_path: str | Path) -> None:
    """Trigger a browser download when called from a Google Colab notebook."""
    try:
        from google.colab import files
    except ImportError as exc:
        raise RuntimeError("download_in_colab() must be called inside a Google Colab notebook.") from exc
    files.download(str(Path(archive_path).resolve()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Run root containing checkpoints and run_config.json files.")
    parser.add_argument("--output", default=None, help="Optional ZIP path (default: sibling of --run-dir).")
    parser.add_argument("--download", action="store_true", help="Start a Google Colab browser download after creating the ZIP.")
    args = parser.parse_args()
    archive = create_checkpoint_archive(args.run_dir, args.output)
    print(f"Checkpoint bundle created: {archive}")
    if args.download:
        download_in_colab(archive)


if __name__ == "__main__":
    main()


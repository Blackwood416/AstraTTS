#!/usr/bin/env python3
"""Generate and pack deterministic V5 parity fixture archives for CI (`ci-models-v1`).

Runs ``tools/v5_make_fixture.py`` and ``tools/v5_make_stream_fixture.py`` against a
local V5 ONNX model directory (containing ``v5_encp.onnx``, ``cfm_step.onnx``,
``vocoder_48k.onnx`` matching the ``ci-models-v1`` ``v5opt`` safetensors weights)
and packs deterministic ``.tar.gz`` archives ready for uploading to the
``ci-models-v1`` GitHub Release:

  * ``v5opt__v5_fixture.tar.gz``        -> extracted to ``test_models/v5_fixture``
  * ``v5opt__v5_stream_fixture.tar.gz`` -> extracted to ``test_models/v5_stream_fixture``

Usage::

    python3 tools/pack_v5_ci_fixtures.py --models resources/models_v2/v5turbo --out dist/ci-fixtures
    gh release upload ci-models-v1 \\
        dist/ci-fixtures/v5opt__v5_fixture.tar.gz \\
        dist/ci-fixtures/v5opt__v5_stream_fixture.tar.gz --clobber
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_deterministic_tar_gz(source_dir: Path, archive_path: Path) -> Path:
    """Pack ``source_dir`` contents into a reproducible gzip-compressed tar archive."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"no files found in fixture directory: {source_dir}")

    with archive_path.open("wb") as raw_out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar:
                for file_path in files:
                    rel = file_path.relative_to(source_dir).as_posix()
                    info = tar.gettarinfo(str(file_path), arcname=rel)
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mtime = 0
                    info.mode = 0o644
                    with file_path.open("rb") as fh:
                        tar.addfile(info, fh)
    return archive_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        type=Path,
        required=True,
        help="V5 model directory containing v5_encp.onnx, cfm_step.onnx, and vocoder_48k.onnx",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dist/ci-fixtures"),
        help="destination directory for v5opt__v5_fixture.tar.gz and v5opt__v5_stream_fixture.tar.gz",
    )
    parser.add_argument(
        "--prefix",
        default="v5opt",
        help="release asset filename prefix (default: v5opt)",
    )
    args = parser.parse_args(argv)

    models_dir = args.models.resolve()
    for required in ("v5_encp.onnx", "cfm_step.onnx", "vocoder_48k.onnx"):
        if not (models_dir / required).is_file():
            raise FileNotFoundError(f"missing required ONNX subgraph for fixture generation: {models_dir / required}")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="astratts_v5_fixtures_") as tmp:
        tmp_path = Path(tmp)
        pipeline_dir = tmp_path / "v5_fixture"
        stream_dir = tmp_path / "v5_stream_fixture"

        subprocess.run(
            [sys.executable, str(TOOLS_DIR / "v5_make_fixture.py"),
             "--models", str(models_dir), "--out", str(pipeline_dir)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(TOOLS_DIR / "v5_make_stream_fixture.py"),
             "--models", str(models_dir), "--out", str(stream_dir)],
            check=True,
        )

        pipeline_archive = pack_deterministic_tar_gz(pipeline_dir, out_dir / f"{args.prefix}__v5_fixture.tar.gz")
        stream_archive = pack_deterministic_tar_gz(stream_dir, out_dir / f"{args.prefix}__v5_stream_fixture.tar.gz")

    for archive in (pipeline_archive, stream_archive):
        print(f"packed {archive} ({archive.stat().st_size:,} bytes, sha256={_sha256(archive)})")
    print(
        "\nUpload to ci-models-v1:\n"
        f"  gh release upload ci-models-v1 {pipeline_archive} {stream_archive} --clobber"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

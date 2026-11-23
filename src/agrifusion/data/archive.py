"""Read the Dryad maize archive listing and parse plot-image paths without extracting images."""

from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

# <root>/<Modality>/<Location>/TP<n>/<Location>-TP<n>-<experiment>_<range>_<row>.<ext>
PLOT_IMAGE_RE = re.compile(
    r"^(?P<location>[^-/]+)-TP(?P<timepoint>\d+)-(?P<experiment>[^_/]+)"
    r"_(?P<range>\d+)_(?P<row>\d+)\.(?P<ext>png|tif|tiff)$",
    re.IGNORECASE,
)
MODALITY_DIRS = {"UAV": "uav", "Satellite": "pleiades"}


@dataclass
class ArchiveMember:
    path: str
    size_bytes: int
    is_dir: bool
    extension: str
    top_dir: str | None
    modality: str | None = None
    location: str | None = None
    timepoint: int | None = None
    experiment: str | None = None
    range: int | None = None
    row: int | None = None
    is_plot_image: bool = False
    parse_issue: str | None = None


def parse_member(path: str, size_bytes: int = 0) -> ArchiveMember:
    """Classify one archive path. Plot images get location/TP/range/row; others are tagged only."""
    p = PurePosixPath(path)
    is_dir = path.endswith("/")
    parts = p.parts
    # parts[0] is the archive root folder (DataPublication_final)
    top = parts[1] if len(parts) > 1 else None
    m = ArchiveMember(
        path=path,
        size_bytes=size_bytes,
        is_dir=is_dir,
        extension="" if is_dir else p.suffix.lower().lstrip("."),
        top_dir=top,
    )
    if is_dir or top not in MODALITY_DIRS:
        return m

    m.modality = MODALITY_DIRS[top]
    if len(parts) > 2:
        m.location = parts[2]
    if m.location == "FieldLevelImages" or len(parts) != 5:
        return m  # field-level or unexpected depth: not a plot image

    folder_tp = parts[3]
    match = PLOT_IMAGE_RE.match(p.name)
    if not match:
        m.parse_issue = "filename_does_not_match_pattern"
        return m

    g = match.groupdict()
    m.timepoint = int(g["timepoint"])
    m.experiment = g["experiment"]
    m.range = int(g["range"])
    m.row = int(g["row"])
    m.is_plot_image = True

    issues = []
    if g["location"] != m.location:
        issues.append("location_mismatch_with_folder")
    if folder_tp.upper() != f"TP{m.timepoint}":
        issues.append("timepoint_mismatch_with_folder")
    m.parse_issue = ";".join(issues) or None
    return m


def list_archive(archive: Path) -> list[ArchiveMember]:
    with zipfile.ZipFile(archive) as z:
        return [parse_member(i.filename, i.file_size) for i in z.infolist()]


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def members_to_records(members: list[ArchiveMember]) -> list[dict]:
    return [asdict(m) for m in members]

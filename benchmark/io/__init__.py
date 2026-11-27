"""Shared recording, JSON and video I/O."""

from contextlib import contextmanager
import hashlib
import json
from numbers import Integral
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile, TemporaryDirectory


def file_sha256(path):
    """Compute the SHA-256 of a file with bounded memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def staged_file(path: Path, *, suffix: str, prefix=None, mode="w+b", encoding=None):
    """Write a sibling temporary file and atomically replace the destination."""
    file = NamedTemporaryFile(mode=mode, encoding=encoding, dir=path.parent,
                              prefix=prefix, suffix=suffix, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            yield file
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@contextmanager
def staged_directory(path, *, allow_empty=False, create_root=True):
    """Publish a complete directory. Some writers, including LeRobot, create the staging root themselves."""
    path = Path(path)

    def check_destination():
        if path.is_symlink() or (path.exists() and (not allow_empty or not path.is_dir() or any(path.iterdir()))):
            raise FileExistsError(path)

    check_destination()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as temporary:
        staged = Path(temporary) / "output"
        if create_root:
            staged.mkdir()
        yield staged
        check_destination()
        staged.rename(path)


@contextmanager
def open_recording(path):
    """Open one demo and its recorded environment metadata for reading."""
    import h5py
    import hdf5plugin  # noqa: F401 -- register compression filters before reading samples.

    with h5py.File(path, "r") as recording:
        data = recording["data"]
        yield data["demo_0"], json.loads(data.attrs["env_args"])


def supervision_start_frame(demo, path):
    """Return the first frame to train on in a full-length replay recording."""
    start = demo.attrs.get("supervision_start_frame", 0)
    if isinstance(start, bool) or not isinstance(start, Integral) or not 0 <= start < len(demo["actions"]):
        raise ValueError(f"Invalid supervision_start_frame {start!r} in {path}")
    return int(start)


def write_json(path: Path, value: dict, *, skip_unchanged: bool = False) -> None:
    """Replace complete JSON atomically, using a private temporary file per writer."""
    contents = json.dumps(value, indent=2) + "\n"
    if skip_unchanged:
        encoded = contents.encode("utf-8")
        try:
            previous = path.lstat()
            if (S_ISREG(previous.st_mode) and previous.st_size == len(encoded)
                    and path.read_bytes() == encoded):
                return
        except (FileNotFoundError, PermissionError):
            pass  # A missing or unreadable snapshot can still be replaced.
    path.parent.mkdir(parents=True, exist_ok=True)
    with staged_file(path, suffix=".tmp", prefix=f".{path.name}-",
                     mode="w", encoding="utf-8") as temporary:
        temporary.write(contents)

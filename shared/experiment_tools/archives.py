"""Extract only ordinary relative ZIP entries, including nested dataset archives."""
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def relative(name):
    p = PurePosixPath(name)
    if (not name or not p.parts or p.is_absolute() or '..' in p.parts or '\\' in name
            or ':' in name or p.as_posix() != name):
        raise ValueError(f'Недопустимый путь в ZIP: {name}')
    return p


def unpack(source, destination):
    destination = Path(destination)
    with zipfile.ZipFile(source) as archive:
        seen = set()
        for entry in archive.infolist():
            name = entry.filename.rstrip('/') if entry.is_dir() else entry.filename
            p = relative(name)
            if name in seen or entry.flag_bits & 1 or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f'Недопустимая запись ZIP: {name}')
            seen.add(name)
            target = destination / p
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
    return destination

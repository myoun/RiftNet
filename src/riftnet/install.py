"""Locate and identify a local Steam installation."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re


APP_ID = "4366330"
GAME_NAME = "Rift Wizard 3"
ENGINE_FILES = ("Game.py", "Level.py", "LevelGen.py", "Spells.py")


@dataclass(frozen=True)
class Installation:
    path: Path
    build_id: str | None
    fingerprint: str


def identify(path: Path) -> Installation:
    path = path.expanduser().resolve()
    missing = [name for name in ENGINE_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path} is missing engine files: {', '.join(missing)}")

    build_id = None
    manifest = path.parent.parent / f"appmanifest_{APP_ID}.acf"
    if manifest.is_file():
        data = manifest.read_text(encoding="utf-8-sig")
        directory = re.search(r'"installdir"\s+"([^\"]+)"', data)
        build = re.search(r'"buildid"\s+"(\d+)"', data)
        if directory and directory[1].casefold() == path.name.casefold() and build:
            build_id = build[1]

    digest = hashlib.sha256()
    for source in sorted(path.glob("*.py")):
        digest.update(source.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return Installation(path, build_id, digest.hexdigest())


def steam_roots() -> list[Path]:
    if os.name == "nt":
        import winreg

        roots = [Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam"]
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                roots.insert(0, Path(winreg.QueryValueEx(key, "SteamPath")[0]))
        except OSError:
            pass
        return roots
    return [Path.home() / ".steam/steam", Path.home() / ".local/share/Steam",
            Path.home() / "Library/Application Support/Steam"]


def discover(game_dir: str | Path | None = None) -> Installation:
    explicit = game_dir if game_dir is not None else os.environ.get("RIFTNET_GAME_DIR")
    if explicit:
        return identify(Path(explicit))

    for root in steam_roots():
        libraries = [root]
        config = root / "steamapps" / "libraryfolders.vdf"
        if config.is_file():
            paths = re.findall(r'"path"\s+"((?:[^"\\]|\\.)*)"', config.read_text(encoding="utf-8-sig"))
            libraries.extend(Path(path.replace("\\\\", "\\")) for path in paths)
        for library in libraries:
            candidate = library / "steamapps" / "common" / GAME_NAME
            if all((candidate / name).is_file() for name in ENGINE_FILES):
                return identify(candidate)
    raise FileNotFoundError("Rift Wizard 3 engine not found. Set RIFTNET_GAME_DIR or pass --game-dir.")

"""Load the bundled game mod through Rift Wizard's normal module loader."""

from importlib.util import find_spec
from pathlib import Path
import sys


def load_seed_mode(view_module=None):
    name = "mods.SeedMode.SeedMode"
    if name not in sys.modules:
        import ModHandler

        root = Path(__file__).resolve().parents[2] / "mods" / "SeedMode"
        if not root.is_dir():
            package = find_spec("SeedMode")
            if package is not None and package.origin is not None:
                root = Path(package.origin).parent
        entry = root / "SeedMode.py"
        if not entry.is_file():
            raise FileNotFoundError(f"Seed Mode mod is missing: {entry}")
        ModHandler.load_mod({"mod_name": "SeedMode", "root": str(root), "entry_path": str(entry)})
    mod = sys.modules[name]
    if view_module is not None:
        mod.install_view(view_module)
    return mod

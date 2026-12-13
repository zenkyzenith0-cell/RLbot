"""One-command RLBot launcher with Python 3.12+ imp compatibility shim."""

import importlib.util
import os
import sys
import types

if "imp" not in sys.modules:
    _imp = types.ModuleType("imp")
    _imp.find_module = lambda name: (None, None, None) if importlib.util.find_spec(name) else None
    _imp.load_source = lambda name, path: importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(name, path)
    )
    sys.modules["imp"] = _imp

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from rlbot.runner import main

if __name__ == "__main__":
    main()

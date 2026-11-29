"""Load a user's simulator or controller from "path/to/file.py:ClassName"."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def load_class(spec: str, base: type) -> type:
    path_text, _, class_name = spec.rpartition(":")
    path = Path(path_text)
    if not path_text or not path.is_file():
        raise ValueError(f"plugin {spec!r}: expected path/to/file.py:ClassName")
    module_spec = importlib.util.spec_from_file_location(f"evsim2real_plugin_{path.stem}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)  # runs the file: only load plugins you trust
    cls = getattr(module, class_name, None)
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise ValueError(f"plugin {spec!r}: {class_name} must be a subclass of {base.__name__}")
    return cls

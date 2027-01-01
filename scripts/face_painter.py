"""Open the offline face painter on the shared studio service."""
from pathlib import Path
import sys

if __name__ == "__main__":
    _scripts = Path(__file__).resolve().parent
    _src = _scripts.parent / "src"
    for p in (_src, _scripts):
        s = str(p)
        if p.is_dir() and (not sys.path or sys.path[0] != s):
            sys.path.insert(0, s)

if __package__:
    from .web_app import main
else:
    from web_app import main

if __name__ == "__main__":
    main("/face-painter")

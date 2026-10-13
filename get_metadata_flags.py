"""
get_metadata_flags.py
======================
PaddleX checks whether optional-dependency packages (shapely, pyclipper,
scikit-learn, lxml, etc.) are installed by reading each package's metadata
(.dist-info), not by importing it. PyInstaller's --collect-all bundles the
package's code but not that metadata by default, so a frozen exe can crash
at runtime with "DependencyError: ... requires additional dependencies"
even though everything is actually installed and working.

This script (following PaddleX's own packaging guide) finds the overlap
between what's installed in the current venv and what paddlex's dependency
checker looks for, and prints the matching `--copy-metadata X` flags so
build_exe.bat can pass them straight to PyInstaller.
"""

import importlib.metadata

try:
    import paddlex
except ImportError:
    print("")
    raise SystemExit(0)

user_deps = {
    dist.metadata["Name"]
    for dist in importlib.metadata.distributions()
    if dist.metadata.get("Name")
}
deps_all = set(paddlex.utils.deps.BASE_DEP_SPECS.keys())
deps_need = sorted(user_deps & deps_all)

# Also always copy metadata for the core packages themselves - cheap
# insurance against the same issue showing up for them.
for extra in ("paddlepaddle", "paddlex", "paddleocr"):
    if extra in user_deps and extra not in deps_need:
        deps_need.append(extra)

print(" ".join(f"--copy-metadata {d}" for d in deps_need))

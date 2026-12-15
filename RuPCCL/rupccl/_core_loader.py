"""Load the installed or locally built native extension."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_native_module():
    package_directory = Path(__file__).resolve().parent
    project_directory = package_directory.parent
    installed_candidates = (
        package_directory / "_core.abi3.so",
        package_directory / "_core.so",
    )
    local_build_candidates = (
        project_directory
        / "rupccl_rs"
        / "target"
        / "release"
        / "librupccl_core.so",
        project_directory
        / "rupccl_rs"
        / "target"
        / "debug"
        / "librupccl_core.so",
    )
    # A source checkout can retain an older in-package extension after its
    # Rust core has been rebuilt. Prefer local build output only when it is
    # newer; installed wheels normally have no target tree and keep using the
    # packaged extension.
    newest_installed_mtime = max(
        (path.stat().st_mtime_ns for path in installed_candidates if path.is_file()),
        default=-1,
    )
    fresh_local_builds = tuple(
        path
        for path in local_build_candidates
        if path.is_file() and path.stat().st_mtime_ns > newest_installed_mtime
    )
    candidates = (
        (*fresh_local_builds, *installed_candidates)
        if fresh_local_builds
        else (*installed_candidates, *local_build_candidates)
    )

    failures: list[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        specification = importlib.util.spec_from_file_location(
            "rupccl._core",
            path,
        )
        if specification is None or specification.loader is None:
            continue
        try:
            module = importlib.util.module_from_spec(specification)
            specification.loader.exec_module(module)
            return module
        except (ImportError, OSError) as error:
            failures.append(f"{path.name}: {error}")

    detail = f" ({'; '.join(failures)})" if failures else ""
    raise ImportError(
        "RuPCCL's native extension is unavailable. Install the project with "
        "`python -m pip install .` before importing it."
        f"{detail}"
    )


_native = _load_native_module()
RustCircuitCore = _native.RustCircuitCore
RustVTree = _native.RustVTree

__all__ = ["RustCircuitCore", "RustVTree"]

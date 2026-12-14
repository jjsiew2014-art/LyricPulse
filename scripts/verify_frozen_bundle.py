"""Check a frozen Windows bundle with no development Python/PATH assumptions.

The application is invoked ONLY in its offline/offscreen self-test mode.
Also audit app-local MSVC/OpenMP runtime DLLs: System32 on the developer PC must
not silently mask missing redistributable runtime files in the shipped folder.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def audit_crt(root: Path) -> dict:
    import pefile
    names = {p.name.casefold() for p in root.rglob("*") if p.is_file()}
    missing = {}
    for path in root.rglob("*"):
        if path.suffix.casefold() not in (".dll", ".pyd", ".exe"):
            continue
        try:
            pe = pefile.PE(str(path), fast_load=True)
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
            for dependency in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
                name = dependency.dll.decode("ascii").casefold()
                if name.startswith(("vcruntime", "msvcp", "vcomp", "concrt")) and name not in names:
                    missing.setdefault(name, []).append(path.relative_to(root).as_posix())
            pe.close()
        except pefile.PEFormatError:
            continue
    return {"ok": not missing, "missing_app_local_crt": missing}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle.resolve()
    report_path = args.report.resolve()
    executable = root / "LyricPulse.exe"
    if not executable.is_file():
        raise FileNotFoundError(executable)
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(name, None)
    system = Path(env.get("SystemRoot", "C:/Windows"))
    env["PATH"] = os.pathsep.join((str(system / "System32"), str(system)))
    env["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run([str(executable), "--self-test", "--self-test-report", str(report_path)],
                            cwd=report_path.parent, env=env, capture_output=True, timeout=180,
                            creationflags=0x08000000 if os.name == "nt" else 0)
    if not report_path.is_file():
        raise RuntimeError(f"Frozen self-test did not create its report (exit {result.returncode})")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["process_exit_code"] = result.returncode
    report["environment"] = "No venv, PYTHONHOME or PYTHONPATH; PATH contains only Windows system directories; cwd is outside source root"
    report["app_local_crt"] = audit_crt(root)
    report["ok"] = bool(report["ok"] and result.returncode == 0 and report["app_local_crt"]["ok"])
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "checks": [(item["name"], item["ok"]) for item in report["checks"]],
                      "app_local_crt": report["app_local_crt"]}, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

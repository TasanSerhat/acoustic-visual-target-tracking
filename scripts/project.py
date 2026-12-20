#!/usr/bin/env python3
"""Common local operations (Technical Design v1.4.3). Run `python3 scripts/project.py --help`.

Uses the active virtual environment, otherwise the project's .venv. --python
selects a separate environment (e.g. CPU CI). Never installs or deletes anything.
All relative input/output paths are relative to the repository root.
"""

import argparse
from datetime import datetime, timezone
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "main": "src.main",
    "vision": "src.vision",
    "audio": "src.audio.validate",
    "control": "src.integration.simulate",
    "experiments": "src.experiments.simulate",
    "inspect": "src.experiments.inspect",
    "ui": "src.ui.replay",
}


def execute(arguments, **kwargs):
    print("+", " ".join(map(str, arguments)), flush=True)
    subprocess.run(list(map(str, arguments)), cwd=ROOT, check=True, **kwargs)


def python(*arguments):
    execute([sys.executable, *arguments])


def preflight(*, vision=False, cpu_only=False, display=False):
    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"Python 3.12 required; selected {sys.executable}: {sys.version.split()[0]}")
    print(f"Repository: {ROOT}\nPython: {sys.executable}\nVersion: {sys.version.split()[0]}")
    packages = {"numpy": "numpy", "scipy": "scipy", "opencv-python": "cv2", "PyYAML": "yaml", "torch": "torch"}
    if vision:
        packages.update({"ultralytics": "ultralytics", "torchvision": "torchvision"})
    pins = dict(re.findall(r"^([\w-]+)==([^\s]+)$", (ROOT / "requirements.txt").read_text(), re.M))
    for package, module in packages.items():
        installed = version(package)
        importlib.import_module(module)
        print(f"{package}: {installed}")
        if package in pins and installed != pins[package]:
            raise ValueError(f"{package} differs from project pin {pins[package]}; use the intended environment")
    import torch
    print(f"PyTorch CUDA build: {torch.version.cuda}; CUDA visible to this process: {torch.cuda.is_available()}")
    if cpu_only and torch.version.cuda is not None:
        raise ValueError("CI requires CPU-only PyTorch. Select a separate CPU environment with --python; preserve the CUDA environment.")
    if vision:
        from src.vision.config import load_config
        config = load_config()
        if not config.model.is_file():
            raise FileNotFoundError(f"Local model is missing: {config.model}; obtain it during setup, no download attempted")
    python("-m", "pip", "check")
    if display:
        from src.ui.display import ensure_display
        ensure_display()
    print(f"Preflight OK (v1.4.3). No physical devices were opened. Desktop display checked: {display}.")


def test():
    os.environ["VISION_SMOKE"] = "0"
    python("-m", "unittest", "discover", "-s", "tests", "-v")


def documentation_links():
    """Check local Markdown files and heading anchors, without contacting websites."""
    errors = []
    files = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").rglob("*.md")),
    ]
    for source in files:
        contents = source.read_text()
        for destination in re.findall(r"\]\(([^)]+)\)", contents):
            destination = destination.strip("<>")
            if re.match(r"[a-z]+:", destination):
                continue
            name, _, anchor = unquote(destination).partition("#")
            target = source.parent / name if name else source
            if not target.exists():
                errors.append(f"{source.relative_to(ROOT)}: missing {destination}")
            elif anchor and target.suffix == ".md":
                headings = re.findall(r"^#+\s+(.+)$", target.read_text(), re.M)
                anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
                if anchor not in anchors:
                    errors.append(f"{source.relative_to(ROOT)}: missing anchor {destination}")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Local documentation links and anchors OK ({len(files)} files); external URLs not probed.")


def latest(kind):
    candidates = []
    kinds = ("vision", "audio", "control", "experiments", "readiness") if kind == "all" else (kind,)
    for area in kinds:
        names = ("run.json",) if area == "experiments" else ("readiness.json",) if area == "readiness" else ("summary.json",)
        for name in names:
            candidates.extend((ROOT / "runs" / area).rglob(name))
    if not candidates:
        raise FileNotFoundError(f"No {kind} run metadata under runs/; run the corresponding command first")
    result = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    print(result.parent)
    print(f"Metadata: {result}")
    return result.parent


def readiness(args):
    output = args.output or ROOT / "runs/readiness" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output.mkdir(parents=True, exist_ok=False)
    output = output.resolve()
    report = {
        "label": "PRE-HARDWARE SOFTWARE CHECK (v1.4.3); synthetic results are not physical performance",
        "python": sys.executable, "status": "running", "checks": [], "limitations": [],
    }
    report_path = output / "readiness.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    def check(name, arguments):
        log = output / f"{name}.log"
        command = [sys.executable, *map(str, arguments)]
        print(f"{name}: running (log: {log})", flush=True)
        with log.open("x") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        report["checks"].append({"name": name, "command": command, "exit_code": result.returncode, "log": str(log)})
        save()
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {log}")
        print(f"{name}: PASS", flush=True)

    save()
    try:
        check("preflight", [__file__, "preflight"])
        check("tests", [__file__, "test"])
        check("docs", [__file__, "docs"])
        check("dry-run", ["-m", "src.main", "--config", "configs/system.yaml", "--dry-run"])
        check("audio", ["-m", MODULES["audio"], "--output", output / "audio"])
        check("control", ["-m", MODULES["control"], "--output", output / "control"])
        frozen = output / "frozen.json"
        check("experiments", ["-m", MODULES["experiments"], "--output", output / "experiments",
                              "--freeze", frozen, "--selection-note", "Synthetic v1.4.3 A/B mechanics only"])
        check("timeouts", ["-m", MODULES["experiments"], "--scenario", "no_target", "--acquisition-timeout", "2",
                           "--output", output / "timeouts"])
        check("frozen-replay", ["-m", MODULES["experiments"], "--phase", "evaluation", "--frozen", frozen,
                                "--output", output / "frozen-replay"])
        for name in ("experiments", "timeouts", "frozen-replay"):
            check(f"inspect-{name}", ["-m", MODULES["inspect"], output / name])
        check("analyze-ab", [str(ROOT / "scripts/analyze_ab.py"), output / "experiments/trials.csv",
                             "--output", output / "ab_analysis.json"])
        check("ui-render", ["-m", MODULES["ui"], output / "experiments", "--render", output / "replay.png"])
        if args.vision_source:
            check("vision", ["-m", MODULES["vision"], "--source", args.vision_source,
                             "--device", args.device, "--output", output / "vision"])
        else:
            report["limitations"].append("Real YOLO inference not run; supply --vision-source with local model/media")
        if args.ci_python:
            check("cpu-ci", [__file__, "--python", args.ci_python, "ci"])
        else:
            report["limitations"].append("Strict CPU CI not run; supply --ci-python for a separate CPU-only environment")
        execute(["git", "diff", "--check"])
        report["status"] = "passed_with_limitations" if report["limitations"] else "passed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()
        print(f"Readiness report: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, help="Explicit interpreter; otherwise active venv, then .venv")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("preflight", help="Check Python, imports, pins and dependency compatibility")
    p.add_argument("--vision", action="store_true", help="Also check inference stack and configured local weights")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--display", action="store_true", help="Probe optional OpenCV desktop support safely")
    for name, help_text in (
        ("test", "All hardware-independent tests"),
        ("ci", "Strict CPU CI environment plus tests, docs and diff check"),
        ("docs", "Check local documentation links"),
    ):
        commands.add_parser(name, help=help_text)
    for name, module in MODULES.items():
        p = commands.add_parser(name, help=f"Forward arguments to {module}", add_help=False)
        p.add_argument("arguments", nargs=argparse.REMAINDER)
    p = commands.add_parser("analyze-ab", help="Run scripts/analyze_ab.py on a trials.csv or run directory", add_help=False)
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    p = commands.add_parser("smoke", help="Opt-in real person inference; local fixtures required")
    p.add_argument("--device", default="cpu")
    p = commands.add_parser("latest", help="Find most recently updated run metadata; never hides failed runs")
    p.add_argument("--kind", choices=["all", "vision", "audio", "control", "experiments", "readiness"], default="all")
    p = commands.add_parser("readiness", help="Tests + v1.4.3 M2/M3/M4 A/B + analysis + freeze/replay + UI render")
    p.add_argument("--output", type=Path)
    p.add_argument("--vision-source", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--ci-python", type=Path)
    args, extra = parser.parse_known_args()
    try:
        default_venv = ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
        selected = args.python or (Path(sys.executable) if sys.prefix != sys.base_prefix else default_venv)
        selected = selected.expanduser()
        selected = (selected if selected.is_absolute() else ROOT / selected).absolute()
        if not selected.is_file():
            raise FileNotFoundError(f"Python environment is missing: {selected}; see docs/handbook.md")
        if str(selected) != os.path.abspath(sys.executable):
            if os.name == "nt":
                return subprocess.run([str(selected), __file__, *sys.argv[1:]], cwd=ROOT).returncode
            os.execv(str(selected), [str(selected), __file__, *sys.argv[1:]])
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT))
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        if args.command in MODULES:
            tail = sys.argv[sys.argv.index(args.command) + 1:]
            python("-m", MODULES[args.command], *tail)
        elif args.command == "analyze-ab":
            tail = sys.argv[sys.argv.index(args.command) + 1:]
            python(str(ROOT / "scripts/analyze_ab.py"), *tail)
        elif extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        elif args.command == "preflight":
            preflight(vision=args.vision, cpu_only=args.cpu_only, display=args.display)
        elif args.command == "test":
            test()
        elif args.command == "ci":
            preflight(cpu_only=True)
            test()
            documentation_links()
            execute(["git", "diff", "--check"])
        elif args.command == "docs":
            documentation_links()
        elif args.command == "smoke":
            preflight(vision=True)
            if not (ROOT / "data/test.jpg").is_file():
                raise FileNotFoundError("Smoke requires data/test.jpg containing a detectable person")
            os.environ.update(VISION_SMOKE="1", VISION_DEVICE=args.device)
            python("-m", "unittest", "discover", "-s", "tests", "-p", "test_inference_smoke.py", "-v")
        elif args.command == "latest":
            latest(args.kind)
        elif args.command == "readiness":
            readiness(args)
        return 0
    except subprocess.CalledProcessError as error:
        print(f"Command failed with exit status {error.returncode}", file=sys.stderr)
        return error.returncode if error.returncode > 0 else 1
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

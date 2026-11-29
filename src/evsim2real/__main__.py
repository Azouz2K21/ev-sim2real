"""Command line:

    python -m evsim2real fetch                      download the public logs
    python -m evsim2real check  -c configs/leaf.yaml   pre-flight gate only
    python -m evsim2real run    -c configs/leaf.yaml   the whole pipeline
    python -m evsim2real run    -c configs/demo.yaml   the same on synthetic data, no download
    python -m evsim2real update -c configs/demo_update.yaml
                                                     adjust the last version with new logs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evsim2real", description="Check, tune and verify an EV simulator.")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download the public vehicle logs")
    fetch.add_argument("--data-dir", default="data")
    for name, text in (("check", "run the pre-flight checks only"), ("run", "run the whole pipeline")):
        command = commands.add_parser(name, help=text)
        command.add_argument("-c", "--config", default="configs/leaf.yaml")
        command.add_argument("-o", "--out", help="output folder (default runs/<timestamp>)")
        command.add_argument("--simulator", help="your simulator: path/to/file.py:ClassName")
        command.add_argument("--controller", help="your controller: path/to/file.py:ClassName")
        command.add_argument("--quick", action="store_true", help="smaller searches, for a fast look")
        command.add_argument("--force", action="store_true", help="continue past failed checks")
    refresh = commands.add_parser("update", help="adjust the latest promoted parameters with new logs")
    refresh.add_argument("-c", "--config", required=True, help="config whose dataset holds only new logs")
    refresh.add_argument("--registry", help="default: runs/<registry named in the config>")
    refresh.add_argument("--simulator", help="your simulator: path/to/file.py:ClassName")
    args = parser.parse_args(argv)

    if args.command == "fetch":
        from .data import fetch as source

        source.fetch_eved(args.data_dir)
        source.fetch_tum(args.data_dir)
        return 0

    from .pipeline import Pipeline, PreflightFailed

    if args.command == "update":
        from .continuous import update

        pipeline = Pipeline(args.config, out_dir="runs/update", simulator=args.simulator)
        registry = args.registry or pipeline.root / "runs" / pipeline.config.get("registry", "registry.jsonl")
        try:
            entry = update(pipeline, registry)
        except ValueError as error:
            print(f"STOPPED: {error}")
            return 2
        return 0 if entry and entry["passed"] else 1

    pipeline = Pipeline(args.config, out_dir=args.out, simulator=args.simulator, controller=args.controller,
                        quick=args.quick, force=args.force)
    try:
        results = pipeline.run(until="check" if args.command == "check" else None)
    except PreflightFailed as error:
        print(f"STOPPED: {error}")
        return 2
    if args.command == "check":
        print(f"pre-flight verdict: {results['preflight']['verdict']}")
        return 0
    gates = results["verification"]["gates"]
    for g in gates:
        value = "missing" if g["value"] is None else f"{g['value']:.3g}"
        print(f"  {'PASS' if g['passed'] else 'FAIL'}  {g['metric']} = {value} (limit {g['limit']})")
    print(f"report: {pipeline.out / 'report.html'}")
    return 0 if all(g["passed"] for g in gates) else 1


if __name__ == "__main__":
    sys.exit(main())

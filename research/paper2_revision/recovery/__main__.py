import argparse
import json
from pathlib import Path
import sys

from . import prepare, verify_prepared
from .. import core
from ..design import STAGES


def main():
    parser = argparse.ArgumentParser(description="Resume Paper 2 with explicit recovery provenance")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, default="Prepare")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--register-windows-update", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    from .environment import os_transition_context, register_windows_update, amendment_path
    if args.register_windows_update:
        obj = register_windows_update(run)
        print(json.dumps(dict(amendment=str(amendment_path(run)), sha256=obj["sha256"],
                              before=obj["from_environment"]["platform"],
                              after=obj["to_environment"]["platform"], counts=obj["baseline_counts"]), indent=2))
        return
    with os_transition_context(run) as amendment:
        if args.stage == "TrainMultiHorizon":
            from .training import inspect_training, run_training
            if args.verify_only:
                print(json.dumps(inspect_training(run), indent=2))
            else:
                run_training(run)
        elif args.verify_only:
            result = verify_prepared(run)
            result["current_environment"] = core.environment()
            result["windows_amendment"] = amendment["sha256"] if amendment else None
            print(json.dumps(result, indent=2))
        elif args.stage == "Prepare":
            prepare(run)
        else:
            from ..__main__ import main as original_main
            previous = sys.argv
            try:
                sys.argv = [previous[0], "--run", str(run), "--stage", args.stage]
                if amendment and args.stage in ("Analyze", "Manuscript"):
                    from .runtime_reporting import reporting_context
                    with reporting_context(run, amendment):
                        original_main()
                else:
                    original_main()
            finally:
                sys.argv = previous


if __name__ == "__main__":
    main()

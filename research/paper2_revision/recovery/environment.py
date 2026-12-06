"""An explicit, auditable Windows-build transition, never a false environment.

Keep the original freeze, trial identities, worker and budgets. Permit only the
specific recorded OS transition; every scientific source, package and model
guard remains exact. New measurements retain the actual runtime as metadata.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import sys

from .. import core

SCHEMA = "paper2_windows_build_transition_v1"


def amendment_path(run):
    return Path(run) / "recovery" / "windows_update.json"


def validate_transition(old_env, new_env):
    if old_env.keys() != new_env.keys():
        raise ValueError("Environment fields changed; only a Windows build transition is eligible")
    changed = {k for k in old_env.keys() | new_env.keys() if old_env.get(k) != new_env.get(k)}
    if changed != {"platform"}:
        raise ValueError(f"Only a Windows build transition is eligible; changed fields: {sorted(changed)}")
    pattern = r"(Windows-[^-]+-\d+\.\d+\.)(\d+)(-SP\d+)"
    old = re.fullmatch(pattern, old_env["platform"])
    new = re.fullmatch(pattern, new_env["platform"])
    if not old or not new or old.group(1, 3) != new.group(1, 3):
        raise ValueError("Not a build-only Windows transition")


def scientific_snapshot(run):
    """The original non-environment guards, without weakening any comparison."""
    snap = core.verify(core.read(Path(run) / "freeze.json"))
    if snap["sources"] != core.source_hashes() or snap["config"] != core.config():
        raise ValueError("Source/configuration changed after freeze; choose a new run")
    if any(core.sha(path) != snap["models"][name] for name, path in snap["model_paths"].items()):
        raise ValueError("Frozen model changed")
    return snap


def check_design(run, snap):
    path = Path(run) / "design_lock.json"
    if not path.exists():
        return None
    decision = core.verify(core.read(path))
    if decision["freeze"] != snap["sha256"] or decision["cases"] != core.sha(Path(run) / "cases.json"):
        raise ValueError("Final design changed")
    for file, expected in decision["artifacts"].items():
        if core.sha(file) != expected:
            raise ValueError(f"Locked development/model artifact changed: {file}")
    return core.sha(path)


def validate_amendment(run, snap, current):
    obj = core.verify(core.read(amendment_path(run)))
    if obj.get("schema") != SCHEMA or obj.get("freeze") != snap["sha256"]:
        raise ValueError("Windows amendment belongs to a different protocol")
    if obj.get("from_environment") != snap["environment"]:
        raise ValueError("Windows amendment does not match the original environment")
    validate_transition(obj["from_environment"], obj["to_environment"])
    if current != obj["to_environment"]:
        raise ValueError("Current environment differs from the specifically recorded Windows transition")
    if obj.get("design_lock_sha256") is not None:
        if core.sha(Path(run) / "design_lock.json") != obj["design_lock_sha256"]:
            raise ValueError("Final design lock changed after the Windows transition")
    if not isinstance(obj.get("baseline_records"), dict):
        raise ValueError("Windows amendment lacks its existing-result inventory")
    for relative, expected in obj["baseline_records"].items():
        path = PurePosixPath(relative)
        if (len(path.parts) != 2 or path.parts[0] not in ("references", "experiments") or
                path.suffix != ".json" or "\\" in relative or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("Invalid baseline inventory entry")
    return obj


def verify_baseline(run, amendment):
    for relative, expected in amendment["baseline_records"].items():
        if core.sha(Path(run) / relative) != expected:
            raise ValueError(f"A pre-update result changed: {relative}")


def register_windows_update(run):
    """Administrative registration only: no solves, model changes or result edits."""
    run = Path(run).resolve()
    with core.lock(run):
        snap = scientific_snapshot(run)
        current = core.environment()
        if amendment_path(run).exists():
            obj = validate_amendment(run, snap, current)
            verify_baseline(run, obj)
            return obj
        validate_transition(snap["environment"], current)
        design_sha = check_design(run, snap)
        # Also bind the prepared cohort/audit independently of the final lock.
        from . import verify_cases, verify_audit
        verify_cases(run, snap)
        verify_audit(run, snap)
        baseline = {}
        counts = {}
        for folder in ("references", "experiments"):
            paths = sorted((run / folder).glob("*.json"))
            counts[folder] = len(paths)
            for i, path in enumerate(paths, 1):
                obj = core.record(path)
                if not obj.get("complete") or obj["identity"].get("freeze") != snap["sha256"]:
                    raise ValueError(f"Unmatched/incomplete existing record: {path}")
                expected_name = core.digest(obj["identity"]["case"] if folder == "references" else obj["identity"])
                if path.stem != expected_name:
                    raise ValueError(f"Existing record identity/file mismatch: {path}")
                baseline[path.relative_to(run).as_posix()] = core.sha(path)
                if i % 2000 == 0:
                    print(f"Verifying pre-update {folder}: {i}/{len(paths)}", flush=True)
        obj = core.sealed(dict(schema=SCHEMA, freeze=snap["sha256"],
            from_environment=snap["environment"], to_environment=current,
            registered_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            baseline_records=baseline, baseline_counts=counts, design_lock_sha256=design_sha,
            adapter_source_sha256=core.sha(__file__),
            rationale="User-reported interruption caused by Windows Update; only the tracked Windows build changed.",
            limitation="Timing equivalence is not established. Deadline-dependent coverage and timing comparisons across runtime segments are confounded by the OS transition.",
            policy="Preserve original freeze and observations; tag new measurements; retain prespecified contrasts with explicit runtime limitations and additional comparability audit."))
        core.put(amendment_path(run), obj)
        print(f"Recorded Windows transition; preserved {len(baseline)} existing results.", flush=True)
        return obj


def guarded_frozen(run, amendment=None):
    snap = scientific_snapshot(run)
    current = core.environment()
    if amendment is None:
        if amendment_path(run).exists():
            validate_amendment(run, snap, current)
        elif current != snap["environment"]:
            raise ValueError("Environment changed without a recorded Windows transition")
    else:
        # Read/verify the file as well, so an altered receipt is never ignored.
        stored = validate_amendment(run, snap, current)
        if stored != amendment:
            raise ValueError("Windows amendment changed during the stage")
    return snap


@contextmanager
def os_transition_context(run):
    """Parent-process adaptation only; workers and their timing stay unchanged."""
    run = Path(run).resolve()
    if not amendment_path(run).exists():
        yield None
        return
    snap = scientific_snapshot(run)
    amendment = validate_amendment(run, snap, core.environment())
    verify_baseline(run, amendment)
    check_design(run, snap)
    from src.operational_exit import supervisor
    original_frozen = core.frozen
    original_experiment = supervisor.run_experiment
    amendment_file_sha = core.sha(amendment_path(run))
    recovery_source_sha = core.sha(__file__)

    def checked_frozen(folder):
        if Path(folder).resolve() != run:
            return original_frozen(folder)
        # The full receipt/inventory was validated on entry. Hash the immutable
        # receipt instead of reparsing thousands of baseline entries per trial.
        current_snap = scientific_snapshot(folder)
        if (current_snap["sha256"] != amendment["freeze"] or
                core.environment() != amendment["to_environment"] or
                core.sha(amendment_path(run)) != amendment_file_sha):
            raise ValueError("Recorded runtime transition changed during the stage")
        return current_snap

    def measured_experiment(*args, **kwargs):
        actual = core.environment()
        if actual != amendment["to_environment"]:
            raise ValueError("Runtime environment changed during the stage")
        result = original_experiment(*args, **kwargs)
        result["runtime_segment"] = dict(amendment=amendment["sha256"], environment=actual,
                                         runtime_id=core.digest(actual), recovery_source_sha256=recovery_source_sha)
        return result

    # Handle both future imports and already-imported `from .core import frozen`.
    for name, module in list(sys.modules.items()):
        if name.startswith("research.paper2_revision") and getattr(module, "frozen", None) is original_frozen:
            module.frozen = checked_frozen
    core.frozen = checked_frozen
    supervisor.run_experiment = measured_experiment
    print(f"Recorded runtime transition: {amendment['from_environment']['platform']} -> "
          f"{amendment['to_environment']['platform']}; new timings are tagged.", flush=True)
    try:
        yield amendment
    finally:
        supervisor.run_experiment = original_experiment
        for name, module in list(sys.modules.items()):
            if name.startswith("research.paper2_revision") and getattr(module, "frozen", None) is checked_frozen:
                module.frozen = original_frozen
        core.frozen = original_frozen

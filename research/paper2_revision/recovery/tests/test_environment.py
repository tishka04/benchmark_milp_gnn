"""Synthetic tests for a recorded OS-only transition; no worker is launched."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from research.paper2_revision import core, recovery
from research.paper2_revision.recovery import environment as transition
from src.operational_exit import supervisor


OLD = dict(python="3.11.9", platform="Windows-10-10.0.26200-SP0", torch="2.4.1+cu124")
NEW = dict(OLD, platform="Windows-10-10.0.26300-SP0")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


class EnvironmentTransitionTests(unittest.TestCase):
    def fixture(self, run, *, locked=False):
        model = run / "model.pt"
        model.write_bytes(b"frozen model fixture")
        cfg = {"protocol": "fixture"}
        sources = {"frozen_science.py": "same-source"}
        snap = core.sealed(dict(config=cfg, sources=sources, environment=OLD,
                                models={"model": core.sha(model)}, model_paths={"model": str(model)}))
        save(run / "freeze.json", snap)
        case = dict(key="final/family/0000/base", partition="final", scenario_sha256="scenario")
        trial_identity = dict(freeze=snap["sha256"], key=case["key"], method="highs", budget=5,
                              repetition=0, suite="four", case_sha256="scenario")
        trial = run / "experiments" / (core.digest(trial_identity) + ".json")
        save(trial, core.sealed(dict(identity=trial_identity, complete=True, success=False,
                                    status="forced_timeout", preload_s=2, exit_s=5)))
        reference_identity = dict(freeze=snap["sha256"], case=case, solver="highs")
        reference = run / "references" / (core.digest(case) + ".json")
        save(reference, core.sealed(dict(identity=reference_identity, complete=True,
                                        result={"valid": False}, supervision={"complete": True})))
        if locked:
            save(run / "cases.json", core.sealed(dict(freeze=snap["sha256"], entries=[case])))
            artifact = run / "development_fixture.txt"
            artifact.write_text("locked development artifact")
            save(run / "design_lock.json", core.sealed(dict(freeze=snap["sha256"],
                cases=core.sha(run / "cases.json"), artifacts={str(artifact): core.sha(artifact)})))
        return snap, trial, reference

    def guards(self, run, snap, environment=NEW):
        stack = ExitStack()
        stack.enter_context(patch.object(core, "HOME", run))
        stack.enter_context(patch.object(core, "config", return_value=snap["config"]))
        stack.enter_context(patch.object(core, "source_hashes", return_value=snap["sources"]))
        stack.enter_context(patch.object(core, "environment", return_value=environment))
        # These scenario/audit checks have their own recovery tests; here only
        # synthetic protocol records and their byte-level identities are needed.
        stack.enter_context(patch.object(recovery, "verify_cases", return_value={}))
        stack.enter_context(patch.object(recovery, "verify_audit", return_value={}))
        return stack

    def test_only_a_windows_build_transition_is_eligible(self):
        transition.validate_transition(OLD, NEW)
        invalid = [OLD, dict(NEW, python="3.12.0"), dict(NEW, torch="changed"),
                   dict(NEW, platform="Linux-6.0"), dict(NEW, platform="Windows-11-10.0.26300-SP0"),
                   dict(NEW, platform="Windows-10-10.0.26300-SP1"),
                   {key: value for key, value in NEW.items() if key != "torch"}]
        for value in invalid:
            with self.subTest(environment=value), self.assertRaises(ValueError):
                transition.validate_transition(OLD, value)

    def test_scientific_snapshot_preserves_source_config_and_model_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            with self.guards(run, snap):
                self.assertEqual(transition.scientific_snapshot(run), snap)
                with patch.object(core, "source_hashes", return_value={}), self.assertRaises(ValueError):
                    transition.scientific_snapshot(run)
                with patch.object(core, "config", return_value={}), self.assertRaises(ValueError):
                    transition.scientific_snapshot(run)
                (run / "model.pt").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "model changed"):
                    transition.scientific_snapshot(run)

    def test_registration_is_idempotent_and_preserves_every_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, trial, reference = self.fixture(run, locked=True)
            before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
            with self.guards(run, snap):
                amendment = transition.register_windows_update(run)
                self.assertEqual(transition.register_windows_update(run), amendment)
            self.assertEqual(amendment["from_environment"], OLD)
            self.assertEqual(amendment["to_environment"], NEW)
            self.assertEqual(amendment["baseline_counts"], {"references": 1, "experiments": 1})
            self.assertEqual(set(amendment["baseline_records"]),
                             {p.relative_to(run).as_posix() for p in (trial, reference)})
            self.assertEqual(amendment["design_lock_sha256"], core.sha(run / "design_lock.json"))
            self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_registration_rejects_unmatched_or_incomplete_existing_results(self):
        for change in ("incomplete", "foreign", "name", "seal"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                run = Path(folder)
                snap, path, _ = self.fixture(run)
                obj = core.read(path)
                if change == "incomplete":
                    obj["complete"] = False
                elif change == "foreign":
                    obj["identity"]["freeze"] = "other"
                elif change == "name":
                    obj["identity"]["method"] = "different"
                else:
                    obj["status"] = "edited without resealing"
                save(path, obj if change == "seal" else core.sealed(obj))
                with self.guards(run, snap), self.assertRaises(ValueError):
                    transition.register_windows_update(run)
                self.assertFalse(transition.amendment_path(run).exists())

    def test_unrecorded_changes_and_other_versions_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            with self.guards(run, snap):
                with self.assertRaisesRegex(ValueError, "without a recorded"):
                    transition.guarded_frozen(run)
                amendment = transition.register_windows_update(run)
                guarded = transition.guarded_frozen(run, amendment)
                self.assertEqual(guarded["environment"], OLD)
                self.assertEqual(core.environment(), NEW)
                for actual in (dict(NEW, torch="different"), dict(NEW, platform="Windows-10-10.0.26400-SP0"), OLD):
                    with patch.object(core, "environment", return_value=actual), self.assertRaises(ValueError):
                        transition.guarded_frozen(run, amendment)

    def test_amendment_corruption_foreign_freeze_and_in_stage_changes_are_refused(self):
        for change in ("seal", "freeze", "baseline_path", "in_stage"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                run = Path(folder)
                snap, _, _ = self.fixture(run)
                with self.guards(run, snap):
                    amendment = transition.register_windows_update(run)
                    modified = copy.deepcopy(amendment)
                    if change == "seal":
                        modified["rationale"] = "unsealed edit"
                    elif change == "freeze":
                        modified["freeze"] = "another freeze"
                        modified = core.sealed(modified)
                    elif change == "baseline_path":
                        modified["baseline_records"] = {"../outside.json": "f" * 64}
                        modified = core.sealed(modified)
                    else:
                        modified["rationale"] = "resealed edit during the stage"
                        modified = core.sealed(modified)
                    save(transition.amendment_path(run), modified)
                    with self.assertRaises(ValueError):
                        transition.guarded_frozen(run, amendment)

    def test_baseline_changes_and_final_design_changes_remain_blocking(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, trial, _ = self.fixture(run, locked=True)
            with self.guards(run, snap):
                amendment = transition.register_windows_update(run)
                original = trial.read_bytes()
                trial.write_text("changed")
                with self.assertRaisesRegex(ValueError, "pre-update result changed"):
                    transition.verify_baseline(run, amendment)
                trial.write_bytes(original)
                (run / "development_fixture.txt").write_text("changed")
                with self.assertRaisesRegex(ValueError, "Locked development/model artifact"):
                    with transition.os_transition_context(run):
                        self.fail("A changed final-design artifact must block stage entry")

    def test_context_tags_after_measurement_without_changing_request_or_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            with self.guards(run, snap):
                amendment = transition.register_windows_update(run)
                identity = {"freeze": snap["sha256"], "key": "case", "method": "highs", "budget": 5}
                settings = {"method": "highs", "reserve_s": 1}
                request = {"identity": identity, "budget": 5}
                old_request, old_settings = copy.deepcopy(request), copy.deepcopy(settings)
                result = dict(complete=True, success=False, identity=identity, preload_s=2, exit_s=5)
                def measured(*args, **kwargs):
                    self.assertEqual(args, (settings, request, run / "attempt"))
                    self.assertEqual(kwargs, {"preload_timeout": 600})
                    self.assertNotIn("runtime_segment", result)
                    return result.copy()
                with patch.object(supervisor, "run_experiment", side_effect=measured) as worker:
                    with transition.os_transition_context(run):
                        output = supervisor.run_experiment(settings, request, run / "attempt", preload_timeout=600)
                    worker.assert_called_once()
                self.assertEqual(request, old_request)
                self.assertEqual(settings, old_settings)
                self.assertEqual({k: v for k, v in output.items() if k != "runtime_segment"}, result)
                self.assertIs(output["identity"], identity)
                self.assertEqual(core.digest(output["identity"]), core.digest(identity))
                expected = dict(amendment=amendment["sha256"], environment=NEW, runtime_id=core.digest(NEW),
                                recovery_source_sha256=core.sha(transition.__file__))
                self.assertEqual(output["runtime_segment"], expected)
                reference = core.sealed(dict(identity={"case": "fixture"}, complete=True, supervision=output))
                self.assertEqual(reference["supervision"]["runtime_segment"], expected)

    def test_existing_and_future_frozen_aliases_are_restored_even_on_error(self):
        name = "research.paper2_revision._environment_test_alias"
        later_name = "research.paper2_revision._environment_later_alias"
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            existing = types.ModuleType(name)
            existing.frozen = core.frozen
            original_frozen = core.frozen
            original_worker = supervisor.run_experiment
            with self.guards(run, snap), patch.dict(sys.modules, {name: existing}):
                transition.register_windows_update(run)
                try:
                    with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                        with transition.os_transition_context(run):
                            self.assertIsNot(core.frozen, original_frozen)
                            self.assertEqual(existing.frozen(run), snap)
                            self.assertEqual(core.environment(), NEW)
                            later = types.ModuleType(later_name)
                            later.frozen = core.frozen
                            sys.modules[later_name] = later
                            raise RuntimeError("synthetic failure")
                    self.assertIs(core.frozen, original_frozen)
                    self.assertIs(existing.frozen, original_frozen)
                    self.assertIs(later.frozen, original_frozen)
                    self.assertIs(supervisor.run_experiment, original_worker)
                finally:
                    sys.modules.pop(later_name, None)

    def test_no_amendment_leaves_original_strict_verifier_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            original = core.frozen
            with self.guards(run, snap), transition.os_transition_context(run) as amendment:
                self.assertIsNone(amendment)
                self.assertIs(core.frozen, original)
                with self.assertRaisesRegex(ValueError, "Environment changed"):
                    core.frozen(run)

    def test_mid_stage_environment_change_stops_before_a_worker_is_called(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            with self.guards(run, snap):
                transition.register_windows_update(run)
                with patch.object(supervisor, "run_experiment") as worker, transition.os_transition_context(run):
                    with patch.object(core, "environment", return_value=dict(NEW, torch="changed")), self.assertRaises(ValueError):
                        supervisor.run_experiment({}, {}, run / "attempt")
                    worker.assert_not_called()

    def test_in_context_receipt_hash_check_rejects_resealed_amendment_change(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snap, _, _ = self.fixture(run)
            with self.guards(run, snap):
                amendment = transition.register_windows_update(run)
                with transition.os_transition_context(run):
                    self.assertEqual(core.frozen(run), snap)
                    modified = core.sealed(dict(amendment, rationale="changed after context entry"))
                    save(transition.amendment_path(run), modified)
                    with self.assertRaisesRegex(ValueError, "transition changed during"):
                        core.frozen(run)


if __name__ == "__main__":
    unittest.main()

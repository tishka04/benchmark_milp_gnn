from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from research.paper2_revision import core, analysis, extract, manuscript
from research.paper2_revision.recovery import runtime_reporting as reporting


class RuntimeReportingTests(unittest.TestCase):
    def fixture(self, run):
        old = dict(platform="Windows-10-10.0.26200-SP0", python="3.11.9")
        new = dict(old, platform="Windows-10-10.0.26300-SP0")
        run.mkdir(parents=True, exist_ok=True)
        historical_folder = run / "historical"
        historical_folder.mkdir()
        historical = core.sealed(dict(environment=old, manifest_hash="manifest"))
        (historical_folder / "freeze.json").write_text(json.dumps(historical))
        snap = core.sealed(dict(environment=old, references={}, manifest_hash="manifest",
                                config=dict(historical_rows=str(historical_folder / "main_rows.json"))))
        (run / "freeze.json").write_text(json.dumps(snap))
        identity = dict(key="case1", freeze=snap["sha256"], method="highs", budget=5, repetition=0, suite="four")
        reference_identity = dict(case={"key": "case1"}, freeze=snap["sha256"])
        baseline = {"experiments/" + core.digest(identity) + ".json": "file-hash",
                    "references/" + core.digest(reference_identity["case"]) + ".json": "reference-file-hash"}
        amendment = core.sealed(dict(freeze=snap["sha256"], from_environment=old,
                                    to_environment=new, baseline_records=baseline))
        return amendment, identity, reference_identity

    def tagged(self, amendment):
        return dict(amendment=amendment["sha256"], environment=amendment["to_environment"],
                    runtime_id=core.digest(amendment["to_environment"]))

    def row(self, key, method, runtime, *, suite="four", observed=True):
        return dict(key=key, group=key, family="family", partition="final", suite=suite,
                    condition="base", training_seed=0, repetition=0, method=method, budget=5,
                    runtime_id=runtime, runtime_platform=runtime, observed=observed,
                    feasible=observed, joint_5=1 if observed else None,
                    exit_s=2. if observed else None, preload_s=1. if observed else None)

    def test_records_require_tag_or_baseline_and_reference_tag_can_be_nested(self):
        with tempfile.TemporaryDirectory() as folder:
            amendment, identity, reference_identity = self.fixture(Path(folder))
            before = dict(complete=True, identity=identity)
            self.assertEqual(reporting.classify_record(before, amendment)["runtime_id"], core.digest(amendment["from_environment"]))
            reference = dict(complete=True, identity=reference_identity, supervision=dict(runtime_segment=self.tagged(amendment)))
            self.assertEqual(reporting.classify_record(reference, amendment)["runtime_id"], core.digest(amendment["to_environment"]))
            with self.assertRaisesRegex(ValueError, "baseline"):
                reporting.classify_record(dict(before, identity=dict(identity, key="not-recorded")), amendment)
            with self.assertRaisesRegex(ValueError, "unmatched"):
                reporting.classify_record(dict(before, runtime_segment=dict(self.tagged(amendment), runtime_id="wrong")), amendment)
            self.assertEqual(reporting.classify_record(None, amendment)["runtime_id"], "unknown")

    def test_runtime_support_audit_includes_cross_suite_primary_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            amendment, _, _ = self.fixture(Path(folder))
            rows = [self.row("case1", "highs", "old"), self.row("case1", "pipeline", "new"),
                    self.row("case2", "highs", "new"), self.row("case2", "pipeline", "new"),
                    self.row("case3", "highs", "old"), self.row("case3", "pipeline", "unknown", observed=False),
                    self.row("case1", "gurobi", "new", suite="gurobi")]
            snapshot = json.dumps(rows, sort_keys=True)
            report = reporting.build_runtime_audit(rows, amendment)
            self.assertEqual(len(report["primary_contrast_runtime_support"]), 25)
            primary = next(r for r in report["primary_contrast_runtime_support"] if r["method_a"] == "pipeline" and r["budget"] == 5)
            self.assertEqual((primary["same_runtime_pairs"], primary["mixed_runtime_pairs"], primary["one_or_both_unobserved_pairs"]), (1, 1, 1))
            gurobi = next(r for r in report["primary_contrast_runtime_support"] if r["method_a"] == "gurobi" and r["budget"] == 5)
            self.assertEqual(gurobi["mixed_runtime_pairs"], 1)
            self.assertFalse(report["primary_statistics_changed"])
            self.assertEqual(snapshot, json.dumps(rows, sort_keys=True))
            self.assertIn("feasibility and joint coverage", report["disclosure"])

    def test_wrappers_preserve_receipt_and_numerical_text_and_disclose_before_compile(self):
        for compile_pdf in (False, True):
            with self.subTest(compile_pdf=compile_pdf), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                root = Path(folder)
                run = root / "run"
                amendment, identity, _ = self.fixture(run)
                manuscripts = root / "manuscripts"
                destination = manuscripts / "paper2" / "results" / "extension_results.tex"
                destination.parent.mkdir(parents=True)
                output = run / "analyses" / "test"
                stack.enter_context(patch.object(core, "HOME", root))
                stack.enter_context(patch.object(manuscript, "MANUSCRIPTS", manuscripts))
                numerical = "Numerical primary contrast: estimate=0.25, complete=True, significant=False."
                compiled = []

                def fake_analysis(target_run, rows, name, source):
                    (output / "tables").mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(rows).to_csv(output / "tables" / "observations.csv", index=False)
                    core.put(output / "receipt.json", core.sealed(dict(name=name, source=source,
                        outputs={"tables/observations.csv": core.sha(output / "tables" / "observations.csv")})))
                    return output

                def fake_compile():
                    compiled.append(destination.read_text())
                    self.assertIn(reporting.MARKER, compiled[-1])
                    return dict(compiled=True)

                def fake_bundle(target_run, analysis_folder):
                    target = run / "bundle.zip"
                    with zipfile.ZipFile(target, "w") as archive:
                        archive.write(destination, "extension_results.tex")
                    return target

                def fake_update(target_run, *, compile_pdf=True):
                    destination.write_text(numerical)
                    if compile_pdf:
                        manuscript.compile_manuscript()
                    return manuscript.analysis_bundle(target_run, output)

                stack.enter_context(patch.object(analysis, "write_analysis", side_effect=fake_analysis))
                historical_source = dict(file=str(run / "historical" / "main_rows.json"),
                                         source_freeze=core.read(run / "historical" / "freeze.json")["sha256"])
                stack.enter_context(patch.object(analysis, "historical_rows", return_value=([self.row("historic", "highs", "unused")], historical_source)))
                stack.enter_context(patch.object(extract, "observation", side_effect=lambda case, item, record, reference, features, data: self.row("case1", "highs", "unused")))
                stack.enter_context(patch.object(manuscript, "compile_manuscript", side_effect=fake_compile))
                stack.enter_context(patch.object(manuscript, "analysis_bundle", side_effect=fake_bundle))
                stack.enter_context(patch.object(manuscript, "update", side_effect=fake_update))
                stack.enter_context(patch.object(manuscript, "latest_analysis", side_effect=lambda target: (output, core.verify(core.read(output / "receipt.json")))))
                original_observation = extract.observation
                original_write = analysis.write_analysis
                with reporting.reporting_context(run, amendment):
                    row = extract.observation({}, {}, dict(complete=True, identity=identity), {}, {}, None)
                    self.assertEqual(row["runtime_platform"], amendment["from_environment"]["platform"])
                    historical, _ = analysis.historical_rows()
                    self.assertEqual(historical[0]["runtime_platform"], amendment["from_environment"]["platform"])
                    source = {"scientific_source": "unchanged"}
                    analysis.write_analysis(run, [row], "complete", source)
                    self.assertEqual(source, {"scientific_source": "unchanged"})
                    receipt_bytes = (output / "receipt.json").read_bytes()
                    self.assertNotIn("runtime_audit.json", core.read(output / "receipt.json")["outputs"])
                    self.assertEqual(core.verify(core.read(output / "runtime_audit.json"))["amendment_sha256"], amendment["sha256"])
                    target = manuscript.update(run, compile_pdf=compile_pdf)
                    self.assertEqual(receipt_bytes, (output / "receipt.json").read_bytes())
                    self.assertTrue(destination.read_text().startswith(numerical))
                    self.assertEqual(len(compiled), int(compile_pdf))
                    with zipfile.ZipFile(target) as archive:
                        for name in ("runtime_amendment.json", "runtime_audit.json", "RUNTIME_REPRODUCE.txt",
                                     "research/paper2_revision/recovery/runtime_reporting.py"):
                            self.assertIn(name, archive.namelist())
                        self.assertIn(reporting.MARKER, archive.read("extension_results.tex").decode())
                    amendment_path = root / "runtime_amendment.json"
                    amendment_path.write_text(json.dumps(amendment))
                    reproduced = root / "runtime_reproduced.json"
                    arguments = ["runtime_reporting", "--rows", str(output / "tables" / "observations.csv"),
                                 "--amendment", str(amendment_path), "--receipt", str(output / "receipt.json"),
                                 "--output", str(reproduced)]
                    with patch("sys.argv", arguments):
                        reporting.main()
                    self.assertEqual(core.verify(core.read(reproduced)), core.verify(core.read(output / "runtime_audit.json")))
                    with (output / "tables" / "observations.csv").open("a") as changed:
                        changed.write("\n")
                    with patch("sys.argv", arguments), self.assertRaisesRegex(ValueError, "Observations differ"):
                        reporting.main()
                self.assertIs(extract.observation, original_observation)
                self.assertIs(analysis.write_analysis, original_write)

    def test_non_amended_analysis_cannot_silently_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            amendment, _, _ = self.fixture(run)
            with patch.object(manuscript, "latest_analysis", return_value=(run, {"source": {}})), patch.object(manuscript, "update") as original:
                with reporting.reporting_context(run, amendment), self.assertRaisesRegex(ValueError, "Run Analyze"):
                    manuscript.update(run)
                original.assert_not_called()

    def test_historical_rows_use_their_own_verified_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            amendment, _, _ = self.fixture(run)
            historical_path = run / "historical" / "freeze.json"
            different = dict(amendment["from_environment"], platform="Windows-10-10.0.26100-SP0")
            historical = core.sealed(dict(environment=different, manifest_hash="manifest"))
            historical_path.write_text(json.dumps(historical))
            source = dict(file=str(historical_path.parent / "main_rows.json"), source_freeze=historical["sha256"])
            with patch.object(analysis, "historical_rows", return_value=([self.row("old", "highs", "unused")], source)):
                with reporting.reporting_context(run, amendment):
                    rows, _ = analysis.historical_rows()
                    self.assertEqual(rows[0]["runtime_platform"], different["platform"])
                    self.assertNotEqual(rows[0]["runtime_id"], core.digest(amendment["from_environment"]))
            source["source_freeze"] = "foreign"
            with patch.object(analysis, "historical_rows", return_value=([], source)):
                with reporting.reporting_context(run, amendment), self.assertRaisesRegex(ValueError, "provenance"):
                    analysis.historical_rows()

    def test_historical_reference_runtime_is_propagated_without_mutating_record(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            amendment, _, _ = self.fixture(run)
            historical_path = run / "historical" / "freeze.json"
            different = dict(amendment["from_environment"], platform="Windows-10-10.0.26100-SP0")
            historical_path.write_text(json.dumps(core.sealed(dict(environment=different, manifest_hash="manifest"))))
            ref_path = run / "historical" / "reference.json"
            record = core.sealed(dict(complete=True, identity={"manifest_hash": "manifest"}, result={"valid": False}))
            original = json.dumps(record, sort_keys=True)
            snapshot = core.read(run / "freeze.json")
            snapshot["references"] = {str(ref_path): record["sha256"]}
            snapshot = core.sealed(snapshot)
            (run / "freeze.json").write_text(json.dumps(snapshot))
            amendment = core.sealed(dict(amendment, freeze=snapshot["sha256"]))
            with patch.object(extract, "record", return_value=record), patch.object(extract, "reference", return_value={"reference_cost": None}):
                with reporting.reporting_context(run, amendment):
                    loaded = extract.record(ref_path)
                    result = extract.reference(loaded["result"], None)
                    self.assertEqual(result["reference_runtime_platform"], different["platform"])
            self.assertEqual(json.dumps(record, sort_keys=True), original)


if __name__ == "__main__":
    unittest.main()

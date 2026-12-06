"""Disclose a recorded OS transition without changing prespecified statistics.

Runtime labels describe execution conditions, not a causal OS effect. Original
results and analysis receipts remain immutable; an additional sealed audit is
published beside each runtime-aware analysis. This module never runs a solver.
"""
from collections import defaultdict
from contextlib import contextmanager
import itertools
import json
import math
from pathlib import Path
import re
import zipfile

from .. import core


DISCLOSURE = (
    "A Windows update separates two execution environments. The recorded Python "
    "and package versions, scientific sources and frozen models are unchanged. "
    "Timing equivalence is not established. Because acceptance is deadline-based, "
    "the transition can affect feasibility and joint coverage as well as elapsed time. "
    "Prespecified numerical contrasts are retained; runtime-stratified counts and "
    "same/mixed-runtime paired supports are supplementary diagnostics, not causal "
    "estimates of an operating-system effect."
)
MARKER = "% paper2-runtime-transition-disclosure"


def _runtime(environment):
    return dict(runtime_id=core.digest(environment), runtime_platform=environment["platform"])


def classify_record(record, amendment):
    """Classify a terminal record using its tag or audited baseline membership.

    The amendment creator/verifier checks baseline file hashes. Membership here
    uses the original deterministic filename and never filesystem timestamps.
    """
    if not record or not record.get("complete"):
        return dict(runtime_id="unknown", runtime_platform=None)
    tag = record.get("runtime_segment") or (record.get("supervision") or {}).get("runtime_segment")
    if tag is not None:
        expected = amendment["to_environment"]
        if (tag.get("amendment") != amendment["sha256"] or tag.get("environment") != expected or
                tag.get("runtime_id") != core.digest(expected)):
            raise ValueError("Record has an unmatched runtime transition tag")
        return _runtime(expected)
    identity = record.get("identity") or {}
    if identity.get("freeze") != amendment["freeze"]:
        raise ValueError("Untagged record does not belong to the amended freeze")
    relative = ("references/" + core.digest(identity["case"]) + ".json" if "case" in identity
                else "experiments/" + core.digest(identity) + ".json")
    if relative not in amendment["baseline_records"]:
        raise ValueError("Terminal record lacks a runtime tag and audited baseline membership")
    return _runtime(amendment["from_environment"])


def _truth(value):
    return value is True or (isinstance(value, (int, float)) and value == 1)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _support(a, b):
    if not _truth(a.get("observed")) or not _truth(b.get("observed")):
        return "unobserved"
    ra, rb = a.get("runtime_id"), b.get("runtime_id")
    if not ra or not rb or ra == "unknown" or rb == "unknown":
        return "unknown"
    return "same" if ra == rb else "mixed"


def _pair_summary(left, right):
    def index(rows):
        result = {}
        for row in rows:
            key = (row["key"], row.get("repetition", 0))
            if key in result:
                raise ValueError("Duplicate observation in runtime pairing audit")
            result[key] = row
        return result
    a, b = index(left), index(right)
    counts = dict(same=0, mixed=0, unknown=0, unobserved=0)
    for key in a.keys() & b.keys():
        counts[_support(a[key], b[key])] += 1
    return dict(matched_pairs=sum(counts.values()), same_runtime_pairs=counts["same"],
                mixed_runtime_pairs=counts["mixed"], unknown_runtime_pairs=counts["unknown"],
                one_or_both_unobserved_pairs=counts["unobserved"])


def build_runtime_audit(rows, amendment):
    """Descriptive diagnostics only: never alter an estimate, p-value or flag."""
    group_fields = ("partition", "suite", "training_seed", "repetition", "condition",
                    "method", "budget", "family", "runtime_id", "runtime_platform")
    default = dict(suite="four", training_seed=0, repetition=0, condition="historical")
    groups = defaultdict(list)
    for source in rows:
        row = dict(default, **source)
        groups[tuple(row.get(field) for field in group_fields)].append(row)
    summaries = []
    for key, values in sorted(groups.items(), key=lambda item: repr(item[0])):
        observed = [r for r in values if _truth(r.get("observed"))]
        summary = dict(zip(group_fields, key))
        summary.update(total=len(values), observed=len(observed), unknown=len(values)-len(observed),
                       valid_successes=sum(_truth(r.get("feasible")) for r in observed),
                       joint_5_successes=sum(_truth(r.get("joint_5")) for r in observed),
                       joint_5_known=sum(_number(r.get("joint_5")) or isinstance(r.get("joint_5"), bool) for r in observed))
        for field in ("exit_s", "preload_s"):
            data = [r[field] for r in observed if _number(r.get(field))]
            summary[field + "_n"] = len(data)
            summary[field + "_mean"] = sum(data) / len(data) if data else None
        summaries.append(summary)
    pair_fields = ("partition", "suite", "training_seed", "repetition", "condition", "budget", "family")
    pair_groups = defaultdict(lambda: defaultdict(list))
    for source in rows:
        row = dict(default, **source)
        pair_groups[tuple(row.get(field) for field in pair_fields)][row["method"]].append(row)
    paired = []
    for key, methods in sorted(pair_groups.items(), key=lambda item: repr(item[0])):
        for a, b in itertools.combinations(sorted(methods), 2):
            paired.append(dict(zip(pair_fields, key), method_a=a, method_b=b,
                               **_pair_summary(methods[a], methods[b])))
    # Also audit cross-suite Gurobi/HiGHS supports among the 25 original contrasts.
    primary = []
    cfg = core.config()
    final = [dict(default, **r) for r in rows if r.get("partition") == "final"
             and r.get("repetition", 0) in (None, 0) and r.get("training_seed", 0) in (None, 0)]
    for a, b, suite in cfg["primary_inference"]["contrasts"]:
        for budget in cfg["extension_budgets"]:
            left = [r for r in final if r["method"] == a and r["budget"] == budget
                    and r["suite"] == ("gurobi" if a == "gurobi" else suite)]
            right = [r for r in final if r["method"] == b and r["budget"] == budget
                     and r["suite"] == ("four" if suite == "gurobi_four" else suite)]
            primary.append(dict(method_a=a, method_b=b, budget=budget, suite=suite,
                                **_pair_summary(left, right)))
    return dict(amendment_sha256=amendment["sha256"], from_environment=amendment["from_environment"],
                to_environment=amendment["to_environment"], disclosure=DISCLOSURE,
                primary_statistics_changed=False, by_runtime=summaries,
                paired_runtime_support=paired, primary_contrast_runtime_support=primary)


def _csv_rows(path):
    import pandas as pd
    df = pd.read_csv(path, float_precision="round_trip")
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


def report_payload(rows_path, receipt_path, amendment):
    return core.sealed(dict(build_runtime_audit(_csv_rows(rows_path), amendment),
        observations_sha256=core.sha(rows_path), analysis_receipt_sha256=core.sha(receipt_path),
        reporting_source_sha256=core.sha(__file__)))


def _tex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&",
                    "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in value)


def _disclosure_tex(amendment):
    def build(environment):
        platform = environment["platform"]
        match = re.search(r"Windows-\d+-\d+\.\d+\.(\d+)", platform)
        return match.group(1) if match else _tex_escape(platform)
    return (MARKER + "\n" + r"\paragraph{Execution environment transition.} " +
        f"Windows was updated from build {build(amendment['from_environment'])} to build {build(amendment['to_environment'])} during data collection. " +
        "The recorded Python and package versions, scientific sources and frozen models remained unchanged. "
        "Equivalent timing across builds has not been established. This limitation also applies to feasibility and "
        "joint acceptability under fixed deadlines. The prespecified numerical contrasts are retained, with "
        "supplementary counts by execution environment and paired supports distinguishing matching from different "
        "environments. Comparisons spanning the transition cannot isolate a method effect from a possible system "
        "effect; the diagnostics do not identify a causal operating-system effect.\n")


@contextmanager
def reporting_context(run, amendment):
    """Install transparent reporting adapters for one verified transition."""
    from .. import analysis, extract, manuscript
    run = Path(run).resolve()
    core.verify(amendment)
    snap = core.verify(core.read(run / "freeze.json"))
    if snap["sha256"] != amendment["freeze"]:
        raise ValueError("Runtime reporting amendment belongs to another freeze")
    old = {"observation": extract.observation, "record": extract.record, "reference": extract.reference,
           "historical_rows": analysis.historical_rows, "write_analysis": analysis.write_analysis,
           "update": manuscript.update, "compile_manuscript": manuscript.compile_manuscript,
           "analysis_bundle": manuscript.analysis_bundle}
    reference_runtime = {}
    historical_snapshots = {}

    def historical_runtime(source=None):
        # Historical controls have their own validated provenance. Never infer
        # their environment merely from the extension campaign's old platform.
        path = (Path(source["file"]) if source is not None
                else core.ROOT / snap["config"]["historical_rows"])
        freeze_path = path.resolve().parent / "freeze.json"
        if freeze_path not in historical_snapshots:
            historical_snapshots[freeze_path] = core.verify(core.read(freeze_path))
        historical_snap = historical_snapshots[freeze_path]
        if historical_snap["manifest_hash"] != snap["manifest_hash"]:
            raise ValueError("Historical runtime belongs to a different campaign manifest")
        if source is not None and historical_snap["sha256"] != source["source_freeze"]:
            raise ValueError("Historical runtime and extraction provenance disagree")
        return _runtime(historical_snap["environment"])

    def observed(case, item, record, reference, features, data):
        row = old["observation"](case, item, record, reference, features, data)
        return dict(row, **classify_record(record, amendment))

    def recorded(path, *args, **kwargs):
        record = old["record"](path, *args, **kwargs)
        if record and isinstance(record.get("result"), dict):
            identity = record.get("identity") or {}
            if "case" in identity:
                reference_runtime[id(record["result"])] = classify_record(record, amendment)
            elif str(Path(path)) in snap.get("references", {}):
                if record["sha256"] != snap["references"][str(Path(path))]:
                    raise ValueError("Historical reference provenance mismatch")
                reference_runtime[id(record["result"])] = historical_runtime()
        return record

    def referenced(result, data):
        row = old["reference"](result, data)
        runtime = reference_runtime.pop(id(result), dict(runtime_id="unknown", runtime_platform=None))
        return dict(row, reference_runtime_id=runtime["runtime_id"], reference_runtime_platform=runtime["runtime_platform"])

    def historical():
        rows, source = old["historical_rows"]()
        runtime = historical_runtime(source)
        rows = [dict(row, **runtime, reference_runtime_id=runtime["runtime_id"],
                     reference_runtime_platform=runtime["runtime_platform"]) for row in rows]
        return rows, source

    def written(target_run, rows, name, source):
        if Path(target_run).resolve() != run:
            raise ValueError("Runtime reporting context is bound to another run")
        source = dict(source, runtime_transition=dict(amendment_sha256=amendment["sha256"],
            from_environment=amendment["from_environment"], to_environment=amendment["to_environment"],
            reporting_source_sha256=core.sha(__file__), disclosure=DISCLOSURE))
        folder = old["write_analysis"](target_run, rows, name, source)
        core.put(folder / "runtime_audit.json", report_payload(folder / "tables" / "observations.csv", folder / "receipt.json", amendment))
        return folder

    def inject():
        target = manuscript.MANUSCRIPTS / "paper2" / "results" / "extension_results.tex"
        text = target.read_text(encoding="utf-8")
        text = text.split(MARKER, 1)[0].rstrip()
        target.write_text(text + "\n\n" + _disclosure_tex(amendment), encoding="utf-8")

    def compiled():
        inject()
        return old["compile_manuscript"]()

    def bundled(target_run, folder):
        inject()  # Also happens before archiving when compilation is disabled.
        report = core.verify(core.read(folder / "runtime_audit.json"))
        if (report["amendment_sha256"] != amendment["sha256"] or
                report["analysis_receipt_sha256"] != core.sha(folder / "receipt.json") or
                report["observations_sha256"] != core.sha(folder / "tables" / "observations.csv") or
                report["reporting_source_sha256"] != core.sha(__file__)):
            raise ValueError("Runtime audit does not match the analysis, amendment or reporting source")
        target = old["analysis_bundle"](target_run, folder)
        with zipfile.ZipFile(target, "a", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("runtime_amendment.json", json.dumps(amendment, sort_keys=True, indent=2) + "\n")
            archive.write(folder / "runtime_audit.json", "runtime_audit.json")
            for path in Path(__file__).parent.rglob("*.py"):
                archive.write(path, "research/paper2_revision/recovery/" + path.relative_to(Path(__file__).parent).as_posix())
            archive.writestr("RUNTIME_REPRODUCE.txt", DISCLOSURE + "\n\n"
                "After installing requirements-analysis.txt, run from the extracted archive:\n"
                "python -B -m research.paper2_revision.recovery.runtime_reporting "
                "--rows observations.csv --amendment runtime_amendment.json "
                "--receipt source_receipt.json --output runtime_audit_reproduced.json\n\n"
                "This command reconstructs the supplementary runtime audit only. The original primary "
                "statistics are reproduced by the separate REPRODUCE.txt workflow. Neither command reruns experiments.\n")
        return target

    def updated(target_run, *, compile_pdf=True):
        if Path(target_run).resolve() != run:
            raise ValueError("Runtime reporting context is bound to another run")
        _, receipt = manuscript.latest_analysis(target_run)
        transition = receipt.get("source", {}).get("runtime_transition", {})
        if (transition.get("amendment_sha256") != amendment["sha256"] or
                transition.get("reporting_source_sha256") != core.sha(__file__)):
            raise ValueError("Run Analyze with the runtime transition before updating the manuscript")
        return old["update"](target_run, compile_pdf=compile_pdf)

    extract.observation, extract.record, extract.reference = observed, recorded, referenced
    analysis.historical_rows, analysis.write_analysis = historical, written
    manuscript.update, manuscript.compile_manuscript, manuscript.analysis_bundle = updated, compiled, bundled
    try:
        yield
    finally:
        extract.observation, extract.record, extract.reference = old["observation"], old["record"], old["reference"]
        analysis.historical_rows, analysis.write_analysis = old["historical_rows"], old["write_analysis"]
        manuscript.update, manuscript.compile_manuscript, manuscript.analysis_bundle = old["update"], old["compile_manuscript"], old["analysis_bundle"]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Reproduce the supplementary runtime-transition audit")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    amendment = core.verify(core.read(args.amendment))
    receipt = core.verify(core.read(args.receipt))
    if receipt.get("source", {}).get("runtime_transition", {}).get("amendment_sha256") != amendment["sha256"]:
        raise ValueError("Analysis receipt and runtime amendment do not match")
    if core.sha(args.rows) != receipt["outputs"]["tables/observations.csv"]:
        raise ValueError("Observations differ from the published analysis receipt")
    obj = report_payload(args.rows, args.receipt, amendment)
    if args.output.exists():
        if core.verify(core.read(args.output)) != obj:
            raise ValueError("Refusing to overwrite a different runtime report")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()

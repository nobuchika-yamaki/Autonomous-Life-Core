#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DARCA v2.4 structural boundary audit
====================================

This script is a wrapper for the EXISTING fixed v2.4 model. It does not
reimplement the model.

It copies the v2.4 source file into temporary run directories, applies
minimal source patches to the copied files only, runs each copied model,
and aggregates the output CSVs.

Scientific purpose
------------------
Diagnose whether the sharp v2.4 separation is controlled by:

1. theta-risk boundary:
       theta_risk = clip((theta - 0.65) / 0.35, 0, 1)

2. finite causal horizon:
       causal predictors search delays 1..H,
       while the environment can use d + 6 and d + 3.

3. hard action gates:
       discrete if-threshold utility penalties.

Default audits
--------------
- theta sweep:
    theta = 0.55, 0.60, 0.64, 0.65, 0.66,
            0.70, 0.75, 0.80, 0.825, 0.85
    causal horizon unchanged.

- horizon audit:
    theta = 0.55 and 0.85 by default
    causal horizon = 12, 18, 24

Optional hard-gate audit
------------------------
Hard-gate softening is source-specific. This script supports explicit
regex replacements through --gate-replacement-json. It will not guess.

Example
-------
python3 -u darca_v24_structural_boundary_audit.py \
  --model-file ~/Downloads/darca_life_v2_4_autonomous_life_core.py \
  --outdir ~/Desktop/DARCA_v24_boundary_audit_smoke \
  --audits theta,horizon \
  --model-args "--preset smoke"

If the v2.4 model uses --mode instead of --preset:

python3 -u darca_v24_structural_boundary_audit.py \
  --model-file ~/Downloads/darca_life_v2_4_autonomous_life_core.py \
  --outdir ~/Desktop/DARCA_v24_boundary_audit_smoke \
  --audits theta,horizon \
  --model-args "--mode smoke"

Outputs
-------
run.log
manifest.json
patch_manifest.csv
aggregate_episode_summary.csv
aggregate_regime_summary.csv
aggregate_condition_summary.csv
aggregate_failure_mode_summary.csv
normalized_condition_metrics.csv
structural_boundary_report.txt
patched_models/
runs/
diffs/

Important
---------
The original v2.4 file is never modified.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_THETAS = [0.55, 0.60, 0.64, 0.65, 0.66, 0.70, 0.75, 0.80, 0.825, 0.85]
DEFAULT_HORIZONS = [12, 18, 24]
DEFAULT_HORIZON_THETAS = [0.55, 0.85]


class Logger:
    def __init__(self, outdir: Path):
        self.t0 = time.time()
        self.path = outdir / "run.log"
        outdir.mkdir(parents=True, exist_ok=True)
        self.path.write_text("DARCA v2.4 structural boundary audit log\n" + "=" * 80 + "\n", encoding="utf-8")

    def log(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:10.2f}s] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_float_list(text: str) -> List[float]:
    vals: List[float] = []
    for part in text.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        raise ValueError("Empty float list.")
    return vals


def parse_int_list(text: str) -> List[int]:
    return [int(round(x)) for x in parse_float_list(text)]


def theta_tag(theta: Optional[float]) -> str:
    if theta is None:
        return "theta_original"
    return f"theta_{theta:.6g}".replace(".", "p").replace("-", "m")


def horizon_tag(horizon: Optional[int]) -> str:
    if horizon is None:
        return "horizon_original"
    return f"horizon_{int(horizon)}"


def theta_risk_value(theta: Optional[float]) -> str:
    if theta is None:
        return ""
    return str(max(0.0, min(1.0, (float(theta) - 0.65) / 0.35)))


def to_float(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def unified_diff(original: str, patched: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            original.splitlines(),
            patched.splitlines(),
            fromfile="original_v2_4.py",
            tofile="patched_model.py",
            lineterm="",
            n=3,
        )
    )


@dataclass
class PatchRecord:
    audit: str
    theta: str
    theta_risk: str
    horizon: str
    gate_mode: str
    patched_model: str
    run_dir: str
    patch_method_theta: str
    patch_method_horizon: str
    patch_method_gate: str
    original_sha256: str
    patched_sha256: str
    diff_file: str
    command: str
    returncode: str


# =============================================================================
# Source patching
# =============================================================================

def patch_theta_grid(source: str, theta: float, manual_regex: str = "") -> Tuple[str, str]:
    """
    Patch only the theta grid/list to a singleton list [theta].
    This does not alter theta-risk or any model equations.
    """
    theta_literal = repr(float(theta))
    theta_list = f"[{theta_literal}]"

    if manual_regex:
        regex = re.compile(manual_regex, flags=re.MULTILINE | re.DOTALL)
        patched, n = regex.subn(theta_list, source, count=1)
        if n != 1:
            raise RuntimeError(f"--theta-regex must match exactly once; matched {n}.")
        return patched, "manual_theta_regex"

    patterns = [
        (
            "theta_named_assignment",
            r"(?m)^(\s*(?:THETA_VALUES|THETA_GRID|THETAS|theta_values|theta_grid|theta_vals|theta_list|theta_sweep|thetas)\s*=\s*)\[[^\]\n]*\]",
            lambda m: m.group(1) + theta_list,
        ),
        (
            "theta_for_loop",
            r"(?m)(for\s+theta\s+in\s*)\[[^\]\n]*\](\s*:)",
            lambda m: m.group(1) + theta_list + m.group(2),
        ),
    ]

    for label, pattern, repl in patterns:
        regex = re.compile(pattern)
        matches = list(regex.finditer(source))
        if len(matches) == 1:
            m = matches[0]
            patched = source[:m.start()] + repl(m) + source[m.end():]
            if patched == source:
                raise RuntimeError("Theta patch produced no change.")
            return patched, label

    for exact in ("[0.55, 0.85]", "[0.55,0.85]"):
        if source.count(exact) == 1:
            return source.replace(exact, theta_list, 1), f"theta_exact_{exact}"

    regex = re.compile(r"\[\s*0\.55\s*,\s*0\.85\s*\]")
    matches = list(regex.finditer(source))
    if len(matches) == 1:
        return regex.sub(theta_list, source, count=1), "theta_regex_literal_[0.55,0.85]"

    raise RuntimeError(
        "Could not identify a unique theta grid/list. "
        "Use --theta-regex to specify the exact text to replace."
    )


def patch_causal_horizon(source: str, horizon: int, manual_regex: str = "") -> Tuple[str, str]:
    """
    Patch only the causal-inference horizon.

    Preferred source forms:
        CAUSAL_MAX_DELAY = 12
        causal_max_delay = 12
        max_causal_delay = 12
        causal_horizon = 12

    This deliberately avoids replacing generic max_delay unless the user
    supplies --horizon-regex.
    """
    h = int(horizon)

    if manual_regex:
        regex = re.compile(manual_regex, flags=re.MULTILINE | re.DOTALL)
        patched, n = regex.subn(str(h), source, count=1)
        if n != 1:
            raise RuntimeError(f"--horizon-regex must match exactly once; matched {n}.")
        return patched, "manual_horizon_regex"

    patterns = [
        (
            "causal_horizon_named_assignment",
            r"(?m)^(\s*(?:CAUSAL_MAX_DELAY|MAX_CAUSAL_DELAY|causal_max_delay|max_causal_delay|causal_horizon|max_causal_horizon)\s*[:=]\s*)\d+",
            lambda m: m.group(1) + str(h),
        ),
        (
            "causal_delay_candidates_range",
            r"(?m)^(\s*(?:causal_delays|causal_delay_grid|delay_candidates|causal_delay_candidates)\s*=\s*(?:list\()?range\(\s*1\s*,\s*)\d+(\s*\)*)",
            lambda m: m.group(1) + str(h + 1) + m.group(2),
        ),
    ]

    for label, pattern, repl in patterns:
        regex = re.compile(pattern)
        matches = list(regex.finditer(source))
        if len(matches) == 1:
            m = matches[0]
            patched = source[:m.start()] + repl(m) + source[m.end():]
            if patched == source:
                raise RuntimeError("Horizon patch produced no change.")
            return patched, label

    # Conservative fallback: one explicit causal delay loop over range(1, 13).
    regex = re.compile(r"(for\s+d\s+in\s+range\(\s*1\s*,\s*)13(\s*\)\s*:)")
    matches = list(regex.finditer(source))
    if len(matches) == 1:
        m = matches[0]
        patched = source[:m.start()] + m.group(1) + str(h + 1) + m.group(2) + source[m.end():]
        return patched, "causal_for_d_range_1_13"

    raise RuntimeError(
        "Could not identify a unique causal-horizon target. "
        "Use --horizon-regex to specify the exact integer to replace."
    )


def apply_gate_replacements(source: str, gate_json: Path) -> Tuple[str, str]:
    """
    Apply explicit source replacements for hard-gate softening.

    JSON format:
    [
      {
        "label": "pe_gate",
        "regex": "if pe_t > 0\\.24:.*?U_PROBE.*?-=.*?0\\.85",
        "replacement": "..."
      }
    ]

    Every regex must match exactly once. The script does not infer gate
    modifications automatically.
    """
    data = json.loads(gate_json.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError("Gate replacement JSON must be a list.")
    patched = source
    labels: List[str] = []
    for item in data:
        label = str(item["label"])
        regex = re.compile(str(item["regex"]), flags=re.MULTILINE | re.DOTALL)
        replacement = str(item["replacement"])
        patched2, n = regex.subn(replacement, patched, count=1)
        if n != 1:
            raise RuntimeError(f"Gate replacement {label!r} must match once; matched {n}.")
        patched = patched2
        labels.append(label)
    if patched == source:
        raise RuntimeError("Gate replacements produced no source change.")
    return patched, "explicit_gate_json:" + ",".join(labels)


# =============================================================================
# Running and collection
# =============================================================================

def build_command(
    python_exe: str,
    model_path: Path,
    model_args: str,
    outdir_arg: str,
    run_dir: Path,
) -> List[str]:
    cmd = [python_exe, "-u", str(model_path)]
    if model_args.strip():
        cmd.extend(shlex.split(model_args))
    cmd.extend([outdir_arg, str(run_dir)])
    return cmd


def run_model(cmd: List[str], stdout_path: Path, timeout: Optional[int], logger: Logger) -> int:
    logger.log("RUN " + " ".join(shlex.quote(x) for x in cmd))
    with open(stdout_path, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    logger.log(f"RETURN {proc.returncode}")
    return int(proc.returncode)


def collect_outputs(run_dir: Path, audit: str, theta: Optional[float], horizon: Optional[int], gate_mode: str) -> Dict[str, List[Dict[str, Any]]]:
    files = {
        "episode": "episode_summary.csv",
        "regime": "regime_summary.csv",
        "condition": "condition_summary.csv",
        "failure": "failure_mode_summary.csv",
    }
    out: Dict[str, List[Dict[str, Any]]] = {}
    for key, name in files.items():
        rows = read_csv_rows(run_dir / name)
        for row in rows:
            row["audit"] = audit
            row["theta_run"] = "" if theta is None else str(theta)
            row["theta_risk"] = theta_risk_value(theta)
            row["causal_horizon_run"] = "original" if horizon is None else str(horizon)
            row["gate_mode"] = gate_mode
            row["source_run_dir"] = str(run_dir)
        out[key] = rows
    return out


METRIC_ALIASES = {
    "life_score": ["life_score_mean", "life_score", "mean_life_score"],
    "terminal_fraction": ["terminal_fraction_mean", "terminal_fraction", "mean_terminal_fraction"],
    "causal_engagement": ["causal_engagement_mean_mean", "causal_engagement_mean", "causal_engagement"],
    "living_gate": ["living_engagement_gate_mean_mean", "living_engagement_gate_mean", "living_engagement_gate"],
    "active_fraction": ["active_fraction_mean", "active_fraction"],
    "bounded_internal_stability": ["bounded_internal_stability_mean_mean", "bounded_internal_stability_mean", "bounded_internal_stability"],
    "established": ["autonomous_life_established_mean", "autonomous_life_established"],
}


def metric_value(row: Dict[str, Any], logical_name: str) -> float:
    for k in METRIC_ALIASES.get(logical_name, [logical_name]):
        if k in row:
            return to_float(row[k])
    return float("nan")


def normalize_condition_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append({
            "audit": row.get("audit", ""),
            "theta_run": row.get("theta_run", ""),
            "theta_risk": row.get("theta_risk", ""),
            "causal_horizon_run": row.get("causal_horizon_run", ""),
            "gate_mode": row.get("gate_mode", ""),
            "condition": row.get("condition", ""),
            "life_score": metric_value(row, "life_score"),
            "terminal_fraction": metric_value(row, "terminal_fraction"),
            "causal_engagement": metric_value(row, "causal_engagement"),
            "living_gate": metric_value(row, "living_gate"),
            "active_fraction": metric_value(row, "active_fraction"),
            "bounded_internal_stability": metric_value(row, "bounded_internal_stability"),
            "established": metric_value(row, "established"),
        })
    return out


def build_report(manifest: Dict[str, Any], patch_rows: List[Dict[str, Any]], condition_rows: List[Dict[str, Any]]) -> str:
    normalized = normalize_condition_rows(condition_rows)

    lines: List[str] = []
    lines.append("DARCA v2.4 structural boundary audit report")
    lines.append("=" * 80)
    lines.append("")
    lines.append("This report aggregates runs from copied, patched v2.4 model files.")
    lines.append("The original model source was not modified.")
    lines.append("")
    lines.append("Manifest")
    lines.append("--------")
    lines.append(json.dumps(manifest, indent=2, ensure_ascii=False))
    lines.append("")
    lines.append("Patch/run status")
    lines.append("----------------")
    for r in patch_rows:
        lines.append(
            f"{r['audit']} theta={r['theta']} theta_risk={r['theta_risk']} "
            f"horizon={r['horizon']} gate={r['gate_mode']} returncode={r['returncode']} "
            f"method_theta={r['patch_method_theta']} method_horizon={r['patch_method_horizon']}"
        )
    lines.append("")
    lines.append("Complete/Full condition metrics")
    lines.append("-------------------------------")
    for r in normalized:
        if r["condition"] not in ("Complete", "Full", ""):
            continue
        lines.append(
            f"audit={r['audit']}; theta={r['theta_run']}; theta_risk={r['theta_risk']}; "
            f"horizon={r['causal_horizon_run']}; gate={r['gate_mode']}; "
            f"life={r['life_score']:.6g}; terminal={r['terminal_fraction']:.6g}; "
            f"CE={r['causal_engagement']:.6g}; LG={r['living_gate']:.6g}; "
            f"active={r['active_fraction']:.6g}; BIS={r['bounded_internal_stability']:.6g}; "
            f"established={r['established']:.6g}"
        )
    lines.append("")
    lines.append("Interpretation checks")
    lines.append("---------------------")
    lines.append("1. θ sweep: abrupt changes near θ = 0.65 indicate alignment with θrisk onset.")
    lines.append("2. θ sweep: abrupt changes near θ = 0.825 indicate alignment with θrisk > 0.50 classification threshold.")
    lines.append("3. Horizon audit: recovery at H = 18 or H = 24 indicates that finite causal vision contributed to breakdown.")
    lines.append("4. Gate audit, if supplied: smoother transitions after gate softening indicate hard-gate amplification.")
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# Main audit
# =============================================================================

def run_audit(args: argparse.Namespace) -> Path:
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logger = Logger(outdir)

    model_file = Path(args.model_file).expanduser().resolve()
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    source = model_file.read_text(encoding="utf-8")
    original_sha = sha256_file(model_file)

    audits = [x.strip().lower() for x in args.audits.split(",") if x.strip()]
    thetas = parse_float_list(args.thetas)
    horizons = parse_int_list(args.horizons)
    horizon_thetas = parse_float_list(args.horizon_thetas)

    patched_dir = outdir / "patched_models"
    runs_dir = outdir / "runs"
    diffs_dir = outdir / "diffs"
    patched_dir.mkdir(exist_ok=True)
    runs_dir.mkdir(exist_ok=True)
    diffs_dir.mkdir(exist_ok=True)

    manifest = {
        "model_file": str(model_file),
        "original_sha256": original_sha,
        "audits": audits,
        "thetas": thetas,
        "horizons": horizons,
        "horizon_thetas": horizon_thetas,
        "model_args": args.model_args,
        "model_outdir_arg": args.model_outdir_arg,
        "python_exe": args.python_exe,
        "theta_risk_formula": "clip((theta - 0.65) / 0.35, 0, 1)",
        "original_model_modified": False,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    planned: List[Tuple[str, Optional[float], Optional[int], str]] = []

    if "theta" in audits:
        for theta in thetas:
            planned.append(("theta_sweep", theta, None, "original"))

    if "horizon" in audits:
        for theta in horizon_thetas:
            for horizon in horizons:
                planned.append(("causal_horizon_audit", theta, horizon, "original"))

    if "gate" in audits or "gates" in audits:
        if not args.gate_replacement_json:
            raise RuntimeError("Gate audit requested, but --gate-replacement-json was not supplied.")
        for theta in horizon_thetas:
            planned.append(("hard_gate_audit", theta, None, "soft"))

    logger.log(f"planned runs: {len(planned)}")

    patch_records: List[PatchRecord] = []
    aggregate = {"episode": [], "regime": [], "condition": [], "failure": []}

    for idx, (audit_name, theta, horizon, gate_mode) in enumerate(planned, 1):
        label = f"{idx:03d}_{audit_name}_{theta_tag(theta)}_{horizon_tag(horizon)}_gate_{gate_mode}"
        logger.log(f"[{idx}/{len(planned)}] preparing {label}")

        patched = source
        theta_method = "unchanged"
        horizon_method = "unchanged"
        gate_method = "unchanged"

        if theta is not None:
            patched, theta_method = patch_theta_grid(patched, theta, args.theta_regex)

        if horizon is not None:
            patched, horizon_method = patch_causal_horizon(patched, horizon, args.horizon_regex)

        if gate_mode == "soft":
            patched, gate_method = apply_gate_replacements(patched, Path(args.gate_replacement_json).expanduser().resolve())

        patched_model = patched_dir / f"{label}.py"
        patched_model.write_text(patched, encoding="utf-8")
        patched_sha = sha256_text(patched)

        diff_file = diffs_dir / f"{label}.diff"
        diff_file.write_text(unified_diff(source, patched), encoding="utf-8")

        run_dir = runs_dir / label
        run_dir.mkdir(parents=True, exist_ok=True)

        cmd = build_command(args.python_exe, patched_model, args.model_args, args.model_outdir_arg, run_dir)
        returncode = "DRY_RUN"
        if not args.dry_run:
            try:
                rc = run_model(cmd, run_dir / "model_stdout.log", args.timeout, logger)
                returncode = str(rc)
                if rc != 0 and args.stop_on_error:
                    tail = ""
                    p = run_dir / "model_stdout.log"
                    if p.exists():
                        tail = "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                    raise RuntimeError(f"Model run failed for {label}; returncode={rc}\nLog tail:\n{tail}")
            except subprocess.TimeoutExpired as exc:
                returncode = "TIMEOUT"
                if args.stop_on_error:
                    raise RuntimeError(f"Model run timed out for {label}") from exc

            collected = collect_outputs(run_dir, audit_name, theta, horizon, gate_mode)
            for key in aggregate:
                aggregate[key].extend(collected.get(key, []))

        rec = PatchRecord(
            audit=audit_name,
            theta="" if theta is None else str(theta),
            theta_risk=theta_risk_value(theta),
            horizon="original" if horizon is None else str(horizon),
            gate_mode=gate_mode,
            patched_model=str(patched_model),
            run_dir=str(run_dir),
            patch_method_theta=theta_method,
            patch_method_horizon=horizon_method,
            patch_method_gate=gate_method,
            original_sha256=original_sha,
            patched_sha256=patched_sha,
            diff_file=str(diff_file),
            command=" ".join(shlex.quote(x) for x in cmd),
            returncode=returncode,
        )
        patch_records.append(rec)

    patch_rows = [r.__dict__ for r in patch_records]
    write_csv_rows(outdir / "patch_manifest.csv", patch_rows)

    if not args.dry_run:
        write_csv_rows(outdir / "aggregate_episode_summary.csv", aggregate["episode"])
        write_csv_rows(outdir / "aggregate_regime_summary.csv", aggregate["regime"])
        write_csv_rows(outdir / "aggregate_condition_summary.csv", aggregate["condition"])
        write_csv_rows(outdir / "aggregate_failure_mode_summary.csv", aggregate["failure"])
        normalized = normalize_condition_rows(aggregate["condition"])
        write_csv_rows(outdir / "normalized_condition_metrics.csv", normalized)
        report = build_report(manifest, patch_rows, aggregate["condition"])
        (outdir / "structural_boundary_report.txt").write_text(report, encoding="utf-8")
        logger.log(f"wrote report: {outdir / 'structural_boundary_report.txt'}")
    else:
        logger.log("dry-run completed; no model executions were performed")

    logger.log("completed")
    return outdir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run theta-boundary and causal-horizon audits on an existing v2.4 model.")
    ap.add_argument("--model-file", default="~/Downloads/darca_life_v2_4_autonomous_life_core.py")
    ap.add_argument("--outdir", default="~/Desktop/DARCA_v24_structural_boundary_audit")
    ap.add_argument("--audits", default="theta,horizon", help="Comma-separated: theta,horizon,gates")
    ap.add_argument("--thetas", default=",".join(str(x) for x in DEFAULT_THETAS))
    ap.add_argument("--horizons", default=",".join(str(x) for x in DEFAULT_HORIZONS))
    ap.add_argument("--horizon-thetas", default=",".join(str(x) for x in DEFAULT_HORIZON_THETAS))
    ap.add_argument("--model-args", default="--preset smoke")
    ap.add_argument("--model-outdir-arg", default="--outdir")
    ap.add_argument("--python-exe", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--theta-regex", default="", help="Manual regex replacement target for theta grid/list. Replacement is [theta].")
    ap.add_argument("--horizon-regex", default="", help="Manual regex replacement target for causal horizon integer. Replacement is horizon.")
    ap.add_argument("--gate-replacement-json", default="", help="Explicit hard-gate softening replacements. Required for audits=gates.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true", default=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_audit(args)


if __name__ == "__main__":
    main()

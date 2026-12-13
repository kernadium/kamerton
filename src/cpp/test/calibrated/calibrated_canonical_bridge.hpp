#pragma once

#include <cstdlib>
#include <filesystem>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../process_test_support.hpp"

namespace kamerton::calibrated_test_support {

inline constexpr std::string_view canonical_judge_bridge_script = R"PY(
import hashlib, json, math, sys
from pathlib import Path
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import (
    CALIBRATION_PATH, CalibratedToleranceScope,
)
from kamerton_canonical.diagnostics.tolerance_calibration_store import registered_calibration_rows
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence, NumericComparisonDiagnostic,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import decode_optimizer_tolerance_asset
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    OPTIMIZER_MEMBERS, compare_stored_optimizer_case_roles,
)
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest
from kamerton_canonical.runner.protocol.protocol_records import read_authenticated_file
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest

repo, req_path, resp_path = map(Path, sys.argv[1:4])
suite_root = answer_directory(repo, "docs/evidence/goldens/v1")
cal_root = answer_directory(repo, "docs/evidence/goldens/tolerance-calibration")
selftest = json.loads((repo / "tests/conformance/selftest-fixtures/manifest.json").read_text("utf-8"))
loc = selftest["retained_suite"]["manifest"]
suite_sha, suite_len = str(loc["sha256"]), int(loc["byte_count"])
suite_bytes = read_authenticated_file(suite_root / "objects/sha256" / suite_sha[:2] / suite_sha, suite_len, suite_sha)
suite = decode_suite_manifest(suite_bytes, expected_byte_count=suite_len, expected_sha256=suite_sha)
cases = {}
for row in suite.cases:
    if row.numeric_mode != "bf16":
        continue
    raw = read_authenticated_file(suite_root / row.manifest.path, int(row.manifest.byte_count), row.manifest.sha256)
    cm = decode_case_manifest(raw, expected_byte_count=int(row.manifest.byte_count), expected_sha256=row.manifest.sha256)
    cases[cm.roster_id] = (cm, raw, row.manifest.sha256, {a.role: a for a in cm.artifacts})

def read_cas(arts, role):
    ref = arts[role]
    return read_authenticated_file(suite_root / ref.path, int(ref.byte_count), ref.sha256)

def read_blob(blob):
    raw = Path(blob["path"]).read_bytes()
    if len(raw) != int(blob["byte_count"]) or hashlib.sha256(raw).hexdigest() != blob["sha256"]:
        raise ValueError("staged candidate payload identity differs")
    return raw

def fmt_num(value):
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.9g}"

def encode_verdict(name, verdict):
    if isinstance(verdict, NumericComparisonDiagnostic):
        return {
            "name": name,
            "status": "pass" if verdict.passed else "fail",
            "reason_id": "",
            "error_norm": fmt_num(verdict.error_norm),
            "effective_limit": fmt_num(verdict.effective_limit),
            "failure_reason_ids": list(verdict.failure_reason_ids),
        }
    if isinstance(verdict, (NoEvidence, ComparisonNoEvidence)):
        return {
            "name": name,
            "status": "no_evidence",
            "reason_id": str(verdict.reason_id),
            "error_norm": "",
            "effective_limit": "",
            "failure_reason_ids": [],
        }
    raise TypeError(f"unexpected canonical verdict type for {name}: {type(verdict).__name__}")

req_doc = json.loads(req_path.read_text("utf-8"))
req_items = req_doc["items"]
if "verify_full_suite" not in req_doc or not isinstance(req_doc["verify_full_suite"], bool):
    raise ValueError("request must provide boolean verify_full_suite")
if req_doc["verify_full_suite"]:
    exp_g = {(r, role[:-17]) for r, (_, _, _, a) in cases.items() for role in a if role.endswith("_expected_forward")}
    exp_o = {(r, role[:-20]) for r, (_, _, _, a) in cases.items() for role in a if role.endswith("_optimizer_tolerance")}
    sub_g = [(it["roster_id"], it["phase_id"]) for it in req_items if it["kind"] == "graph"]
    sub_o = [(it["roster_id"], it["phase_id"]) for it in req_items if it["kind"] != "graph"]
    if len(sub_g) != len(set(sub_g)) or set(sub_g) != exp_g:
        raise ValueError(f"graph phase closure mismatch: {sorted(set(sub_g) ^ exp_g)}")
    if len(sub_o) != len(set(sub_o)) or set(sub_o) != exp_o:
        raise ValueError(f"optimizer phase closure mismatch: {sorted(set(sub_o) ^ exp_o)}")

groups = []
for item in req_items:
    cm, cm_raw, cm_sha, arts = cases[item["roster_id"]]
    phase_id = item["phase_id"]
    scope = CalibratedToleranceScope(
        source_root=repo, calibration_data_directory=cal_root,
        case_id=cm.case_id, roster_id=cm.roster_id,
        case_manifest_sha256=cm_sha, phase_id=phase_id,
        numeric_mode=cm.numeric_mode, manifest_payload=cm_raw,
    )
    if item["kind"] == "graph":
        for direction in ("forward", "backward"):
            ref = arts[f"{phase_id}_{direction}_tolerance"]
            asset = decode_tolerance_asset(read_cas(arts, ref.role), expected_byte_count=int(ref.byte_count), expected_sha256=ref.sha256)
            golden = stored_tensor_records(read_cas(arts, f"{phase_id}_expected_{direction}"))
            observed = stored_tensor_records(read_blob(item[direction]))
            judgments = compare_native_graph_roles(
                asset=asset, canonical_records=golden, observed_records=observed,
                comparison_ids={r.name: phase_comparison_id(r.name, phase=direction) for r in golden},
                scope=scope, route_bindings=(), envelope_catalog=canonical_elementary_envelope_catalog(),
            )
            groups.append({
                "kind": "graph", "roster_id": cm.roster_id, "phase_id": phase_id, "direction": direction,
                "expected_names": sorted(r.name for r in golden),
                "exact_failure_reason_ids": [],
                "roles": [encode_verdict(j.stored_name, j.result) for j in judgments],
            })
    else:
        members = {k: read_blob(item["members"][k]) for k in OPTIMIZER_MEMBERS}
        opt_ref = arts[f"{phase_id}_optimizer_tolerance"]
        opt_asset = decode_optimizer_tolerance_asset(read_cas(arts, opt_ref.role), expected_byte_count=int(opt_ref.byte_count), expected_sha256=opt_ref.sha256)
        expected_names = sorted(
            [r.comparison_id for r in opt_asset.master_parameters]
            + [r.comparison_id for r in opt_asset.first_moments]
            + [r.comparison_id for r in opt_asset.second_moments]
            + [opt_asset.first_beta_product.comparison_id, opt_asset.second_beta_product.comparison_id]
        )
        comp = compare_stored_optimizer_case_roles(
            read_artifact=lambda role, a=arts: read_cas(a, role),
            observed=members, scope=scope, route_bindings=(),
        )
        groups.append({
            "kind": "optimizer", "roster_id": cm.roster_id, "phase_id": phase_id, "direction": "optimizer",
            "expected_names": expected_names,
            "exact_failure_reason_ids": list(comp.exact_failure_reason_ids),
            "roles": [encode_verdict(name, verdict) for name, verdict in comp.comparisons],
        })
cal_rows = registered_calibration_rows((repo / CALIBRATION_PATH).read_bytes())
expected_scenarios = {}
for key, row in cal_rows.items():
    if key[2] != "bf16":
        continue
    p, ne = expected_scenarios.get(key[1], (0, 0))
    expected_scenarios[key[1]] = (p + 1, ne) if row["control_screen_met"] is True else (p, ne + 1)
expected_payload = [
    {"roster_id": r, "expected_pass": str(p), "expected_no_evidence": str(ne)}
    for r, (p, ne) in sorted(expected_scenarios.items())
]
resp_path.write_text(
    json.dumps({"expected_scenarios": expected_payload, "groups": groups}, allow_nan=False, separators=(",", ":")),
    encoding="utf-8",
)
)PY";

[[nodiscard]] inline std::vector<std::string>
canonical_python_environment(const std::filesystem::path &repository) {
  std::vector<std::string> env = {
      "PYTHONPATH=" + (repository / "canonical-reference/src").string(),
      "PYTHONDONTWRITEBYTECODE=1",
      "PYTHONNOUSERSITE=1",
      "OPENBLAS_NUM_THREADS=1",
      "OPENBLAS_CORETYPE=Haswell",
      "OPENBLAS_L2_SIZE=2048",
      "NPY_DISABLE_CPU_FEATURES=X86_V4",
  };
  for (const std::string_view key : {"KAMERTON_ANSWERS_ROOT", "PATH"}) {
    if (const char *val = std::getenv(std::string(key).c_str());
        val != nullptr) {
      env.push_back(std::string(key) + "=" + val);
    }
  }
  return ::kamerton::test::process::build_child_environment(env);
}

struct ScenarioInventory final {
  std::string_view roster_id;
  std::vector<std::string_view> phases;
  bool has_optimizer = false;
};

[[nodiscard]] inline std::vector<ScenarioInventory> all_bf16_scenarios() {
  return {
      {.roster_id = "1a", .phases = {"phase01"}, .has_optimizer = false},
      {.roster_id = "1b", .phases = {"phase01"}, .has_optimizer = false},
      {.roster_id = "1-adv", .phases = {"apply01"}, .has_optimizer = true},
      {.roster_id = "2a",
       .phases = {"apply01", "apply02", "apply03", "apply04"},
       .has_optimizer = true},
      {.roster_id = "2b",
       .phases = {"apply01", "apply02", "apply03", "apply04"},
       .has_optimizer = true},
      {.roster_id = "3",
       .phases = {"apply01", "apply02", "apply03", "apply04"},
       .has_optimizer = true},
  };
}

struct ScenarioCounts final {
  std::size_t pass = 0U;
  std::size_t fail = 0U;
  std::size_t no_evidence = 0U;
  std::size_t exact_failures = 0U;
};

struct CanonicalRoleVerdict final {
  std::string name;
  std::string status;
  std::string reason_id;
  std::string error_norm;
  std::string effective_limit;
  std::vector<std::string> failure_reason_ids;
};

struct CanonicalGroupVerdict final {
  std::string kind;
  std::string roster_id;
  std::string phase_id;
  std::string direction;
  std::vector<std::string> expected_names;
  std::vector<std::string> exact_failure_reason_ids;
  std::vector<CanonicalRoleVerdict> roles;
};

struct CanonicalJudgeOutcome final {
  int exit_code = 0;
  std::string stderr_text;
  std::vector<CanonicalGroupVerdict> groups;
  std::unordered_map<std::string, ScenarioCounts> expected_by_scenario;
};

inline void verify_group_key_closure(const CanonicalGroupVerdict &group) {
  std::set<std::string> observed;
  for (const auto &role : group.roles) {
    if (!observed.insert(role.name).second) {
      throw std::runtime_error("canonical response repeated role: " +
                               role.name);
    }
  }
  const std::set<std::string> expected(group.expected_names.begin(),
                                       group.expected_names.end());
  if (observed != expected) {
    throw std::runtime_error("canonical response key closure differs for " +
                             group.roster_id + "/" + group.phase_id + "/" +
                             group.direction);
  }
}

[[nodiscard]] inline std::unordered_map<std::string, ScenarioCounts>
tally_canonical_groups(const std::vector<CanonicalGroupVerdict> &groups,
                       std::ostream *log = nullptr) {
  std::unordered_map<std::string, ScenarioCounts> by_scenario;
  for (const auto &group : groups) {
    verify_group_key_closure(group);
    auto &counts = by_scenario[group.roster_id];
    counts.exact_failures += group.exact_failure_reason_ids.size();
    for (const auto &role : group.roles) {
      if (role.status == "pass") {
        ++counts.pass;
      } else if (role.status == "no_evidence" &&
                 role.reason_id == "calibrated_required_control_evidence") {
        ++counts.no_evidence;
      } else {
        ++counts.fail;
        if (log != nullptr) {
          *log << "[FAIL] " << group.roster_id << " " << group.phase_id << " "
               << group.direction << " " << role.name << " " << role.status
               << " err=" << role.error_norm << " lim=" << role.effective_limit
               << "\n";
        }
      }
    }
  }
  return by_scenario;
}

[[nodiscard]] inline std::vector<std::string>
verify_full_suite_closure(const CanonicalJudgeOutcome &outcome,
                          std::ostream *log = nullptr) {
  std::vector<std::string> issues;
  if (outcome.exit_code != 0) {
    issues.push_back("canonical judge exited nonzero: " + outcome.stderr_text);
    return issues;
  }
  if (outcome.expected_by_scenario.empty()) {
    issues.emplace_back("calibration expected_by_scenario inventory is empty");
    return issues;
  }
  const auto by_scenario = tally_canonical_groups(outcome.groups, log);
  if (by_scenario.size() != outcome.expected_by_scenario.size()) {
    issues.emplace_back("observed and calibrated scenario counts differ");
  }
  std::size_t total_pass = 0U;
  for (const auto &[roster_id, expected] : outcome.expected_by_scenario) {
    const auto found = by_scenario.find(roster_id);
    if (found == by_scenario.end()) {
      issues.push_back("missing judged scenario: " + roster_id);
      continue;
    }
    const auto &actual = found->second;
    if (log != nullptr) {
      *log << "[SCENARIO " << roster_id << "] pass=" << actual.pass
           << " fail=" << actual.fail << " no_evidence=" << actual.no_evidence
           << " exact_failures=" << actual.exact_failures << "\n";
    }
    if (actual.pass != expected.pass ||
        actual.no_evidence != expected.no_evidence || actual.fail != 0U ||
        actual.exact_failures != 0U) {
      issues.push_back("scenario closure mismatch for " + roster_id);
    }
    total_pass += actual.pass;
  }
  if (total_pass == 0U) {
    issues.emplace_back("expected nonzero checked PASS roles");
  }
  return issues;
}

} // namespace kamerton::calibrated_test_support

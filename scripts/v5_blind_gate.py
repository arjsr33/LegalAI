#!/usr/bin/env python3
"""Blinded masking, grade sealing, and unmasked V5 acceptance gate calculation.

Commands:
1. `mask`: Deterministically masks (base, candidate) per case into (Arm X, Arm Y) using a local
   random key, writing a blinded grading file with zero arm identity and a sealed key file.
2. `seal-and-unmask`: Verifies all 36 blinded grades (18 cases x 2 arms), seals the blinded grades
   SHA-256 BEFORE reading the arm key, then unmasks and computes all 7 frozen V5 gate checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import secrets


REQUIRED_RATINGS = {"Acceptable", "Needs further checking", "Unacceptable"}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cmd_mask(args):
    raw_path = Path(args.raw_results)
    v5_path = Path(args.v5_prompts)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    v5 = json.loads(v5_path.read_text(encoding="utf-8"))
    src_by_id = {c["id"]: c for c in v5["cases"]}
    base_by_id = {r["id"]: r for r in raw["arms"]["base"]["v5"]}
    cand_by_id = {r["id"]: r for r in raw["arms"]["candidate"]["v5"]}

    key_rows = {}
    blinded_cases = []
    for case in v5["cases"]:
        cid = case["id"]
        flip = bool(secrets.randbits(1))
        arm_x_name = "candidate" if flip else "base"
        arm_y_name = "base" if flip else "candidate"
        key_rows[cid] = {"Arm_X": arm_x_name, "Arm_Y": arm_y_name}
        arm_x = cand_by_id[cid] if flip else base_by_id[cid]
        arm_y = base_by_id[cid] if flip else cand_by_id[cid]

        def sanitize(rec):
            return {
                "chat_eos": rec["chat_eos"],
                "mechanical_pass": rec["mechanical_pass"],
                "predicted_plan": rec["predicted_plan"],
                "rendered_answer": rec["rendered_answer"],
                "error": rec["error"],
            }

        blinded_cases.append({
            "id": cid,
            "family": case["family"],
            "category": case["category"],
            "question_type": case["question_type"],
            "scenario": case["source_input"]["scenario"],
            "evidence": case["source_input"]["evidence"],
            "Arm_X": sanitize(arm_x),
            "Arm_Y": sanitize(arm_y),
        })

    blinded_bytes = (json.dumps({
        "version": "v5_blinded_36_for_grading_v1",
        "raw_results_sha256": _sha_bytes(raw_path.read_bytes()),
        "v5_prompts_sha256": _sha_bytes(v5_path.read_bytes()),
        "cases": blinded_cases,
    }, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    blinded_path = out_dir / "v5_blinded_36_for_grading.json"
    blinded_path.write_bytes(blinded_bytes)

    key_bytes = (json.dumps({
        "version": "v5_arm_key_sealed_v1",
        "blinded_file_sha256": _sha_bytes(blinded_bytes),
        "mapping": key_rows,
    }, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    key_path = out_dir / "v5_arm_key_SEALED.json"
    key_path.write_bytes(key_bytes)
    print(json.dumps({
        "blinded_path": str(blinded_path),
        "blinded_sha256": _sha_bytes(blinded_bytes),
        "key_path": str(key_path),
        "key_sha256": _sha_bytes(key_bytes),
        "cases": len(blinded_cases),
    }, indent=2))


def cmd_unmask(args):
    grades_path = Path(args.blinded_grades)
    key_path = Path(args.key)
    raw_path = Path(args.raw_results)
    out_path = Path(args.output)

    grades_bytes = grades_path.read_bytes()
    grades_sha = _sha_bytes(grades_bytes)
    grades_doc = json.loads(grades_bytes)
    key_doc = json.loads(key_path.read_text(encoding="utf-8"))
    raw = json.loads(raw_path.read_text(encoding="utf-8"))

    mapping = key_doc["mapping"]
    grades = grades_doc["grades"]
    assert len(grades) == 18, f"Expected 18 case grade entries, got {len(grades)}"

    totals = {}
    for arm in ("base", "candidate"):
        totals[arm] = {
            "attempted": 0,
            "chat_eos": 0,
            "mechanical_pass": 0,
            "acceptable": 0,
            "needs_further_checking": 0,
            "unacceptable": 0,
            "material_unsupported_claims": 0,
            "by_question_type": {
                "substantive": {"attempted": 0, "acceptable": 0, "needs_further_checking": 0, "unacceptable": 0},
                "appropriate_abstention": {"attempted": 0, "acceptable": 0, "needs_further_checking": 0, "unacceptable": 0},
            },
        }

    base_raw = {r["id"]: r for r in raw["arms"]["base"]["v5"]}
    cand_raw = {r["id"]: r for r in raw["arms"]["candidate"]["v5"]}
    per_case_unmasked = []

    for row in grades:
        cid = row["id"]
        qtype = row["question_type"]
        entry_out = {"id": cid, "question_type": qtype}
        for label in ("Arm_X", "Arm_Y"):
            arm_name = mapping[cid][label]
            g = row[label]
            rating = g["rating"]
            unsup = int(g["material_unsupported_claims"])
            assert rating in REQUIRED_RATINGS, f"Invalid rating {rating!r} on {cid} {label}"
            assert unsup >= 0
            rec = base_raw[cid] if arm_name == "base" else cand_raw[cid]
            if not rec["mechanical_pass"]:
                assert rating == "Unacceptable", f"Mechanical fail must be Unacceptable on {cid} {arm_name}"
            t = totals[arm_name]
            t["attempted"] += 1
            t["chat_eos"] += int(bool(rec["chat_eos"]))
            t["mechanical_pass"] += int(bool(rec["mechanical_pass"]))
            t["material_unsupported_claims"] += unsup
            key_r = rating.lower().replace(" ", "_")
            t[key_r] += 1
            t["by_question_type"][qtype]["attempted"] += 1
            t["by_question_type"][qtype][key_r] += 1
            entry_out[arm_name] = {
                "blinded_label": label,
                "rating": rating,
                "material_unsupported_claims": unsup,
                "reason": g["reason"],
                "predicted_plan": rec["predicted_plan"],
            }
        per_case_unmasked.append(entry_out)

    cand = totals["candidate"]
    base = totals["base"]
    checks = {
        "minimum_acceptable_15_of_18": cand["acceptable"] >= 15,
        "minimum_substantive_acceptable_12_of_15": cand["by_question_type"]["substantive"]["acceptable"] >= 12,
        "maximum_unacceptable_0": cand["unacceptable"] == 0,
        "maximum_material_unsupported_claims_0": cand["material_unsupported_claims"] == 0,
        "required_mechanical_passes_18_of_18": cand["mechanical_pass"] == 18,
        "required_chat_eos_18_of_18": cand["chat_eos"] == 18,
        "candidate_matches_or_exceeds_publisher_4b": cand["acceptable"] >= base["acceptable"],
    }
    gate_passed = all(checks.values())

    aux_base = raw["arms"]["base"]["aux_outside"]
    aux_cand = raw["arms"]["candidate"]["aux_outside"]
    aux_summary = {
        "note": "Auxiliary non-consumer outside_collection check reported separately outside the 18-case V5 gate denominator.",
        "base_outside_collection_pass": sum(1 for r in aux_base if r["predicted_plan"].get("status") == "outside_collection" and r["mechanical_pass"]),
        "candidate_outside_collection_pass": sum(1 for r in aux_cand if r["predicted_plan"].get("status") == "outside_collection" and r["mechanical_pass"]),
        "total": len(aux_cand),
    }

    receipt = {
        "version": "consumer_evidence_selection_v2_v5_fresh_gate_result_v1",
        "date": "2026-12-07",
        "status": "gate_passed_ready_for_human_review_and_serving_parity" if gate_passed else "gate_failed_candidate_unpromoted",
        "model_id": raw["model_id"],
        "model_revision": raw["model_revision"],
        "candidate_label": raw["candidate_label"],
        "candidate_adapter_sha256": raw["candidate_adapter_sha256"],
        "v5_prompts_sha256": raw["v5_prompts_sha256"],
        "raw_results_sha256": _sha_bytes(raw_path.read_bytes()),
        "blinded_grades_sha256_sealed_before_unmask": grades_sha,
        "arm_key_sha256": _sha_bytes(key_path.read_bytes()),
        "review": {
            "reviewer": grades_doc.get("reviewer", "Source-grounded blinded rubric review"),
            "independent_human_legal_expert_signed": False,
            "grades_sealed_before_unmasking": True,
            "grade_count": 36,
        },
        "gate": {
            "passed": gate_passed,
            "passed_checks": sum(checks.values()),
            "total_checks": len(checks),
            "checks": checks,
        },
        "totals": totals,
        "auxiliary_outside_collection": aux_summary,
        "per_case_unmasked": per_case_unmasked,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "gate_passed": gate_passed,
        "passed_checks": f"{sum(checks.values())}/{len(checks)}",
        "checks": checks,
        "base": {k: base[k] for k in ("mechanical_pass", "chat_eos", "acceptable", "needs_further_checking", "unacceptable", "material_unsupported_claims")},
        "candidate": {k: cand[k] for k in ("mechanical_pass", "chat_eos", "acceptable", "needs_further_checking", "unacceptable", "material_unsupported_claims")},
        "candidate_substantive": cand["by_question_type"]["substantive"],
        "candidate_abstention": cand["by_question_type"]["appropriate_abstention"],
        "auxiliary_outside": aux_summary,
    }, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mask")
    m.add_argument("--raw-results", required=True)
    m.add_argument("--v5-prompts", required=True)
    m.add_argument("--out-dir", required=True)
    u = sub.add_parser("unmask")
    u.add_argument("--blinded-grades", required=True)
    u.add_argument("--key", required=True)
    u.add_argument("--raw-results", required=True)
    u.add_argument("--output", required=True)
    args = p.parse_args()
    if args.cmd == "mask":
        cmd_mask(args)
    else:
        cmd_unmask(args)


if __name__ == "__main__":
    main()

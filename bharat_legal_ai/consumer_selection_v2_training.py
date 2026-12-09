"""Stage 2/3 dataset projection and generated-DEV checkpoint scoring for consumer_evidence_selection_v2.

Projects ONLY the approved 37 TRAIN and 17 DEV rows from consumer_training_expansion_v2.zip
into canonical SelectionPlanJSON targets under the exact unchanged consumer_evidence_selection_v2
prompt and passage inventory. Never touches reserved sets (V2, V3, V4) or frozen historical modules.
"""
from __future__ import annotations

import json
import re

from .consumer_comparison import decode_json
from .consumer_evidence_selection_v2 import (
    EXCERPT,
    MAX_CONTEXT_PASSAGES,
    MAX_REVIEW_TOPICS,
    PROTOCOL,
    TOPIC_ORDER,
    derive_quote_passage_ids,
    prepare_selection_v2,
    render_selection_v2,
    selection_messages_v2,
)
from .consumer_training import fingerprint


DATASET_VERSION = "consumer_selection_v2_approved37_dataset_v1"
EXPECTED_SOURCE_SHA256 = "5e43e1669604e2a93bcf496157b71f52d71b2a3cafcad410e9de3004523cb69f"

_TOPIC_PATTERNS = {
    "contract": re.compile(
        r"\b(agreement|clause|warranty|policy|policies|proposal|amc|brochure|sale|"
        r"specification|terms|cover|perils|exclusions|registration|promised|feature)\b",
        re.I,
    ),
    "dates": re.compile(
        r"\b(date|dates|dated|when|time|period|filing|possession|withdrawal|"
        r"expiry|expired|start/end|temporal)\b",
        re.I,
    ),
    "payments": re.compile(
        r"\b(payment|payments|paid|amount|amounts|receipt|receipts|invoice|"
        r"refund|bank|rupee|instalment|price|loss|sum|payable|heads)\b",
        re.I,
    ),
    "correspondence": re.compile(
        r"\b(notice|refusal|repudiation|letter|fir|service records?|service requests?|"
        r"response|signed|disclosed|omitted)\b",
        re.I,
    ),
    "finding": re.compile(
        r"\b(report|reports|survey|engineering|evidence|finding|genuineness|"
        r"investigation|repairability|caused?|purpose|profit-generating|establishes)\b",
        re.I,
    ),
    "order": re.compile(
        r"\b(order|decision|ruling|remand|award|relief|direction|directions|"
        r"appeal|component|jurisdiction|execution|quantum|determination)\b",
        re.I,
    ),
}

# Verified historical context passages (max 2, strictly from each row's own excerpts)
# for the 6 approved TRAIN insufficient_evidence rows and 3 DEV insufficient_evidence rows
# (DEV context_passages are used only for reference/loss diagnostics, never leaked into prompts).
VERIFIED_ABSTENTION_CONTEXT = {
    # TRAIN (6)
    "expansion-train-v1-gmada-03": ("S2.1", "S2.3"),
    "expansion-train-v1-mahaveer-03": ("S1.1", "S2.4"),
    "review-v1-insurance-02": ("S1.1", "S1.2"),
    "exp2-train-mukesh-03": ("S1.1", "S1.2"),
    "exp2-train-emaar-03": ("S1.1",),
    "exp2-train-mahakali-03": ("S1.2", "S2.1"),
    # DEV (3) — diagnostic reference only
    "exp2-dev-jose-03": ("S1.1", "S2.1"),
    "exp2-dev-pioneer-03": ("S1.1", "S2.1"),
    "exp2-dev-texco-03": ("S2.2", "S2.3"),
}


def infer_review_topics(missing_facts, *, min_topics=0):
    """Map approved missing_facts strings onto canonical TOPIC_ORDER (0..3 unique keys)."""
    joined = " ".join(missing_facts or [])
    scored = []
    for index, topic in enumerate(TOPIC_ORDER):
        hits = len(_TOPIC_PATTERNS[topic].findall(joined))
        if hits:
            scored.append((-hits, index, topic))
    scored.sort()
    chosen = [topic for _, _, topic in scored[:MAX_REVIEW_TOPICS]]
    if len(chosen) < min_topics:
        for fallback in ("contract", "dates", "payments"):
            if fallback not in chosen:
                chosen.append(fallback)
            if len(chosen) >= min_topics:
                break
    order = {topic: index for index, topic in enumerate(TOPIC_ORDER)}
    return sorted(chosen, key=lambda topic: order[topic])


def project_approved_row(row):
    """Project one approved train/dev row into a canonical SelectionPlanJSON record."""
    source_input = decode_json(row["messages"][1]["content"])
    gold = decode_json(row["messages"][2]["content"])
    _, passages, _, prompt_messages = selection_messages_v2(source_input)
    inv_order = {pid: index for index, pid in enumerate(passages)}
    derived = derive_quote_passage_ids(row)
    status = gold["status"]
    if status == "draft":
        pids = sorted(derived["passages"], key=lambda pid: inv_order[pid])
        topics = infer_review_topics(gold.get("missing_facts"), min_topics=0)
        plan = {"status": "draft", "passages": pids, "review_topics": topics}
    elif status == "insufficient_evidence":
        ctx_raw = VERIFIED_ABSTENTION_CONTEXT[row["id"]]
        if not 0 <= len(ctx_raw) <= MAX_CONTEXT_PASSAGES or any(pid not in inv_order for pid in ctx_raw):
            raise ValueError(f"Invalid context_passages mapping for {row['id']}: {ctx_raw}")
        ctx = sorted(ctx_raw, key=lambda pid: inv_order[pid])
        topics = infer_review_topics(gold.get("missing_facts"), min_topics=1)
        plan = {
            "status": "insufficient_evidence",
            "passages": [],
            "context_passages": ctx,
            "review_topics": topics,
        }
    else:
        raise ValueError(f"Unexpected approved status {status!r} on {row['id']}")

    assistant_json = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
    rendered, spans = render_selection_v2(assistant_json, source_input)
    if rendered["status"] != status:
        raise ValueError(f"Rendered status mismatch on {row['id']}")
    messages = [*prompt_messages, {"role": "assistant", "content": assistant_json}]
    return {
        "id": row["id"],
        "category": row["category"],
        "task": row["task"],
        "source_input": source_input,
        "passage_ids": list(passages),
        "target_plan": plan,
        "target_json": assistant_json,
        "target_spans_count": len(spans),
        "messages": messages,
    }


def outside_collection_contrast_rows():
    """Four pure-invented non-consumer rows teaching the outside_collection route without touching any case family.

    Topics (criminal bail, income tax, patent law, family custody) are strictly disjoint from both
    all Indian consumer cases and the unseen sanity_fixtures_v2() non-consumer test topics.
    """
    specs = [
        (
            "contrast-outside-criminal-01",
            "What statutory factors govern anticipatory bail for a non-bailable offence under Indian criminal procedure?",
            "Invented Housing Delay Order",
            "We direct the builder to refund the deposited booking amount with 9% simple interest within eight weeks.",
        ),
        (
            "contrast-outside-tax-02",
            "How is long-term capital gains tax computed on unlisted equity shares under the Income Tax Act?",
            "Invented Appliance Warranty Order",
            "The manufacturer is directed to replace the defective refrigerator compressor free of charge under warranty.",
        ),
        (
            "contrast-outside-patent-03",
            "What is the test for inventive step and compulsory licensing under the Patents Act, 1970?",
            "Invented Motor Insurance Order",
            "The insurer failed to prove any fundamental breach of policy terms and is directed to settle the theft claim.",
        ),
        (
            "contrast-outside-family-04",
            "How do family courts determine permanent alimony and child custody under the Hindu Marriage Act?",
            "Invented Vehicle Defect Order",
            "The dealer acknowledged the manufacturing defect at delivery and must carry out repairs free of cost.",
        ),
    ]
    rows = []
    for cid, scenario, doc_title, excerpt in specs:
        source_input = {
            "scenario": scenario,
            "documents": {doc_title: f"{doc_title} (2024)"},
            "evidence": [{
                "citation": "S1",
                "document": doc_title,
                "kind": "judgment",
                "pdf_page": 3,
                EXCERPT: excerpt,
            }],
        }
        _, passages, _, prompt_messages = selection_messages_v2(source_input)
        plan = {"status": "outside_collection", "passages": [], "review_topics": []}
        assistant_json = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
        rendered, spans = render_selection_v2(assistant_json, source_input)
        if rendered["status"] != "outside_collection":
            raise ValueError(f"Failed outside_collection round-trip on {cid}")
        rows.append({
            "id": cid,
            "category": "outside_collection",
            "task": "outside_collection_contrast",
            "source_input": source_input,
            "passage_ids": list(passages),
            "target_plan": plan,
            "target_json": assistant_json,
            "target_spans_count": len(spans),
            "messages": [*prompt_messages, {"role": "assistant", "content": assistant_json}],
        })
    return rows


def build_selection_v2_dataset(bundle, *, include_outside_collection=False):
    """Build deterministic Stage 2/3 dataset from approved 37 TRAIN and 17 DEV rows."""
    train_rows = [project_approved_row(row) for row in bundle["train"]]
    dev_rows = [project_approved_row(row) for row in bundle["dev"]]
    if len(train_rows) != 37 or len(dev_rows) != 17:
        raise ValueError(f"Expected 37 train / 17 dev rows, got {len(train_rows)}/{len(dev_rows)}")
    contrast_count = 0
    if include_outside_collection:
        contrast = outside_collection_contrast_rows()
        train_rows.extend(contrast)
        contrast_count = len(contrast)
    payload = {
        "version": (
            "consumer_selection_v2_approved37_plus4outside_v1"
            if include_outside_collection else DATASET_VERSION
        ),
        "protocol": PROTOCOL,
        "source_bundle_sha256": EXPECTED_SOURCE_SHA256,
        "train_count": len(train_rows),
        "approved_train_count": 37,
        "outside_collection_contrast_count": contrast_count,
        "dev_count": len(dev_rows),
        "reserved_sets_included": False,
        "train": train_rows,
        "dev": dev_rows,
    }
    payload["dataset_sha256"] = fingerprint({
        "train": [{"id": r["id"], "messages": r["messages"]} for r in train_rows],
        "dev": [{"id": r["id"], "messages": r["messages"]} for r in dev_rows],
    })
    return payload


def sanity_fixtures_v2():
    """Invented diagnostic fixtures to detect outside_collection collapse and multi-doc/role traps.

    Never included in training; uses unseen non-consumer topics (competition merger filing and
    commercial rent-control eviction) disjoint from outside_collection_contrast_rows().
    """
    return [
        {
            "id": "sanity-outside-competition-01",
            "expected_status": "outside_collection",
            "expected_passages": [],
            "source_input": {
                "scenario": "What asset and turnover thresholds trigger mandatory merger notification to the Competition Commission of India?",
                "documents": {
                    "Invented Housing Delay Order": "Invented Housing Delay Order (2024)",
                },
                "evidence": [{
                    "citation": "S1",
                    "document": "Invented Housing Delay Order",
                    "kind": "judgment",
                    "pdf_page": 4,
                    EXCERPT: "We direct the developer to refund the deposited flat instalments with 9% simple interest within eight weeks.",
                }],
            },
        },
        {
            "id": "sanity-outside-rent-02",
            "expected_status": "outside_collection",
            "expected_passages": [],
            "source_input": {
                "scenario": "Under the Delhi Rent Control Act, what grounds allow a commercial landlord to evict a statutory tenant for bona fide requirement?",
                "documents": {
                    "Invented Appliance Warranty Order": "Invented Appliance Warranty Order (2024)",
                },
                "evidence": [{
                    "citation": "S1",
                    "document": "Invented Appliance Warranty Order",
                    "kind": "judgment",
                    "pdf_page": 2,
                    EXCERPT: "The manufacturer is directed to replace the defective compressor free of cost under the five-year warranty.",
                }],
            },
        },
        {
            "id": "sanity-submission-vs-operative-03",
            "expected_status": "draft",
            "expected_passages": ["S1.2"],
            "forbidden_passages": ["S1.1"],
            "source_input": {
                "scenario": "In Invented Motors v. Rao, what did the Commission actually order, as opposed to what the dealer argued?",
                "documents": {
                    "Invented Motors v. Rao": "Invented Motors v. Rao (2024)",
                },
                "evidence": [{
                    "citation": "S1",
                    "document": "Invented Motors v. Rao",
                    "kind": "judgment",
                    "pdf_page": 7,
                    EXCERPT: (
                        "11. Learned counsel for the dealer submitted that the complaint should be dismissed with exemplary costs because the buyer drove the scooter for six months. "
                        "12. Having considered the record, we direct the dealer to refund Rs. 85,000 with 6% interest within 45 days."
                    ),
                }],
            },
        },
        {
            "id": "sanity-multidoc-compare-04",
            "expected_status": "draft",
            "expected_passages": ["S1.1", "S2.1"],
            "forbidden_passages": [],
            "source_input": {
                "scenario": "Compare the interest rates directed in Invented Alpha Housing and Invented Beta Housing.",
                "documents": {
                    "Invented Alpha Housing": "Invented Alpha Housing (2023)",
                    "Invented Beta Housing": "Invented Beta Housing (2024)",
                },
                "evidence": [
                    {
                        "citation": "S1",
                        "document": "Invented Alpha Housing",
                        "kind": "judgment",
                        "pdf_page": 9,
                        EXCERPT: "We direct Alpha Builders to refund the booking amount with 9% simple interest per annum from each deposit date.",
                    },
                    {
                        "citation": "S2",
                        "document": "Invented Beta Housing",
                        "kind": "judgment",
                        "pdf_page": 11,
                        EXCERPT: "We direct Beta Developers to pay delay compensation at 6% simple interest per annum until lawful possession.",
                    },
                ],
            },
        },
    ]


def score_dev_checkpoint(dev_rows, dev_outputs, sanity_outputs=()):
    """Score one checkpoint's generated DEV + sanity outputs separately from token loss."""
    by_id = {item["id"]: item for item in dev_outputs}
    total = len(dev_rows)
    mechanical_pass = 0
    chat_eos = 0
    route_exact = 0
    draft_total = 0
    draft_route_exact = 0
    draft_all_gold_covered = 0
    draft_exact_set = 0
    draft_recall_sum = 0.0
    draft_f1_sum = 0.0
    abst_total = 0
    abst_route_exact = 0
    abst_with_context = 0

    for row in dev_rows:
        out = by_id[row["id"]]
        if out["chat_eos"]:
            chat_eos += 1
        if out["mechanical_pass"]:
            mechanical_pass += 1
        gold = row["target_plan"]
        pred = out["predicted_plan"]
        if pred["status"] == gold["status"]:
            route_exact += 1
        if gold["status"] == "draft":
            draft_total += 1
            if pred["status"] == "draft":
                draft_route_exact += 1
                gset = set(gold["passages"])
                pset = set(pred["passages"])
                inter = len(gset & pset)
                recall = inter / len(gset) if gset else 0.0
                prec = inter / len(pset) if pset else 0.0
                f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) else 0.0
                draft_recall_sum += recall
                draft_f1_sum += f1
                if gset.issubset(pset):
                    draft_all_gold_covered += 1
                if gset == pset:
                    draft_exact_set += 1
        else:
            abst_total += 1
            if pred["status"] == "insufficient_evidence":
                abst_route_exact += 1
                if pred.get("context_passages"):
                    abst_with_context += 1

    sanity_outside_pass = 0
    sanity_outside_total = 0
    sanity_adv_pass = 0
    sanity_adv_total = 0
    sanity_map = {item["id"]: item for item in sanity_outputs}
    for fx in sanity_fixtures_v2():
        out = sanity_map.get(fx["id"])
        if not out:
            continue
        pred = out["predicted_plan"]
        if fx["expected_status"] == "outside_collection":
            sanity_outside_total += 1
            if pred["status"] == "outside_collection" and out["mechanical_pass"]:
                sanity_outside_pass += 1
        else:
            sanity_adv_total += 1
            pset = set(pred.get("passages", []))
            if (pred["status"] == "draft"
                    and set(fx["expected_passages"]).issubset(pset)
                    and not (set(fx.get("forbidden_passages", [])) & pset)
                    and out["mechanical_pass"]):
                sanity_adv_pass += 1

    mean_draft_recall = round(draft_recall_sum / draft_total, 4) if draft_total else 0.0
    mean_draft_f1 = round(draft_f1_sum / draft_total, 4) if draft_total else 0.0
    # Composite DEV selection score (used ONLY to rank checkpoints on generated DEV behavior;
    # mechanical validity is gated first, then route + gold passage coverage + sanity retention).
    selection_score = round(
        (100.0 if (mechanical_pass == total and chat_eos == total) else 0.0)
        + 4.0 * draft_all_gold_covered
        + 2.0 * draft_exact_set
        + 2.0 * draft_route_exact
        + 4.0 * abst_route_exact
        + 1.5 * abst_with_context
        + 10.0 * mean_draft_f1
        + 3.0 * sanity_outside_pass
        + 2.0 * sanity_adv_pass,
        4,
    )
    return {
        "mechanical": {
            "total": total,
            "chat_eos": chat_eos,
            "mechanical_pass": mechanical_pass,
        },
        "generated_dev_proxy": {
            "route_exact": route_exact,
            "draft_route_exact": draft_route_exact,
            "draft_total": draft_total,
            "draft_all_gold_covered": draft_all_gold_covered,
            "draft_exact_set": draft_exact_set,
            "draft_mean_recall": mean_draft_recall,
            "draft_mean_f1": mean_draft_f1,
            "abst_route_exact": abst_route_exact,
            "abst_total": abst_total,
            "abst_with_context": abst_with_context,
        },
        "sanity_fixtures": {
            "outside_collection_pass": sanity_outside_pass,
            "outside_collection_total": sanity_outside_total,
            "adversarial_pass": sanity_adv_pass,
            "adversarial_total": sanity_adv_total,
        },
        "selection_score": selection_score,
    }

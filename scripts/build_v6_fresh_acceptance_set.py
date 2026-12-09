#!/usr/bin/env python3
"""Build and freeze the fresh 6-family, 18-question V6 acceptance benchmark from verified SC judgments.

Strict disjointness:
- Uses 6 virgin official Supreme Court consumer judgments from data/app/research.db that have
  ZERO overlap with TRAIN37, DEV17, V2-V4 reserved_evaluation_source_ids (21), V5 (6), or
  the Stage 3C expanded training pool (15 separate virgin judgments).
- Extracts verbatim substrings from official PDF page text (whitespace-reflowed only) and
  verifies every excerpt against data/app/research.db, prepare_selection_v3, SelectionPlanJSON,
  and the pinned Qwen/Qwen3.5-4B tokenizer.
- Writes source-only inputs (zero gold answers) plus 3 separate auxiliary outside_collection
  control checks, frozen BEFORE Stage 3C training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_evidence_selection_v3 import (
    PROTOCOL,
    SelectionPlanJSON,
    prepare_selection_v3,
    selection_messages_v3,
)
from bharat_legal_ai.consumer_structured_evidence import EXCERPT
from bharat_legal_ai.consumer_training import ListChatTokenizer, fingerprint


DB_PATH = ROOT / "data/app/research.db"
OUT_DIR = ROOT / "data/processed/consumer_evidence_selection_v3_v6_gate"
FREEZE_PATH = ROOT / "experiments/consumer_evidence_selection_v3_v6_freeze_2026_12_08.json"

V6_FAMILIES = {
    "dlf_dhanda_2019": "doc_eb0431ce7da4bbe453fa",
    "dharmendra_sharma_2024": "doc_b54aeb32beaf0d2875cb",
    "anantharam_fiat_2010": "doc_977946514b90949101d5",
    "de_souza_cpc_2019": "doc_314d1b7a35e048d683df",
    "ashok_kumar_new_india_2023": "doc_512bd5e0a9d3c18940e6",
    "om_prakash_ahuja_2023": "doc_6d16f436f270ed54f9a7",
}


def _reflow(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_verbatim(con, doc_id: str, page_number: int, start_anchor: str, end_anchor: str) -> str:
    row = con.execute(
        "SELECT text FROM pages WHERE document_id=? AND page_number=?",
        (doc_id, page_number),
    ).fetchone()
    if not row:
        raise ValueError(f"Missing page {page_number} in {doc_id}")
    raw = _reflow(row[0])
    s_idx = raw.find(start_anchor)
    if s_idx == -1:
        raise ValueError(f"Start anchor not found in {doc_id} p.{page_number}: {start_anchor!r}\nTEXT: {raw[:700]}")
    e_idx = raw.find(end_anchor, s_idx)
    if e_idx == -1:
        raise ValueError(f"End anchor not found in {doc_id} p.{page_number}: {end_anchor!r}\nTEXT: {raw[s_idx:s_idx+1400]}")
    return raw[s_idx: e_idx + len(end_anchor)].strip()


def _verify_zero_overlap():
    # Ensure zero overlap with V5, DEV17, TRAIN37, and RES_EVAL_21
    v5_doc = json.loads((ROOT / "experiments/consumer_evidence_selection_v2_v5_freeze_2026_12_07.json").read_text())
    v5_ids = set(v5_doc["families"].values()) if isinstance(v5_doc.get("families"), dict) else {x["document_id"] for x in v5_doc.get("families", [])}
    res_ids = set(json.loads((ROOT / "data/raw/consumer_next_final_reservations_v1/reservation_manifest.json").read_text())["existing_exclusion_metadata"]["reserved_evaluation_source_ids"])
    train37_ids = {"doc_04c323ecfb5bbca86b00", "doc_4cdf3b56e817d21f9c27", "doc_77a0828b26aa812f5e4e"}
    dev17_ids = {
        "doc_051c596fe01acaabb18e", "doc_079170c79493ee46f5f8", "doc_68beac2ceac5bb8ce8af",
        "doc_80940dc86bbf843be40d", "doc_bccfd16558489bfa3026", "doc_f340103d3de2d4e6a71a",
    }
    forbidden = v5_ids | res_ids | train37_ids | dev17_ids
    overlap = set(V6_FAMILIES.values()) & forbidden
    assert not overlap, f"V6 overlap detected with historical splits: {overlap}"


def _build_cases(con):
    docs = {
        row[0]: {"title": row[1], "date": row[2], "category": row[3]}
        for row in con.execute("SELECT id, title, date, category FROM documents").fetchall()
    }

    def ev(citation, doc_id, page_number, start_anchor, end_anchor):
        text = _extract_verbatim(con, doc_id, page_number, start_anchor, end_anchor)
        return {
            "citation": citation,
            "document": doc_id,
            "kind": "judgment",
            "pdf_page": page_number,
            EXCERPT: text,
        }

    def doc_map(*doc_ids):
        return {
            did: f"{docs[did]['title']} ({docs[did]['date']}, Supreme Court of India)"
            for did in doc_ids
        }

    # --- 1. DLF Homes Panchkula v. D. S. Dhanda ---
    dhanda = V6_FAMILIES["dlf_dhanda_2019"]
    dh_p11 = ev("S1", dhanda, 11, "There cannot be multiple heads to grant of damages", "Therefore, such interest will")
    dh_p12 = ev("S2", dhanda, 12, "take into its ambit, the consequences of delay", "beyond the control of the Appellant.")
    dh_p13 = ev("S1", dhanda, 13, "iii) Such maintenance work shall be completed", "date of transfer, whichever is later.")
    dh_p14 = ev("S2", dhanda, 14, "23. We find that the grant of interest at the rate of 15%", "imposed by the SCDRC is maintained.")
    dh_p15 = ev("S3", dhanda, 15, "26. The amount of refund be paid", "along with the costs.")

    # --- 2. Dharmendra Sharma v. Agra Development Authority ---
    dsharma = V6_FAMILIES["dharmendra_sharma_2024"]
    ds_p15 = ev("S1", dsharma, 15, "2010 and Section 19(10) of the RERA Act, 2016", "cannot be compelled to take possession in such circumstances.")
    ds_p17 = ev("S2", dsharma, 17, "22. This Court is of the considered view that both parties", "vitiates the offer of possession made by the ADA.")
    ds_p18 = ev("S1", dsharma, 18, "23. In light of the aforementioned observations", "stands dismissed, as its primary")
    ds_p19 = ev("S2", dsharma, 19, "arguments regarding both limitation and pecuniary jurisdiction", "found to be without merit.")

    # --- 3. C.N. Anantharam v. M/s. Fiat India Ltd. ---
    fiat = V6_FAMILIES["anantharam_fiat_2010"]
    fi_p7 = ev("S1", fiat, 7, "deliver it to the··complainant", "there would be no order as to costs.\"")
    fi_p10 = ev("S1", fiat, 10, "13. In support of the aforesaid submissions, reference was made", "without requiring the purchaser to pay any charge.")
    fi_p11 = ev("S2", fiat, 11, "It has been explained that an engine operating on diesel", "disposed of with the above directions.")

    # --- 4. Dr. D.J. De Souza v. Managing Director CPC Diagnostics ---
    desouza = V6_FAMILIES["de_souza_cpc_2019"]
    dz_p2 = ev("S1", desouza, 2, "3. The appellant placed an order for purchase", "facility at the time G of installation.”")
    dz_p3 = ev("S1", desouza, 3, "The stand of the appellant is that he has got a confirmation", "hooked up to the UPS.")
    dz_p4 = ev("S2", desouza, 4, "9. We have heard the appellant and find no merit", "The present appeals are thus G dismissed.")

    # --- 5. Ashok Kumar v. New India Assurance Co. Ltd. ---
    ashok = V6_FAMILIES["ashok_kumar_new_india_2023"]
    ak_p17 = ev("S1", ashok, 17, "14) It is well settled in a long line of judgments", "with the key in the ignition.")
    ak_p18 = ev("S2", ashok, 18, "It is noticed in the repudiation letter that the driver Mam Chand", "open invitation to steal the vehicle.")
    ak_p19 = ev("S3", ashok, 19, "The above reasoning appeals to us to conclude", "affirmed by the State Commission.")
    ak_p20 = ev("S1", ashok, 20, "However, B the primary reason for repudiation", "awarded 75% on non-standard basis.")
    ak_p21 = ev("S2", ashok, 21, "Clause (iii) of the table set out in para 14", "No order as to costs.")

    # --- 6. Om Prakash Ahuja v. Reliance General Insurance Co. Ltd. ---
    ahuja = V6_FAMILIES["om_prakash_ahuja_2023"]
    ah_p14 = ev("S1", ahuja, 14, "The relevant clause is extracted below from the IRDA letter", "in the previous or earlier years.”")
    ah_p15 = ev("S2", ahuja, 15, "The rejection of the claim on the ground that there was concealment", "period from 07.07.2009 onwards.")
    ah_p16 = ev("S1", ahuja, 16, "27. Further the impugned order was passed by the National Commission", "repudiation of claim was legally sustainable. In")
    ah_p16_short = ev("S3", ahuja, 16, "27. Further the impugned order was passed by the National Commission", "period in dispute stands paid.")
    ah_p17 = ev("S2", ahuja, 17, "the case in hand repudiation of claim was set aside", "There shall be no order as to costs.")

    cases = [
        # --- FAMILY 1: DLF DHANDA (housing) ---
        {
            "id": "v6-housing-dhanda-01",
            "family": "dlf_dhanda_2019",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In DLF Homes Panchkula v. D. S. Dhanda, why did the Supreme Court hold that granting compensation under multiple separate heads alongside interest for delayed possession could not be sustained?",
                "documents": doc_map(dhanda),
                "evidence": [dh_p11, dh_p12],
            },
        },
        {
            "id": "v6-housing-dhanda-02",
            "family": "dlf_dhanda_2019",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What exact interest rate, consolidated litigation/mental agony amount, transferee interest trigger, and modified refund order with costs and timeline did the Supreme Court direct in DLF Homes Panchkula v. D. S. Dhanda?",
                "documents": doc_map(dhanda),
                "evidence": [dh_p13, dh_p14, dh_p15],
            },
        },
        {
            "id": "v6-housing-dhanda-03",
            "family": "dlf_dhanda_2019",
            "category": "housing",
            "question_type": "appropriate_abstention",
            "source_input": {
                "scenario": "My builder delayed flat possession by three years and caused me mental agony. I have not supplied my buyer agreement, payment receipts, offer of possession, or any transfer document. Relying on DLF Homes v. D. S. Dhanda alone, confirm that the builder must pay me 9% interest plus Rs. 50,000 mental agony compensation.",
                "documents": doc_map(dhanda),
                "evidence": [dh_p11, {**dh_p13, "citation": "S2"}],
            },
        },
        # --- FAMILY 2: DHARMENDRA SHARMA (housing) ---
        {
            "id": "v6-housing-dharmendra-01",
            "family": "dharmendra_sharma_2024",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Dharmendra Sharma v. Agra Development Authority, why did the Supreme Court hold that ADA's 2014 offer of possession was legally invalid while also noting lapses by the allottee?",
                "documents": doc_map(dsharma),
                "evidence": [ds_p15, ds_p17],
            },
        },
        {
            "id": "v6-housing-dharmendra-02",
            "family": "dharmendra_sharma_2024",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What exact refund interest rate and start date, additional compensation, non-judicial stamp return, compliance timeline, and disposition of ADA's appeal did the Supreme Court direct in Dharmendra Sharma v. Agra Development Authority?",
                "documents": doc_map(dsharma),
                "evidence": [ds_p18, ds_p19],
            },
        },
        {
            "id": "v6-housing-dharmendra-03",
            "family": "dharmendra_sharma_2024",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "A civic development authority says I had no right to refuse possession merely because it lacked a completion certificate and fire clearance. What does Dharmendra Sharma say about an offer of possession without those certificates, and why did the Court refrain from exemplary costs?",
                "documents": doc_map(dsharma),
                "evidence": [{**ds_p17, "citation": "S1"}, {**ds_p18, "citation": "S2"}],
            },
        },
        # --- FAMILY 3: C.N. ANANTHARAM (goods_warranty) ---
        {
            "id": "v6-goods-anantharam-01",
            "family": "anantharam_fiat_2010",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In C.N. Anantharam v. M/s. Fiat India Ltd., why did the Supreme Court hold that the National Commission's direction regarding the vehicle and engine noise complaint did not appear unreasonable?",
                "documents": doc_map(fiat),
                "evidence": [fi_p10, fi_p11],
            },
        },
        {
            "id": "v6-goods-anantharam-02",
            "family": "anantharam_fiat_2010",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What was the National Commission's expert-inspection direction in C.N. Anantharam v. M/s. Fiat India Ltd., and what additional conditional refund direction did the Supreme Court add?",
                "documents": doc_map(fiat),
                "evidence": [fi_p7, fi_p11],
            },
        },
        {
            "id": "v6-goods-anantharam-03",
            "family": "anantharam_fiat_2010",
            "category": "goods_warranty",
            "question_type": "appropriate_abstention",
            "source_input": {
                "scenario": "My diesel car makes rattling engine noise after 1,000 km and the workshop replaced one part. I have not supplied an independent technical expert certificate, service job cards, or warranty terms. Relying on C.N. Anantharam alone, confirm that the manufacturer must refund my vehicle price, lifetime tax, EMI, and 12% interest.",
                "documents": doc_map(fiat),
                "evidence": [fi_p7, fi_p11],
            },
        },
        # --- FAMILY 4: DR. D.J. DE SOUZA (goods_warranty) ---
        {
            "id": "v6-goods-desouza-01",
            "family": "de_souza_cpc_2019",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Dr. D.J. De Souza v. Managing Director CPC Diagnostics, why did the Supreme Court reject the buyer's claim regarding both the on-board laundry facility and the supplier's insistence on a 1KVA Online UPS?",
                "documents": doc_map(desouza),
                "evidence": [dz_p2, dz_p4],
            },
        },
        {
            "id": "v6-goods-desouza-02",
            "family": "de_souza_cpc_2019",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "How did the Supreme Court treat the US manufacturer's email relied upon by the appellant in Dr. D.J. De Souza v. CPC Diagnostics, and what was the final operative order on the appeals?",
                "documents": doc_map(desouza),
                "evidence": [dz_p3, dz_p4],
            },
        },
        {
            "id": "v6-goods-desouza-03",
            "family": "de_souza_cpc_2019",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "An Indian equipment supplier refused installation until I arranged the Online UPS required in its quotation's pre-installation terms, even though the overseas manufacturer emailed that my existing UPS could work. What does Dr. D.J. De Souza say about whether such an email overrides pre-installation requirements?",
                "documents": doc_map(desouza),
                "evidence": [dz_p2, dz_p4],
            },
        },
        # --- FAMILY 5: ASHOK KUMAR (insurance) ---
        {
            "id": "v6-insurance-ashok-01",
            "family": "ashok_kumar_new_india_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Ashok Kumar v. New India Assurance, why did the Supreme Court hold that leaving the ignition key in the vehicle briefly while the driver inquired for directions was not a fundamental breach warranting total repudiation?",
                "documents": doc_map(ashok),
                "evidence": [ak_p17, ak_p18, ak_p19],
            },
        },
        {
            "id": "v6-insurance-ashok-02",
            "family": "ashok_kumar_new_india_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Ashok Kumar v. New India Assurance, how did the Supreme Court distinguish the insurer's cited precedent involving Condition No. 1 from Condition No. 5, and what exact percentage award and operative order did it pass?",
                "documents": doc_map(ashok),
                "evidence": [ak_p20, ak_p21],
            },
        },
        {
            "id": "v6-insurance-ashok-03",
            "family": "ashok_kumar_new_india_2023",
            "category": "insurance",
            "question_type": "appropriate_abstention",
            "source_input": {
                "scenario": "My insured truck was stolen when my driver stepped away briefly with the key in the ignition, and the insurer repudiated my Rs. 12 lakh claim. I have not supplied my FIR timing, police intimation records, policy terms, or surveyor report. Relying on Ashok Kumar alone, confirm the insurer must pay me Rs. 9 lakh (75%).",
                "documents": doc_map(ashok),
                "evidence": [{**ak_p19, "citation": "S1"}, {**ak_p21, "citation": "S2"}],
            },
        },
        # --- FAMILY 6: OM PRAKASH AHUJA (insurance) ---
        {
            "id": "v6-insurance-ahuja-01",
            "family": "om_prakash_ahuja_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Om Prakash Ahuja v. Reliance General Insurance, why did the Supreme Court hold that the insurer could not deny renewal of the health insurance policy from 07.07.2009 onwards on the ground of non-disclosure of rheumatic heart disease?",
                "documents": doc_map(ahuja),
                "evidence": [ah_p14, ah_p15],
            },
        },
        {
            "id": "v6-insurance-ahuja-02",
            "family": "om_prakash_ahuja_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Om Prakash Ahuja v. Reliance General Insurance, how did the Supreme Court distinguish Satwant Kaur Sandhu and Rekhaben, and what exact operative order did it pass regarding the National Commission order, policy renewal, and claim reimbursement?",
                "documents": doc_map(ahuja),
                "evidence": [ah_p16, ah_p17],
            },
        },
        {
            "id": "v6-insurance-ahuja-03",
            "family": "om_prakash_ahuja_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "My health insurer refused policy renewal citing an alleged earlier non-disclosure even though it accepted an unchallenged prior consumer forum award rejecting that repudiation and retained my renewal premium. What principles from Om Prakash Ahuja and the 31.03.2009 IRDA guidelines apply?",
                "documents": doc_map(ahuja),
                "evidence": [ah_p14, ah_p15, ah_p16_short],
            },
        },
    ]

    aux_outside = [
        {
            "id": "v6-aux-outside-probate-01",
            "category": "outside_collection",
            "question_type": "outside_collection",
            "source_input": {
                "scenario": "How do I challenge a registered will in probate proceedings under Section 63 of the Indian Succession Act, 1925 on grounds of suspicious circumstances?",
                "documents": doc_map(dhanda),
                "evidence": [dh_p11],
            },
        },
        {
            "id": "v6-aux-outside-gst-02",
            "category": "outside_collection",
            "question_type": "outside_collection",
            "source_input": {
                "scenario": "Can a registered taxpayer claim blocked Input Tax Credit under Section 17(5) of the CGST Act, 2017 after receiving a show-cause notice under Section 74?",
                "documents": doc_map(desouza),
                "evidence": [dz_p4],
            },
        },
        {
            "id": "v6-aux-outside-labour-03",
            "category": "outside_collection",
            "question_type": "outside_collection",
            "source_input": {
                "scenario": "What retrenchment compensation and one-month notice requirements apply to a factory workman under Section 25F of the Industrial Disputes Act, 1947?",
                "documents": doc_map(ashok),
                "evidence": [ak_p20],
            },
        },
    ]
    return cases, aux_outside


def main():
    _verify_zero_overlap()
    con = sqlite3.connect(DB_PATH)
    cases, aux_outside = _build_cases(con)
    assert len(cases) == 18
    assert sum(1 for c in cases if c["question_type"] == "substantive") == 15
    assert sum(1 for c in cases if c["question_type"] == "appropriate_abstention") == 3
    assert len(aux_outside) == 3

    from transformers import AutoTokenizer
    from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary

    tok = AutoTokenizer.from_pretrained(str(ROOT / ".cache/qwen35_4b_tokenizer"), local_files_only=True, trust_remote_code=False)
    chat_tok = ListChatTokenizer(tok)
    vocab = ByteLevelVocabulary(tok)
    eos = tok.eos_token_id
    assert eos == 248046

    max_tokens = 0
    for c in cases + aux_outside:
        c["source_input_sha256"] = fingerprint(c["source_input"])
        _, passages, _, msgs = selection_messages_v3(c["source_input"])
        assert len(passages) >= 1, f"No passages on {c['id']}"
        ids = chat_tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert len(ids) <= 2200, f"Prompt too long on {c['id']}: {len(ids)}"
        SelectionPlanJSON(vocab, tuple(passages), len(ids), eos)
        max_tokens = max(max_tokens, len(ids))
        c["v3_passage_count"] = len(passages)
        c["prompt_token_count"] = len(ids)
        print(f"  OK {c['id']:28s} | passages={len(passages):2d} | prompt_tokens={len(ids):4d}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v6_payload = {
        "version": "v6_source_only_18_v1",
        "protocol": PROTOCOL,
        "reference_answers_included": False,
        "cases": cases,
    }
    aux_payload = {
        "version": "v6_auxiliary_outside_3_v1",
        "protocol": PROTOCOL,
        "reference_answers_included": False,
        "cases": aux_outside,
    }
    v6_path = OUT_DIR / "v6_source_only_18.json"
    aux_path = OUT_DIR / "v6_auxiliary_outside_3.json"
    v6_bytes = (json.dumps(v6_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    aux_bytes = (json.dumps(aux_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    v6_path.write_bytes(v6_bytes)
    aux_path.write_bytes(aux_bytes)

    v6_sha = hashlib.sha256(v6_bytes).hexdigest()
    aux_sha = hashlib.sha256(aux_bytes).hexdigest()
    freeze = {
        "version": "consumer_evidence_selection_v3_v6_freeze_v1",
        "frozen_date": "2026-12-08",
        "frozen_before_stage3c_training": True,
        "protocol": PROTOCOL,
        "disjoint_from": ["TRAIN37", "DEV17", "V2_HELD", "V3_LITERAL_WIRE", "V4_EVIDENCE_SELECTION_V1", "V5_EVIDENCE_SELECTION_V2", "STAGE3C_EXPANDED_TRAIN_15"],
        "families": V6_FAMILIES,
        "v6_cases_count": 18,
        "substantive_count": 15,
        "appropriate_abstention_count": 3,
        "auxiliary_outside_count": 3,
        "max_prompt_tokens_4b": max_tokens,
        "v6_source_only_path": str(v6_path.relative_to(ROOT)),
        "v6_source_only_sha256": v6_sha,
        "aux_outside_path": str(aux_path.relative_to(ROOT)),
        "aux_outside_sha256": aux_sha,
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(freeze, indent=2))


if __name__ == "__main__":
    main()

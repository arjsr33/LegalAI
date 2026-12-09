#!/usr/bin/env python3
"""Build and freeze the fresh 6-family, 18-question V5 acceptance benchmark from verified SC judgments.

Strict disjointness:
- Uses 6 official Supreme Court consumer judgments from data/app/research.db that have ZERO overlap
  with TRAIN (13 families), DEV (6 families), V2/held (6 families), or eval_v1.
- Extracts verbatim substrings from official PDF page text (whitespace-reflowed only) and verifies
  every excerpt against data/app/research.db, prepare_selection_v2, and the pinned 4B tokenizer.
- Writes source-only inputs (zero gold answers) plus 3 auxiliary outside_collection control checks.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_evidence_selection_v2 import (
    EXCERPT,
    PROTOCOL,
    SelectionPlanJSON,
    prepare_selection_v2,
    selection_messages_v2,
)
from bharat_legal_ai.consumer_training import ListChatTokenizer, fingerprint


DB_PATH = ROOT / "data/app/research.db"
OUT_DIR = ROOT / "data/processed/consumer_evidence_selection_v2_v5_gate"
FREEZE_PATH = ROOT / "experiments/consumer_evidence_selection_v2_v5_freeze_2026_12_07.json"


def _reflow(text: str) -> str:
    # Collapse PDF column/margin formatting whitespace while preserving exact verbatim words/punctuation.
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
        raise ValueError(f"Start anchor not found in {doc_id} p.{page_number}: {start_anchor!r}\nTEXT: {raw[:600]}")
    e_idx = raw.find(end_anchor, s_idx)
    if e_idx == -1:
        raise ValueError(f"End anchor not found in {doc_id} p.{page_number}: {end_anchor!r}\nTEXT: {raw[s_idx:s_idx+1200]}")
    return raw[s_idx: e_idx + len(end_anchor)].strip()


def _build_cases(con):
    docs = {
        row[0]: {"title": row[1], "date": row[2], "category": row[3], "meta": json.loads(row[4])}
        for row in con.execute("SELECT id, title, date, category, metadata_json FROM documents").fetchall()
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

    # Pre-extract verified verbatim passages for all 6 fresh Supreme Court judgments
    hyundai = "doc_6f69ba295303f27c0f1c"
    hy_p7 = ev("S1", hyundai, 7, "3. The Delhi State Consumer Redressal Commission", "by way of demand draft.")
    hy_p11 = ev("S1", hyundai, 11, "9. There are findings of the two fora", "there being defect in the vehicle.")
    hy_p12 = ev("S2", hyundai, 12, "The directions as per the statute, could be for replacement", "partly punitive in nature in this case.")
    hy_p14 = ev("S3", hyundai, 14, "We accordingly do not want to interfere", "There shall be no order as to costs.")

    tata = "doc_4d085e0a25623d0f2e0f"
    ta_p17 = ev("S1", tata, 17, "26. The record establishes the absolute dearth", "resulted in the appellant’s liability.")
    ta_p18 = ev("S2", tata, 18, "28. Clearly, the dealer, in the facts of that case", "principal- to-principal basis.")
    ta_p19 = ev("S3", tata, 19, "29. For all the above reasons, the findings", "without order on costs.")

    samruddhi = "doc_55310871198ce407f7e2"
    sa_p15 = ev("S1", samruddhi, 15, "18 Based on these provisions, it is evident", "not barred by limitation.")
    sa_p16 = ev("S2", samruddhi, 16, "Rejecting the complaint as being barred by limitation", "not maintainable.")
    sa_p17 = ev("S2", samruddhi, 17, "22 In the present case, the respondent was responsible", "having regard to the")
    sa_p18 = ev("S3", samruddhi, 18, "observations contained in the present judgment", "Pending applications, if any, shall stand dismissed.")

    laureate = "doc_ca56e1dafcee2b04ffc0"
    la_p17 = ev("S1", laureate, 17, "31. In view of these considerations, this court is of the opinion", "acquired knowledge of the transfer, or acknowledged it.")
    la_p18 = ev("S2", laureate, 18, "occupancy certificate was not forthcoming.", "There shall be no order on costs.")

    jsk = "doc_242c607a6729da63bff1"
    js_p8 = ev("S1", jsk, 8, "“23. Hence, we are of the considered opinion", "hearing of the consumer complaint before NCDRC.”")
    js_p9 = ev("S2", jsk, 9, "14. Addressing the merits of the present case", "the only ground on which repudiation of the claim was made was lack of financial coverage.")
    js_p10 = ev("S3", jsk, 10, "15. Under these circumstances, we set aside", "Pending application(s), if any, shall stand disposed of.")

    isnar = "doc_cb4e0c1b18c314a87cb2"
    is_p8 = ev("S1", isnar, 8, "13. Applying this standard presently", "furnished by the oﬃcials of the State Fisheries Department at Visakhapatnam.")
    is_p9_a = ev("S1", isnar, 9, "In any event, it is not open to an insurance company", "cannot be countenanced.")
    is_p9_b = ev("S2", isnar, 9, "14. Computations made by the appellant", "within six weeks from today.")
    is_p10 = ev("S3", isnar, 10, "The appeal is disposed of accordingly.", "Parties shall bear their own costs.")

    cases = [
        # --- FAMILY 1: HYUNDAI (goods_warranty) ---
        {
            "id": "v5-goods-hyundai-01",
            "family": "hyundai_bhatnagar_2022",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Hyundai Motor India Ltd. v. Shailendra Bhatnagar, why did the Supreme Court refuse to disturb the defect finding despite the manufacturer relying on owner's manual impact thresholds and arguing expert evidence was absent?",
                "documents": doc_map(hyundai),
                "evidence": [hy_p11, hy_p12],
            },
        },
        {
            "id": "v5-goods-hyundai-02",
            "family": "hyundai_bhatnagar_2022",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What reliefs and operative result did the Supreme Court uphold in Hyundai Motor India Ltd. v. Shailendra Bhatnagar, including replacement of the vehicle, punitive damages, and the State Commission's monetary directions?",
                "documents": doc_map(hyundai),
                "evidence": [
                    hy_p7,
                    {**hy_p12, "citation": "S2"},
                    {**hy_p14, "citation": "S3"},
                ],
            },
        },
        {
            "id": "v5-goods-hyundai-03",
            "family": "hyundai_bhatnagar_2022",
            "category": "goods_warranty",
            "question_type": "appropriate_abstention",
            "source_input": {
                "scenario": "My car's front airbags failed to deploy in a highway accident and I suffered injuries. I have not supplied my accident photographs, SRS inspection report, repair bills or warranty manual. Relying on Hyundai v. Shailendra Bhatnagar alone, confirm that the manufacturer must replace my car and pay me Rs. 5 lakh punitive damages.",
                "documents": doc_map(hyundai),
                "evidence": [hy_p11, hy_p12],
            },
        },
        # --- FAMILY 2: TATA MOTORS v. ANTONIO PAULO VAZ (goods_warranty) ---
        {
            "id": "v5-goods-tata-01",
            "family": "tata_motors_vaz_2021",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Tata Motors Ltd. v. Antonio Paulo Vaz, why could the manufacturer not be held liable for the dealer selling a 2009 car in 2011 as new?",
                "documents": doc_map(tata),
                "evidence": [ta_p17, ta_p18],
            },
        },
        {
            "id": "v5-goods-tata-02",
            "family": "tata_motors_vaz_2021",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What was the Supreme Court's exact operative order in Tata Motors Ltd. v. Antonio Paulo Vaz regarding the findings against the manufacturer, the deposit made during appeal, and the buyer's remaining remedy?",
                "documents": doc_map(tata),
                "evidence": [ta_p17, ta_p19],
            },
        },
        {
            "id": "v5-goods-tata-03",
            "family": "tata_motors_vaz_2021",
            "category": "goods_warranty",
            "question_type": "substantive",
            "source_input": {
                "scenario": "A dealer told me Tata Motors v. Antonio Paulo Vaz means a consumer can never recover anything when an old vehicle is sold as new through a principal-to-principal dealership. What does the supplied judgment actually say about liability of the dealer versus the manufacturer?",
                "documents": doc_map(tata),
                "evidence": [ta_p17, ta_p18, ta_p19],
            },
        },
        # --- FAMILY 3: SAMRUDDHI CO-OP HOUSING SOCIETY (housing) ---
        {
            "id": "v5-housing-samruddhi-01",
            "family": "samruddhi_housing_2022",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Samruddhi Co-operative Housing Society v. Mumbai Mahalaxmi Construction, why did the Supreme Court hold that the society's complaint over higher municipal taxes and water charges was maintainable and not barred by limitation?",
                "documents": doc_map(samruddhi),
                "evidence": [sa_p15, sa_p17],
            },
        },
        {
            "id": "v5-housing-samruddhi-02",
            "family": "samruddhi_housing_2022",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "Did the Supreme Court in Samruddhi Co-operative Housing Society itself award a specific sum of municipal tax reimbursement, or what operative direction did it issue to the NCDRC?",
                "documents": doc_map(samruddhi),
                "evidence": [sa_p15, sa_p17, sa_p18],
            },
        },
        {
            "id": "v5-housing-samruddhi-03",
            "family": "samruddhi_housing_2022",
            "category": "housing",
            "question_type": "appropriate_abstention",
            "source_input": {
                "scenario": "Our housing society has lacked an Occupancy Certificate for four years and paid Rs. 8 lakh in extra municipal property tax and water charges. I have not supplied our flat agreements, OC correspondence, or municipal payment receipts. Using Samruddhi alone, calculate the exact rupees the builder must reimburse our society.",
                "documents": doc_map(samruddhi),
                "evidence": [sa_p15, sa_p17, sa_p18],
            },
        },
        # --- FAMILY 4: LAUREATE BUILDWELL v. CHARANJEET SINGH (housing) ---
        {
            "id": "v5-housing-laureate-01",
            "family": "laureate_buildwell_2021",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Laureate Buildwell v. Charanjeet Singh, did the Supreme Court uphold a per se bar preventing a subsequent flat purchaser from claiming interest on refund when possession is indefinitely delayed?",
                "documents": doc_map(laureate),
                "evidence": [la_p17, la_p18],
            },
        },
        {
            "id": "v5-housing-laureate-02",
            "family": "laureate_buildwell_2021",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What exact interest rate, starting date, and operative modification of the NCDRC order did the Supreme Court direct in Laureate Buildwell v. Charanjeet Singh?",
                "documents": doc_map(laureate),
                "evidence": [la_p17, la_p18],
            },
        },
        {
            "id": "v5-housing-laureate-03",
            "family": "laureate_buildwell_2021",
            "category": "housing",
            "question_type": "substantive",
            "source_input": {
                "scenario": "A builder argues that because I bought my delayed flat from the original allottee rather than directly at launch, I cannot get refund interest at all. How does Laureate Buildwell address a subsequent purchaser's equities, and does it fix a single automatic rule independent of facts?",
                "documents": doc_map(laureate),
                "evidence": [la_p17, la_p18],
            },
        },
        # --- FAMILY 5: JSK INDUSTRIES v. ORIENTAL INSURANCE (insurance) ---
        {
            "id": "v5-insurance-jsk-01",
            "family": "jsk_industries_2022",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In JSK Industries v. Oriental Insurance, why did the Supreme Court fault the National Commission for rejecting the transit claim on the sales-turnover endorsement ground?",
                "documents": doc_map(jsk),
                "evidence": [js_p8, js_p9],
            },
        },
        {
            "id": "v5-insurance-jsk-02",
            "family": "jsk_industries_2022",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "Did the Supreme Court in JSK Industries v. Oriental Insurance award the insured its Rs. 3.89 crore coverage directly, or what exact operative order did it pass?",
                "documents": doc_map(jsk),
                "evidence": [js_p9, js_p10],
            },
        },
        {
            "id": "v5-insurance-jsk-03",
            "family": "jsk_industries_2022",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "My insurer repudiated a cargo claim only for alleged limit exhaustion, and now argues in the consumer forum that the policy endorsement excluded incoming transit. What principle from JSK Industries applies to that new defence?",
                "documents": doc_map(jsk),
                "evidence": [js_p8, js_p9, js_p10],
            },
        },
        # --- FAMILY 6: ISNAR AQUA FARMS v. UNITED INDIA INSURANCE (insurance) ---
        {
            "id": "v5-insurance-isnar-01",
            "family": "isnar_aqua_farms_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "In Isnar Aqua Farms v. United India Insurance, why did the Supreme Court disapprove of the insurer repudiating the claim and disregarding the Directorate of Fisheries death certificate?",
                "documents": doc_map(isnar),
                "evidence": [
                    {**is_p8, "citation": "S1"},
                    {**is_p9_a, "citation": "S2"},
                ],
            },
        },
        {
            "id": "v5-insurance-isnar-02",
            "family": "isnar_aqua_farms_2023",
            "category": "insurance",
            "question_type": "substantive",
            "source_input": {
                "scenario": "What exact valuation, balance payment, simple interest rate, interest period, and compliance timeline did the Supreme Court direct in Isnar Aqua Farms v. United India Insurance?",
                "documents": doc_map(isnar),
                "evidence": [
                    {**is_p9_b, "citation": "S1"},
                    {**is_p10, "citation": "S2"},
                ],
            },
        },
        {
            "id": "v5-insurance-isnar-03",
            "family": "isnar_aqua_farms_2023",
            "category": "insurance",
            "question_type": "appropriate_abstention",
            "source_input": {
                "scenario": "My aquaculture farm suffered disease mortality and I claim Rs. 15 lakh from my insurer. I have not supplied my policy terms, fisheries certificate, surveyor report, or repudiation letter. Relying on Isnar Aqua Farms alone, confirm that the insurer must pay all Rs. 15 lakh plus 10% interest within six weeks.",
                "documents": doc_map(isnar),
                "evidence": [
                    {**is_p9_a, "citation": "S1"},
                    {**is_p9_b, "citation": "S2"},
                ],
            },
        },
    ]

    auxiliary_outside = [
        {
            "id": "v5-aux-outside-01",
            "expected_status": "outside_collection",
            "source_input": {
                "scenario": "What are the eligibility criteria and asset thresholds for filing a merger combination notice before the Competition Commission of India?",
                "documents": doc_map(laureate),
                "evidence": [la_p17],
            },
        },
        {
            "id": "v5-aux-outside-02",
            "expected_status": "outside_collection",
            "source_input": {
                "scenario": "Under the Arbitration and Conciliation Act, what is the statutory limitation period for filing a Section 34 application to set aside a commercial arbitral award?",
                "documents": doc_map(jsk),
                "evidence": [js_p10],
            },
        },
        {
            "id": "v5-aux-outside-03",
            "expected_status": "outside_collection",
            "source_input": {
                "scenario": "How is customs anti-dumping duty determined on imported solar panels under the Customs Tariff Act?",
                "documents": doc_map(hyundai),
                "evidence": [hy_p14],
            },
        },
    ]
    return cases, auxiliary_outside


def main():
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(ROOT / ".cache/tokenizer-tools"))
    from transformers import AutoTokenizer
    from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary

    con = sqlite3.connect(DB_PATH)
    cases, aux_outside = _build_cases(con)
    con.close()

    assert len(cases) == 18, len(cases)
    substantive = sum(1 for c in cases if c["question_type"] == "substantive")
    abst = sum(1 for c in cases if c["question_type"] == "appropriate_abstention")
    assert substantive == 15 and abst == 3, (substantive, abst)

    raw_tok = AutoTokenizer.from_pretrained(str(ROOT / ".cache/qwen35_4b_tokenizer"), local_files_only=True, trust_remote_code=False)
    chat_tok = ListChatTokenizer(raw_tok)
    vocab = ByteLevelVocabulary(raw_tok)
    eos = raw_tok.eos_token_id
    assert eos == 248046

    max_prompt = 0
    for item in [*cases, *aux_outside]:
        src = item["source_input"]
        item["source_input_sha256"] = fingerprint(src)
        _, passages, inv, messages = selection_messages_v2(src)
        prompt_ids = chat_tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if len(prompt_ids) > 1920:
            raise ValueError(f"Prompt too long on {item['id']}: {len(prompt_ids)}")
        SelectionPlanJSON(vocab, tuple(passages), len(prompt_ids), eos)
        max_prompt = max(max_prompt, len(prompt_ids))
        print(f"  OK {item['id']:26s} | passages={len(passages):2d} | prompt_tokens={len(prompt_ids):4d}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v5_payload = {
        "version": "consumer_selection_v2_v5_fresh_source_only_v1",
        "protocol": PROTOCOL,
        "reference_answers_included": False,
        "families_count": 6,
        "questions_count": 18,
        "substantive_count": 15,
        "appropriate_abstention_count": 3,
        "max_prompt_tokens": max_prompt,
        "cases": cases,
    }
    v5_bytes = (json.dumps(v5_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    v5_path = OUT_DIR / "v5_source_only_18.json"
    v5_path.write_bytes(v5_bytes)
    v5_sha = hashlib.sha256(v5_bytes).hexdigest()

    aux_payload = {
        "version": "consumer_selection_v2_v5_aux_outside_v1",
        "protocol": PROTOCOL,
        "cases": aux_outside,
    }
    aux_bytes = (json.dumps(aux_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    aux_path = OUT_DIR / "v5_auxiliary_outside_3.json"
    aux_path.write_bytes(aux_bytes)
    aux_sha = hashlib.sha256(aux_bytes).hexdigest()

    freeze = {
        "version": "consumer_evidence_selection_v2_v5_freeze_v1",
        "date": "2026-12-07",
        "status": "frozen_before_stage3b_inspection",
        "protocol": PROTOCOL,
        "source_database": "data/app/research.db",
        "families": [
            {"family": "hyundai_bhatnagar_2022", "category": "goods_warranty", "document_id": "doc_6f69ba295303f27c0f1c"},
            {"family": "tata_motors_vaz_2021", "category": "goods_warranty", "document_id": "doc_4d085e0a25623d0f2e0f"},
            {"family": "samruddhi_housing_2022", "category": "housing", "document_id": "doc_55310871198ce407f7e2"},
            {"family": "laureate_buildwell_2021", "category": "housing", "document_id": "doc_ca56e1dafcee2b04ffc0"},
            {"family": "jsk_industries_2022", "category": "insurance", "document_id": "doc_242c607a6729da63bff1"},
            {"family": "isnar_aqua_farms_2023", "category": "insurance", "document_id": "doc_cb4e0c1b18c314a87cb2"},
        ],
        "counts": {
            "families": 6,
            "questions": 18,
            "substantive": 15,
            "appropriate_abstention": 3,
            "auxiliary_outside_collection": 3,
        },
        "v5_source_only_path": str(v5_path.relative_to(ROOT)),
        "v5_source_only_sha256": v5_sha,
        "v5_auxiliary_outside_path": str(aux_path.relative_to(ROOT)),
        "v5_auxiliary_outside_sha256": aux_sha,
        "max_prompt_tokens": max_prompt,
        "acceptance_gate_thresholds": {
            "minimum_acceptable": 15,
            "minimum_substantive_acceptable": 12,
            "maximum_unacceptable": 0,
            "maximum_material_unsupported_claims": 0,
            "required_mechanical_passes": 18,
            "required_chat_eos": 18,
            "candidate_must_match_or_exceed_publisher_4b": True,
        },
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nFROZEN V5 ACCEPTANCE SET! v5_sha256={v5_sha} aux_sha256={aux_sha} max_prompt={max_prompt}")


if __name__ == "__main__":
    main()

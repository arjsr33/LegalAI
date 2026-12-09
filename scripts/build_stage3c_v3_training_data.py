#!/usr/bin/env python3
"""Build and preflight the expanded 90-row Stage 3C v3 training dataset + 17-row v3 DEV split.

Composition (strictly disjoint from DEV17, V2-V4 reserved_evaluation_source_ids, V5, and V6):
- 37 approved base training rows from consumer_training_expansion_v2.zip (projected onto v3).
- 45 newly curated multi-passage training rows from 15 virgin official Supreme Court consumer
  judgments in data/app/research.db (3 rows per judgment: multi-paragraph reasoning/rule,
  complete operative order/relief, and warranted abstention or limited-analogy contrast).
- 8 pure-invented non-consumer outside_collection contrast rows (disjoint from DEV sanity and V6).
Total TRAIN = 90 rows (100% verified under prepare_selection_v3, render_selection_v3 exact UTF-8
replay, SelectionPlanJSON DFA token-by-token reachability, and pinned Qwen/Qwen3.5-4B tokenizer).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_comparison import decode_json
from bharat_legal_ai.consumer_evidence_selection import MAX_PASSAGES
from bharat_legal_ai.consumer_evidence_selection_v2 import prepare_selection_v2
from bharat_legal_ai.consumer_evidence_selection_v3 import (
    MAX_CONTEXT_PASSAGES,
    PROTOCOL,
    TOPIC_ORDER,
    SelectionPlanJSON,
    derive_quote_passage_ids_v3,
    prepare_selection_v3,
    render_selection_v3,
    selection_messages_v3,
)
from bharat_legal_ai.consumer_selection_v2_training import (
    EXPECTED_SOURCE_SHA256,
    VERIFIED_ABSTENTION_CONTEXT,
    infer_review_topics,
)
from bharat_legal_ai.consumer_structured_evidence import EXCERPT
from bharat_legal_ai.consumer_training import ListChatTokenizer, fingerprint


DB_PATH = ROOT / "data/app/research.db"
OUT_DIR = ROOT / "data/processed/consumer_evidence_selection_v3_stage3c"

TRAIN15_FAMILIES = {
    "imperia_patni_2020": "doc_448612550d17d7bd5fd6",
    "ireo_abhishek_2021": "doc_75b60d8ae2ceb421c4ac",
    "nbcc_trivedi_2021": "doc_b15bcb36cb7c4090b42d",
    "newtech_up_2021": "doc_97fae3c84faa171aaa83",
    "rajnesh_bptp_2025": "doc_d9be971191cef92dbf62",
    "suneja_anita_2023": "doc_b37a1bd8ddbf2c5ece17",
    "indochem_customs_2006": "doc_214107072fe33011c140",
    "laxmi_engg_1995": "doc_5ce7c0e7bdaca7a7c5f0",
    "canara_bank_2020": "doc_51a588de43b003d99bdf",
    "manmohan_nanda_2021": "doc_6ab2ddc810036c05fd92",
    "narinder_singh_2014": "doc_4258ae29ee40b233ddfd",
    "narsingh_ispat_2022": "doc_282390fc8ea2d136f33d",
    "mudit_roadways_2023": "doc_7b139964620fd692ce93",
    "jk_cement_2020": "doc_65fa5eeaa26cec250e00",
    "malana_power_2021": "doc_de79a2e9c4ce008e0846",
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
        raise ValueError(f"Start anchor not found in {doc_id} p.{page_number}: {start_anchor!r}\nTEXT: {raw[:600]}")
    e_idx = raw.find(end_anchor, s_idx)
    if e_idx == -1:
        raise ValueError(f"End anchor not found in {doc_id} p.{page_number}: {end_anchor!r}\nTEXT: {raw[s_idx:s_idx+1400]}")
    return raw[s_idx: e_idx + len(end_anchor)].strip()


def _verify_disjoint_from_all_evals():
    v5_doc = json.loads((ROOT / "experiments/consumer_evidence_selection_v2_v5_freeze_2026_12_07.json").read_text())
    v5_ids = set(v5_doc["families"].values()) if isinstance(v5_doc.get("families"), dict) else {x["document_id"] for x in v5_doc.get("families", [])}
    v6_doc = json.loads((ROOT / "experiments/consumer_evidence_selection_v3_v6_freeze_2026_12_08.json").read_text())
    v6_ids = set(v6_doc["families"].values())
    res_ids = set(json.loads((ROOT / "data/raw/consumer_next_final_reservations_v1/reservation_manifest.json").read_text())["existing_exclusion_metadata"]["reserved_evaluation_source_ids"])
    dev17_ids = {
        "doc_051c596fe01acaabb18e", "doc_079170c79493ee46f5f8", "doc_68beac2ceac5bb8ce8af",
        "doc_80940dc86bbf843be40d", "doc_bccfd16558489bfa3026", "doc_f340103d3de2d4e6a71a",
    }
    forbidden = v5_ids | v6_ids | res_ids | dev17_ids
    overlap = set(TRAIN15_FAMILIES.values()) & forbidden
    assert not overlap, f"Stage 3C TRAIN15 overlaps protected/eval sets: {overlap}"


def _map_v2_ctx_to_v3(source_input, v2_ctx_ids):
    _, v2_passages, _ = prepare_selection_v2(source_input)
    _, v3_passages, _ = prepare_selection_v3(source_input)
    mapped = []
    for pid in v2_ctx_ids:
        v2p = v2_passages[pid]
        for v3id, v3p in v3_passages.items():
            if v3p.source_id == v2p.source_id and v3p.start < v2p.end and v2p.start < v3p.end:
                if v3id not in mapped:
                    mapped.append(v3id)
                break
    return mapped[:MAX_CONTEXT_PASSAGES]


def _project_base_row_v3(row):
    source_input = decode_json(row["messages"][1]["content"])
    gold = decode_json(row["messages"][2]["content"])
    _, passages, _, prompt_messages = selection_messages_v3(source_input)
    inv_order = {pid: idx for idx, pid in enumerate(passages)}
    derived = derive_quote_passage_ids_v3(row)
    status = gold["status"]
    if status == "draft":
        pids = sorted(derived["passages"], key=lambda pid: inv_order[pid])
        topics = infer_review_topics(gold.get("missing_facts"), min_topics=0)
        plan = {"status": "draft", "passages": pids, "review_topics": topics}
    elif status == "insufficient_evidence":
        ctx = _map_v2_ctx_to_v3(source_input, VERIFIED_ABSTENTION_CONTEXT[row["id"]])
        ctx = sorted(ctx, key=lambda pid: inv_order[pid])
        topics = infer_review_topics(gold.get("missing_facts"), min_topics=1)
        plan = {"status": "insufficient_evidence", "passages": [], "context_passages": ctx, "review_topics": topics}
    else:
        raise ValueError(f"Unexpected status {status!r}")
    return _finalize_record(row["id"], row["category"], row["task"], source_input, passages, prompt_messages, plan)


def _select_passages_by_anchors(source_input, anchors, *, max_count):
    sources, passages, _ = prepare_selection_v3(source_input)
    inv_order = {pid: idx for idx, pid in enumerate(passages)}
    chosen = []
    for anchor in anchors:
        matched = None
        for pid, item in passages.items():
            txt = sources[item.source_id][EXCERPT][item.start:item.end]
            if anchor in txt:
                matched = pid
                break
        if matched is None:
            avail = [(pid, sources[it.source_id][EXCERPT][it.start:it.end][:120]) for pid, it in passages.items()]
            raise ValueError(f"Anchor {anchor!r} not found in any v3 passage! Available: {avail}")
        if matched not in chosen:
            chosen.append(matched)
    chosen.sort(key=lambda pid: inv_order[pid])
    if not 1 <= len(chosen) <= max_count:
        raise ValueError(f"Selected {len(chosen)} passages outside 1..{max_count}: {chosen}")
    return chosen


def _finalize_record(row_id, category, task, source_input, passages, prompt_messages, plan, verify_anchors=()):
    topic_order = {t: i for i, t in enumerate(TOPIC_ORDER)}
    plan = dict(plan)
    plan["review_topics"] = sorted(plan["review_topics"], key=lambda t: topic_order[t])
    assistant_json = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
    rendered = render_selection_v3(assistant_json, source_input)
    assert rendered["answer"]["status"] == plan["status"]
    if verify_anchors:
        all_quotes = " ".join(
            obs["quote"] for obs in rendered["answer"].get("observations", [])
        ) + " " + " ".join(
            ctx["quote"] for ctx in rendered["answer"].get("historical_context", [])
        )
        for anchor in verify_anchors:
            assert anchor in all_quotes, f"Anchor {anchor!r} missing from rendered output of {row_id}"
    return {
        "id": row_id,
        "category": category,
        "task": task,
        "source_input": source_input,
        "source_input_sha256": fingerprint(source_input),
        "passage_ids": list(passages),
        "target_plan": plan,
        "target_json": assistant_json,
        "messages": [*prompt_messages, {"role": "assistant", "content": assistant_json}],
    }


def _build_train15_rows(con):
    docs = {
        row[0]: {"title": row[1], "date": row[2], "category": row[3]}
        for row in con.execute("SELECT id, title, date, category FROM documents").fetchall()
    }

    def ev(citation, doc_id, page_number, start_anchor, end_anchor):
        text = _extract_verbatim(con, doc_id, page_number, start_anchor, end_anchor)
        return {"citation": citation, "document": doc_id, "kind": "judgment", "pdf_page": page_number, EXCERPT: text}

    def dm(*doc_ids):
        return {did: f"{docs[did]['title']} ({docs[did]['date']}, Supreme Court of India)" for did in doc_ids}

    def make_draft(row_id, cat, task, scenario, doc_ids, evidence, anchors, topics=()):
        norm_ev = [{**item, "citation": f"S{idx}"} for idx, item in enumerate(evidence, start=1)]
        src = {"scenario": scenario, "documents": dm(*doc_ids), "evidence": norm_ev}
        _, passages, _, msgs = selection_messages_v3(src)
        pids = _select_passages_by_anchors(src, anchors, max_count=MAX_PASSAGES)
        plan = {"status": "draft", "passages": pids, "review_topics": list(topics)}
        return _finalize_record(row_id, cat, task, src, passages, msgs, plan, verify_anchors=anchors)

    def make_abst(row_id, cat, scenario, doc_ids, evidence, ctx_anchors, topics):
        norm_ev = [{**item, "citation": f"S{idx}"} for idx, item in enumerate(evidence, start=1)]
        src = {"scenario": scenario, "documents": dm(*doc_ids), "evidence": norm_ev}
        _, passages, _, msgs = selection_messages_v3(src)
        cids = _select_passages_by_anchors(src, ctx_anchors, max_count=MAX_CONTEXT_PASSAGES)
        plan = {"status": "insufficient_evidence", "passages": [], "context_passages": cids, "review_topics": list(topics)}
        return _finalize_record(row_id, cat, "appropriate_abstention", src, passages, msgs, plan, verify_anchors=ctx_anchors)

    rows = []

    # 1. IMPERIA STRUCTURES (housing)
    d = TRAIN15_FAMILIES["imperia_patni_2020"]
    im_42 = ev("S1", d, 42, "“100. RERA is to be read harmoniously", "not the registration.")
    im_44 = ev("S2", d, 44, "Section 100 of 2019 Act is akin to Section 3", "made over to")
    im_45 = ev("S3", d, 45, "the Complainants and shall form part", "in accordance with law.")
    rows.append(make_draft(
        "v3-train-imperia-01", "housing", "reasoning_and_rule",
        "In Imperia Structures v. Anil Patni, why did RERA registration valid till 31.12.2020 not bar or defer the allottees' consumer complaints?",
        [d], [im_42, im_44],
        ["concurrent remedies", "does not mean that the entitlement", "Section 100 is enacted with an intent"],
    ))
    rows.append(make_draft(
        "v3-train-imperia-02", "housing", "operative_order",
        "What exact operative disposition, quantified litigation costs, and execution direction did the Supreme Court pass in Imperia Structures v. Anil Patni?",
        [d], [im_44, im_45],
        ["These appeals are accordingly dismissed", "Rs.50,000/-", "entitled to execute the orders"],
    ))
    rows.append(make_abst(
        "v3-train-imperia-03", "housing",
        "My builder registered the project under RERA with an extended completion date and missed my buyer-agreement handover date. I have not supplied my Builder Buyer Agreement, booking receipts, or RERA registration filing. Relying on Imperia Structures alone, guarantee that the NCDRC must award me a full refund plus Rs. 50,000 costs.",
        [d], [im_42, im_44],
        ["concurrent remedies", "Rs.50,000/-"],
        ["contract", "dates", "payments"],
    ))

    # 2. IREO GRACE REALTECH (housing)
    d = TRAIN15_FAMILIES["ireo_abhishek_2021"]
    ir_52 = ev("S1", d, 52, "(iii) The Developer made an alternate offer", "entire amount deposited by them.")
    ir_53 = ev("S2", d, 53, "The Delay Compensation specified in the Apartment", "greatly impacted the construction industry.")
    ir_54 = ev("S3", d, 54, "We think it would be in the interests of justice", "within 4 weeks will")
    ir_55 = ev("S4", d, 55, "make the Developer liable for payment of default interest", "Ordered accordingly.")
    rows.append(make_draft(
        "v3-train-ireo-01", "housing", "reasoning_and_rule",
        "In Ireo Grace Realtech v. Abhishek Khanna, why did the Supreme Court reject both the builder's Rs. 7.5 per sq. ft. delay clause and the buyers' claim for 20% compound interest, and hold allottees were not bound to accept alternate Phase 1 flats?",
        [d], [ir_52, ir_53],
        ["not bound to accept the same", "cannot be accepted as being adequate", "compound interest @ 20% p.a."],
    ))
    rows.append(make_draft(
        "v3-train-ireo-02", "housing", "operative_order",
        "What exact refund interest rate, start date, payment timeline, default interest rate, earnest-money prohibition, and hardship direction did the Supreme Court order in Ireo Grace Realtech?",
        [d], [ir_54, ir_55],
        ["9% S.I. per annum from 27.11.2018", "not deduct the Earnest Money of 20%", "within a period of 4 weeks", "12% S.I. p.a. till the payment"],
    ))
    rows.append(make_draft(
        "v3-train-ireo-03", "housing", "limited_analogy",
        "My builder failed to get an Occupation Certificate and insists I accept an alternate tower or lose 20% earnest money. What principles from Ireo Grace apply to that demand?",
        [d], [ir_52, {**ir_54, "citation": "S2"}],
        ["Occupation Certificate is not available", "not deduct the Earnest Money of 20%"],
        ["contract", "dates", "correspondence"],
    ))

    # 3. NBCC INDIA v. SHRI RAM TRIVEDI (housing)
    d = TRAIN15_FAMILIES["nbcc_trivedi_2021"]
    nb_8 = ev("S1", d, 8, "8 In adverting to the facts of this case", "light of prevailing market conditions.")
    nb_9 = ev("S2", d, 9, "10 The NCDRC has, in addition to the award", "terms of the agreement.")
    nb_10 = ev("S3", d, 10, "13 We accordingly uphold the principal findings", "having regard to the")
    nb_11 = ev("S4", d, 11, "compensation which has been granted", "Pending application, if any, stands disposed of.")
    rows.append(make_draft(
        "v3-train-nbcc-01", "housing", "reasoning_and_rule",
        "In NBCC India v. Shri Ram Trivedi, why did the Supreme Court hold Clause 20 (Rs. 2 per sq. ft.) to be an unfair trade practice, reject the builder's force majeure defence, and still disallow the separate Rs. 2,00,000 loss-of-rent award?",
        [d], [nb_8, nb_9],
        ["one-sided and constitutes an unfair trade practice", "no justification to award an additional amount of Rs 2,00,000", "no substance in the force majeure defense"],
    ))
    rows.append(make_draft(
        "v3-train-nbcc-02", "housing", "operative_order",
        "What exact modified interest rate, period, loss-of-rent modification, registration direction, and compliance timeline did the Supreme Court order in NBCC India v. Shri Ram Trivedi?",
        [d], [nb_10, nb_11],
        ["7% per annum from 1 January 2016 until 26 July 2018", "Rs 2,00,000 towards loss of rent shall stand set aside", "within a period of one month", "No order as to costs"],
    ))
    rows.append(make_abst(
        "v3-train-nbcc-03", "housing",
        "My government developer delayed possession by two years blaming contractor disputes and offers only Rs. 2 per sq. ft. I have not supplied my allotment letter, payment schedule, or handover letter. Relying on NBCC India alone, confirm I will get 7% interest from January 2016 plus Rs. 2 lakh rent reimbursement.",
        [d], [nb_8, {**nb_10, "citation": "S2"}],
        ["unfair trade practice", "7% per annum from 1 January 2016"],
        ["contract", "dates", "payments"],
    ))

    # 4. NEWTECH PROMOTERS v. STATE OF UP (housing)
    d = TRAIN15_FAMILIES["newtech_up_2021"]
    nt_90 = ev("S1", d, 90, "Question No.5 :", "no")
    nt_91 = ev("S2", d, 91, "recovery certificate for the principal amount", "speedy recovery")
    nt_92 = ev("S3", d, 92, "of the amount invested by the allottee", "Section 40(1) of the Act.")
    nt_93 = ev("S4", d, 93, "142. The upshot of the discussion", "stand disposed of.")
    rows.append(make_draft(
        "v3-train-newtech-01", "housing", "reasoning_and_rule",
        "In Newtech Promoters v. State of Uttar Pradesh, why did the Supreme Court reject the promoters' narrow reading of Section 40(1) of RERA and hold that the refundable principal amount is also recoverable as arrears of land revenue?",
        [d], [nt_91, nt_92],
        ["principal sum with interest has become a composite amount", "defeat the basic purpose of the Act", "recoverable within the ambit of Section 40(1)"],
    ))
    rows.append(make_draft(
        "v3-train-newtech-02", "housing", "operative_order",
        "What exact operative order, 30-day appeal liberty, and statutory pre-deposit condition did the Supreme Court impose in Newtech Promoters v. State of Uttar Pradesh?",
        [d], [{**nt_92, "citation": "S1"}, {**nt_93, "citation": "S2"}],
        ["recoverable within the ambit of Section 40(1)", "within 30 days from today", "proviso to Section 43(5)", "No costs."],
    ))
    rows.append(make_draft(
        "v3-train-newtech-03", "housing", "limited_analogy",
        "A builder argues that under Section 40(1) of RERA a recovery certificate can only recover interest or penalty and never the principal flat deposit. What does Newtech Promoters hold on this statutory question?",
        [d], [{**nt_91, "citation": "S1"}, {**nt_92, "citation": "S2"}],
        ["no interest in the absence of a principal amount", "recoverable within the ambit of Section 40(1)"],
        ["order", "payments"],
    ))

    # 5. RAJNESH SHARMA v. BUSINESS PARK TOWN PLANNERS (housing)
    d = TRAIN15_FAMILIES["rajnesh_bptp_2025"]
    rj_12 = ev("S1", d, 12, "10. Therefore, it cannot be said", "peculiar facts of each case.")
    rj_14 = ev("S2", d, 14, "19. Keeping in mind the overall conduct", "period of a decade,")
    rj_15 = ev("S3", d, 15, "causing harassment and anxiety", "without any order for costs.")
    rows.append(make_draft(
        "v3-train-rajnesh-01", "housing", "reasoning_and_rule",
        "In Rajnesh Sharma v. Business Park Town Planners, why did the Supreme Court reject the builder's claim that interest is always capped at 9% and justify awarding 18% interest on the facts?",
        [d], [rj_12, rj_14, rj_15],
        ["no principle of law that interest in default charged by the builder can never be granted", "charged the appellant delay compensation @ 18% p.a.", "equity and fairness demands"],
    ))
    rows.append(make_draft(
        "v3-train-rajnesh-02", "housing", "operative_order",
        "What exact substituted interest rate, refund deadline, and cost order did the Supreme Court direct in Rajnesh Sharma v. Business Park Town Planners?",
        [d], [rj_14, rj_15],
        ["increase it from 9% to 18% per annum", "within a period of two months", "partly allowed, without any order for costs"],
    ))
    rows.append(make_abst(
        "v3-train-rajnesh-03", "housing",
        "My plot developer charged me 18% interest on late instalments and delayed possession by eight years. I have not supplied my plot agreement, payment ledger, or correspondence. Using Rajnesh Sharma alone, confirm that I am automatically entitled to 18% refund interest.",
        [d], [rj_12, rj_15],
        ["What is reasonable varies from case to case", "cannot be granted to the buyer as a rule of thumb"],
        ["contract", "dates", "payments"],
    ))

    # 6. SUNEJA TOWERS v. ANITA MERCHANT (housing)
    d = TRAIN15_FAMILIES["suneja_anita_2023"]
    su_67 = ev("S1", d, 67, "27. For what has been discussed hereinabove", "balancing the equities.")
    su_68 = ev("S2", d, 68, "The relevant aspect of the matter is that the appellants", "continued beyond 08.11.2005.")
    su_69 = ev("S3", d, 69, "27.3. However, we would hasten to observe", "further payment to the respondent,")
    su_70 = ev("S4", d, 70, "whether towards refund or towards compensation", "own costs of these appeals.")
    rows.append(make_draft(
        "v3-train-suneja-01", "housing", "reasoning_and_rule",
        "In Suneja Towers v. Anita Merchant, why did the Supreme Court disapprove of awarding compound interest and fault the Consumer Fora for ignoring the builder's 08.11.2005 refund cheque?",
        [d], [su_67, su_68, su_69],
        ["disapproving the proposition of providing compound interest", "attempted to refund the said sum of Rs. 10,68,031/- on 08.11.2005", "awarding compound interest in these matters by the Fora"],
    ))
    rows.append(make_draft(
        "v3-train-suneja-02", "housing", "operative_order",
        "What exact operative order did the Supreme Court pass in Suneja Towers v. Anita Merchant regarding the Rs. 2,48,52,000 already received, any further builder liability, and appellate costs?",
        [d], [{**su_69, "citation": "S1"}, {**su_70, "citation": "S2"}],
        ["impugned orders passed by the State Commission and National Commission are disapproved", "Rs. 2,48,52,000/-", "shall not be required to make any further payment", "bear their own costs"],
    ))
    rows.append(make_draft(
        "v3-train-suneja-03", "housing", "limited_analogy",
        "A buyer cites Suneja Towers to demand compound interest from a builder in a consumer forum. What does the Supreme Court explicitly caution about reading Suneja Towers as approving compound interest?",
        [d], [{**su_68, "citation": "S1"}, {**su_69, "citation": "S2"}],
        ["in no manner to be read as approval", "stands disapproved"],
        ["contract", "payments", "order"],
    ))

    # 7. INDOCHEM ELECTRONIC v. ADDL. COLLECTOR OF CUSTOMS (goods_warranty)
    d = TRAIN15_FAMILIES["indochem_customs_2006"]
    in_9 = ev("S1", d, 9, "The Appellant had all along been aware", "warranty for an expended period.")
    in_10 = ev("S2", d, 10, "Although in terms of sub-section (3) of Section 12", "conferred upon C the Commission.")
    in_11 = ev("S3", d, 11, "that the State Commission and National Commission", "order as to costs.")
    rows.append(make_draft(
        "v3-train-indochem-01", "goods_warranty", "reasoning_and_rule",
        "In Indochem Electronic v. Addl. Collector of Customs, why could the supplier not escape liability by claiming the original warranty had expired, and how did Section 12(3) of the Sale of Goods Act affect the Commission's power to award damages equal to the price?",
        [d], [in_9, in_10],
        ["period of warranty, thus, stood extended", "too late for it now to contend", "equivalent to the price of the goods"],
    ))
    rows.append(make_draft(
        "v3-train-indochem-02", "goods_warranty", "operative_order",
        "What was the Supreme Court's operative result on jurisdiction, appeal dismissal, and costs in Indochem Electronic v. Addl. Collector of Customs?",
        [d], [in_10, in_11],
        ["specifically been conferred upon", "cannot be said to have acted without jurisdiction", "The appeal is accordingly dismissed"],
    ))
    rows.append(make_draft(
        "v3-train-indochem-03", "goods_warranty", "limited_analogy",
        "A supplier attended to persistent equipment defects even after the printed warranty ended and now argues the consumer forum cannot award refund-equivalent damages because Section 12(3) of the Sale of Goods Act bars rejection. What does Indochem Electronic hold?",
        [d], [in_9, in_10],
        ["voluntarily undertook to meet the requirements", "extent of damages cannot be equivalent to the price"],
        ["contract", "dates", "correspondence"],
    ))

    # 8. LAXMI ENGINEERING WORKS v. P.S.G. INDUSTRIAL INSTITUTE (goods_warranty)
    d = TRAIN15_FAMILIES["laxmi_engg_1995"]
    lx_21 = ev("S1", d, 21, "CONCLUSIONS: We must, therefore, hold that", "applies")
    lx_22 = ev("S2", d, 22, "to all pending proceedings.", "period of limitation prescribed for such a suit.")
    rows.append(make_draft(
        "v3-train-laxmi-01", "goods_warranty", "reasoning_and_rule",
        "In Laxmi Engineering Works v. P.S.G. Industrial Institute, what three conclusions did the Supreme Court lay down on the 1993 Amendment explanation, 'commercial purpose', and self-employment?",
        [d], [lx_21, lx_22],
        ["clarificatory in nature", "always a question of fact", "exclusively for 1 the purpose of earning his livelihood, by means of self-employment"],
    ))
    rows.append(make_draft(
        "v3-train-laxmi-02", "goods_warranty", "operative_order",
        "What exact operative order did the Supreme Court pass in Laxmi Engineering Works regarding the appeal, costs, and the appellant's civil-suit limitation remedy under Section 14 of the Limitation Act?",
        [d], [lx_22],
        ["fails and is dismissed but without costs", "Section 14 of the Limitation Act"],
    ))
    rows.append(make_abst(
        "v3-train-laxmi-03", "goods_warranty",
        "I bought a CNC lathe for my proprietorship workshop and it has defects. I have not supplied details of my business scale, number of employees, turnover, or whether I operate it personally for livelihood. Relying on Laxmi Engineering alone, confirm that I legally qualify as a 'consumer'.",
        [d], [lx_22],
        ["always a question of fact", "by means of self-employment"],
        ["finding", "contract", "payments"],
    ))

    # 9. CANARA BANK v. UNITED INDIA INSURANCE (insurance)
    d = TRAIN15_FAMILIES["canara_bank_2020"]
    cb_27 = ev("S1", d, 27, "49. In view of the aforesaid, we feel that the Bank", "rate of 12% per annum.")
    cb_29 = ev("S2", d, 29, "54. We, therefore, affirm the decision of the National Commission", "along with the E interest.")
    cb_30 = ev("S3", d, 30, "57. In view of the above, we dispose of the appeals", "Pending application(s), if any, shall also stand(s) disposed of.")
    rows.append(make_draft(
        "v3-train-canara-01", "insurance", "reasoning_and_rule",
        "In Canara Bank v. United India Insurance, why was the Bank barred from charging contractual loan interest and why did the Supreme Court affirm valuing the burnt agricultural produce by the warehouse receipts?",
        [d], [cb_27, cb_29],
        ["cannot claim interest at the contractual rate", "simple interest right from the date of grant of loan at the rate of 12%", "value of the goods as reflected in the warehouse receipts"],
    ))
    rows.append(make_draft(
        "v3-train-canara-02", "insurance", "operative_order",
        "What exact step-by-step directions, 12% interest obligations, account-filing dates, and deposit deadlines did the Supreme Court issue in Canara Bank v. United India Insurance?",
        [d], [cb_30],
        ["value of his goods to be assessed as per the rate mentioned on the warehouse receipts", "on or before 02.03.2020", "on or before 30.04.2020", "No order as to costs"],
    ))
    rows.append(make_abst(
        "v3-train-canara-03", "insurance",
        "My cold-storage agricultural produce was destroyed by fire and my bank wants contractual compound interest on my crop loan. I have not supplied my warehouse receipts, loan account statements, or policy schedule. Relying on Canara Bank alone, calculate the exact rupee payout the insurer must pay me after bank dues.",
        [d], [cb_29, cb_30],
        ["dues of the Bank till the date of fire will have to be first determined", "warehouse receipts"],
        ["contract", "payments", "dates"],
    ))

    # 10. MANMOHAN NANDA v. UNITED INDIA ASSURANCE (insurance)
    d = TRAIN15_FAMILIES["manmohan_nanda_2021"]
    mn_54 = ev("S1", d, 54, "At any rate, the appellant had in the proposal form", "suppression of any material fact by the appellant to the insurer.")
    mn_55 = ev("S2", d, 55, "68. Therefore, the respondents were not right", "repudiating the policy in question.")
    mn_56 = ev("S3", d, 56, "70. Hence in the instant case, the repudiation", "terms of Indian")
    mn_57 = ev("S4", d, 57, "Rupees, the exchange rate as it existed", "cost of litigation.")
    rows.append(make_draft(
        "v3-train-manmohan-01", "insurance", "reasoning_and_rule",
        "In Manmohan Nanda v. United India Assurance, why did the Supreme Court hold there was no suppression of material fact regarding diabetes mellitus-II and apply the contra proferentem rule against the insurer?",
        [d], [mn_54, mn_55],
        ["disclosed that he was suffering from diabetes mellitus", "no suppression of any material fact", "contra proferentem rule against it"],
    ))
    rows.append(make_draft(
        "v3-train-manmohan-02", "insurance", "operative_order",
        "What exact indemnity timeline, interest rate, US Dollar to INR exchange-rate cap, and litigation costs did the Supreme Court order in Manmohan Nanda v. United India Assurance?",
        [d], [mn_56, mn_57],
        ["within a period of one month", "6% per annum from the date of filing", "Rs.45 INR, whichever is lesser", "Rs. 1,00,000"],
    ))
    rows.append(make_draft(
        "v3-train-manmohan-03", "insurance", "limited_analogy",
        "An overseas travel mediclaim insurer issued a policy after I disclosed my diabetes and medical reports, then repudiated my cardiac emergency claim citing pre-existing complications. What principle from Manmohan Nanda applies?",
        [d], [mn_54, mn_55],
        ["within the consideration of the insurer", "contra proferentem rule"],
        ["contract", "correspondence", "finding"],
    ))

    # 11. NARINDER SINGH v. NEW INDIA ASSURANCE (insurance)
    d = TRAIN15_FAMILIES["narinder_singh_2014"]
    ns_7 = ev("S1", d, 7, "12. A bare perusal of Section 39 shows", "provisions of the Act.")
    ns_8 = ev("S2", d, 8, "13. However, according to Section 43", "liable to be dismissed.")
    rows.append(make_draft(
        "v3-train-narinder-01", "insurance", "reasoning_and_rule",
        "In Narinder Singh v. New India Assurance, why did driving a vehicle after its one-month temporary registration expired justify complete repudiation of the accident claim under Sections 39, 43, and 192 of the Motor Vehicles Act?",
        [d], [ns_7, ns_8],
        ["no person shall drive the motor vehicle in any public place without any valid registration", "expired on 11.1.2006", "fundamental breach of the F terms and conditions of policy contract"],
    ))
    rows.append(make_draft(
        "v3-train-narinder-02", "insurance", "operative_order",
        "What was the Supreme Court's holding on the State and National Commission orders and the final outcome of the appeal in Narinder Singh v. New India Assurance?",
        [d], [ns_8],
        ["fundamental breach", "do not find any infirmity in the order passed by the State Commission", "liable to be dismissed"],
    ))
    rows.append(make_draft(
        "v3-train-narinder-03", "insurance", "limited_analogy",
        "My temporary vehicle registration expired three weeks before an accident and I never applied for permanent registration or extension. Can I rely on Narinder Singh to demand non-standard settlement?",
        [d], [ns_8],
        ["neither applied" if False else "either applied for permanent registration", "fundamental breach of the F terms and conditions"],
        ["dates", "contract", "correspondence"],
    ))

    # 12. NARSINGH ISPAT v. ORIENTAL INSURANCE (insurance)
    d = TRAIN15_FAMILIES["narsingh_ispat_2022"]
    ni_8 = ev("S1", d, 8, "11. In the present case, the repudiation", "rights and liabilities H")
    ni_9 = ev("S2", d, 9, "of the parties. Therefore, the parties cannot rely", "cannot be sustained.")
    ni_10 = ev("S3", d, 10, "16. Accordingly, the impugned judgment and order", "no order as to costs.")
    rows.append(make_draft(
        "v3-train-narsingh-01", "insurance", "reasoning_and_rule",
        "In Narsingh Ispat v. Oriental Insurance, why did the Supreme Court hold that the insurer failed to discharge its burden under the terrorism exclusion clause and could not rely on penal-statute definitions?",
        [d], [ni_8, ni_9],
        ["for the insurer to show that the case falls within the purview thereof", "not discharged the burden", "cannot rely upon the definitions of A ‘terrorism’ in various penal statutes", "covers explicitly a liability arising out of the damage"],
    ))
    rows.append(make_draft(
        "v3-train-narsingh-02", "insurance", "operative_order",
        "Did the Supreme Court in Narsingh Ispat decide the final quantum directly, or what exact remand timeline, Rs. 89,00,000 deposit direction, and withdrawal liberty did it pass?",
        [d], [ni_10],
        ["restored to the file", "within four months from today", "not expressed a definitive opinion on the E quantum", "Rs.89,00,000/-", "within one month"],
    ))
    rows.append(make_abst(
        "v3-train-narsingh-03", "insurance",
        "Armed miscreants damaged my factory machinery and my insurer cited the terrorism exclusion clause. I have not supplied my policy exclusion wording, FIR, investigator report, or valuer assessment. Relying on Narsingh Ispat alone, confirm that the NCDRC must direct my insurer to deposit Rs. 89 lakh immediately.",
        [d], [ni_8, ni_10],
        ["for the insurer to show that the case falls within the purview", "not expressed a definitive opinion on the E quantum"],
        ["contract", "finding", "correspondence"],
    ))

    # 13. NEW INDIA ASSURANCE v. MUDIT ROADWAYS (insurance)
    d = TRAIN15_FAMILIES["mudit_roadways_2023"]
    mr_20 = ev("S1", d, 20, "50. Therefore, it was unequivocally declared", "well-merited.")
    mr_21 = ev("S2", d, 21, "52. Additionally, the Public Warehouse Licensing Regulations", "custodian entrusted with the goods on behalf of their clients.")
    mr_22 = ev("S3", d, 22, "56. The upshot of the above discussion", "The parties to bear their own cost.")
    rows.append(make_draft(
        "v3-train-mudit-01", "insurance", "reasoning_and_rule",
        "In New India Assurance v. M/s. Mudit Roadways, why was the exact cause of fire immaterial once the insured did not instigate it, and why did the customs-duty claim not cause unjust enrichment?",
        [d], [mr_20, mr_21, mr_22],
        ["precise cause of a ﬁre", "directly remit the said component of duty to the authorities", "cannot be attributable to any negligent act"],
    ))
    rows.append(make_draft(
        "v3-train-mudit-02", "insurance", "operative_order",
        "What exact operative order did the Supreme Court pass in New India Assurance v. M/s. Mudit Roadways regarding the appeal, direct payment of the customs-duty component, and costs?",
        [d], [mr_22],
        ["appeal of the Insurance Company deserves to be dismissed", "discharged directly to the Customs Department", "bear their own cost"],
    ))
    rows.append(make_draft(
        "v3-train-mudit-03", "insurance", "limited_analogy",
        "My warehouse insurer cites conflicting forensic reports on how a fire started even though there is no finding that I caused the fire. What principle from Mudit Roadways governs insurer liability when the precise cause of fire is disputed?",
        [d], [mr_20, mr_22],
        ["remains immaterial, provided the claimant is not the instigator", "duty to act in good faith"],
        ["finding", "contract", "correspondence"],
    ))

    # 14. ORIENTAL INSURANCE v. J.K. CEMENT WORKS (insurance)
    d = TRAIN15_FAMILIES["jk_cement_2020"]
    jk_8 = ev("S1", d, 8, "12. It is not the case of the appellant", "coal to get washed off.")
    jk_9 = ev("S2", d, 9, "14. The NCDRC in the following cases", "to the Respondent.")
    rows.append(make_draft(
        "v3-train-jkcement-01", "insurance", "reasoning_and_rule",
        "In Oriental Insurance v. M/s. J.K. Cement Works, why did the Supreme Court reject the insurer's arguments that 'flood' and 'inundation' differ and that 'flood' is restricted to an overflowing water body?",
        [d], [jk_8, jk_9],
        ["often used synonymously", "not D restricted to overflow of water bodies", "superfluous", "damage caused by heavy rainfall would not fall B beyond"],
    ))
    rows.append(make_draft(
        "v3-train-jkcement-02", "insurance", "operative_order",
        "What exact operative order and payment deadline did the Supreme Court direct in Oriental Insurance v. M/s. J.K. Cement Works?",
        [d], [jk_9],
        ["appeal stands dismissed", "within a period of eight weeks"],
    ))
    rows.append(make_abst(
        "v3-train-jkcement-03", "insurance",
        "Heavy torrential rain washed away stocked raw material at my open yard far from any river. I have not supplied my fire-and-special-perils policy schedule, surveyor report, or stock ledger. Using J.K. Cement Works alone, confirm the insurer must pay my full claim within eight weeks.",
        [d], [jk_8, jk_9],
        ["not D restricted to overflow of water bodies", "within a period of eight weeks"],
        ["contract", "finding", "payments"],
    ))

    # 15. ORIENTAL INSURANCE v. MALANA POWER (insurance)
    d = TRAIN15_FAMILIES["malana_power_2021"]
    mp_7 = ev("S1", d, 7, "10. On hearing the learned counsel on both sides", "whatever data H")
    mp_8 = ev("S2", d, 8, "was available, the respondent has made known", "material on record.")
    mp_9 = ev("S3", d, 9, "Coming A to the case on hand", "three (03) months from C today.")
    rows.append(make_draft(
        "v3-train-malana-01", "insurance", "reasoning_and_rule",
        "In Oriental Insurance v. Malana Power, why did the Supreme Court hold there was no material suppression of hydrology data, why did encashing the pro-rata premium refund cheque not bar the claim, and how did it distinguish Mahendra Construction?",
        [d], [mp_7, mp_8, mp_9],
        ["not available with the respondent and it was also made known", "not able to re-insure", "only for the period for which the insurance policy was in force", "previous policy with IFFCO-TOKIO"],
    ))
    rows.append(make_draft(
        "v3-train-malana-02", "insurance", "operative_order",
        "What exact operative order did the Supreme Court pass in Oriental Insurance v. Malana Power regarding the Rs. 1.25 crore Registry deposit, security requirement, and balance payment timeline?",
        [d], [mp_9],
        ["is dismissed", "withdraw the said amount of Rs.1.25 crores along with accrued interest", "without furnishing any security", "within a period of three (03) months"],
    ))
    rows.append(make_draft(
        "v3-train-malana-03", "insurance", "limited_analogy",
        "My insurer cancelled my policy mid-term for reinsurance reasons and refunded pro-rata premium, then argued my encashment of that cheque bars a loss that happened while the policy was active. What does Malana Power say?",
        [d], [mp_8],
        ["cancellation of policy is on the ground that they were not able to re-insure", "same will not make any difference as the claim was only for the period"],
        ["dates", "correspondence", "payments"],
    ))

    assert len(rows) == 45, f"Expected 45 train15 rows, got {len(rows)}"
    return rows


def _build_outside_collection_8():
    # 8 pure-invented non-consumer contrast rows, disjoint from DEV sanity (competition_merger, rent_control)
    # and V6 auxiliary (probate, gst, labour).
    inv_doc = {"doc_inv_contrast": "Invented Consumer Housing Order (2024, Fictional Fixture)"}
    inv_ev = [{
        "citation": "S1",
        "document": "doc_inv_contrast",
        "kind": "judgment",
        "pdf_page": 4,
        EXCERPT: (
            "11. The builder failed to obtain an occupancy certificate within the agreed 36 months. "
            "We direct refund of the deposited consideration with simple interest at 9% per annum within two months."
        ),
    }]
    prompts = [
        ("v3-train-outside-bail-01", "Under Section 482 of the BNSS / Section 438 CrPC, what factors govern anticipatory bail in an economic offence FIR involving alleged criminal breach of trust?"),
        ("v3-train-outside-tax-02", "Can an Assessing Officer reopen an income tax assessment beyond three years under Section 148A of the Income Tax Act, 1961 without fresh tangible material?"),
        ("v3-train-outside-patent-03", "What statutory grounds allow revocation of an Indian pharmaceutical patent for lack of inventive step under Section 64 of the Patents Act, 1970?"),
        ("v3-train-outside-family-04", "How do Family Courts determine permanent alimony and child custody visitation rights under Sections 25 and 26 of the Hindu Marriage Act, 1955?"),
        ("v3-train-outside-ibc-05", "Can an operational creditor challenge the commercial wisdom of the Committee of Creditors approving a resolution plan under Section 31 of the Insolvency and Bankruptcy Code, 2016?"),
        ("v3-train-outside-service-06", "Does a High Court under Article 226 interfere with inter-se seniority lists of state government officers when statutory recruitment rules prescribe quota-rota?"),
        ("v3-train-outside-ngt-07", "What is the limitation period under Section 16 of the National Green Tribunal Act, 2010 for appealing an environmental clearance granted for a mining project?"),
        ("v3-train-outside-ni138-08", "In a criminal complaint for cheque dishonour under Section 138 of the Negotiable Instruments Act, 1881, when is a non-executive director vicariously liable under Section 141?"),
    ]
    out = []
    for rid, scenario in prompts:
        src = {"scenario": scenario, "documents": inv_doc, "evidence": inv_ev}
        _, passages, _, msgs = selection_messages_v3(src)
        plan = {"status": "outside_collection", "passages": [], "review_topics": []}
        out.append(_finalize_record(rid, "outside_collection", "outside_collection", src, passages, msgs, plan))
    return out


def _verify_dfa_reachability(vocab, eos, raw_tok, chat_tok, row):
    prompt_msgs = row["messages"][:2]
    target_str = row["target_json"]
    prompt_ids = chat_tok.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    target_ids = raw_tok.encode(target_str, add_special_tokens=False) + [eos]
    dfa = SelectionPlanJSON(vocab, tuple(row["passage_ids"]), len(prompt_ids), eos)
    seq = []
    for step, tok_id in enumerate(target_ids):
        allowed = dfa.allowed_token_ids(seq)
        if tok_id not in allowed:
            raise AssertionError(
                f"Target token {tok_id} at step {step} of {row['id']} not allowed by SelectionPlanJSON! "
                f"Target={target_str!r}"
            )
        seq.append(tok_id)
    return len(prompt_ids), len(target_ids)


def main():
    _verify_disjoint_from_all_evals()
    zip_path = next(p for p in ROOT.rglob("consumer_training_expansion_v2.zip") if ".local" not in p.parts)
    actual_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_SOURCE_SHA256, f"Source zip SHA mismatch: {actual_sha}"

    with zipfile.ZipFile(zip_path) as zf:
        raw_train = [json.loads(ln) for ln in zf.read("train.jsonl").decode().splitlines() if ln.strip()]
        raw_dev = [json.loads(ln) for ln in zf.read("dev.jsonl").decode().splitlines() if ln.strip()]

    base_train_37 = [_project_base_row_v3(r) for r in raw_train]
    dev_17 = [_project_base_row_v3(r) for r in raw_dev]

    con = sqlite3.connect(DB_PATH)
    new_train_45 = _build_train15_rows(con)
    outside_8 = _build_outside_collection_8()

    all_train_90 = [*base_train_37, *new_train_45, *outside_8]
    assert len(all_train_90) == 90
    assert len(dev_17) == 17

    # Full tokenizer + token-by-token SelectionPlanJSON DFA preflight on all 90 train + 17 dev!
    from transformers import AutoTokenizer
    from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary

    raw_tok = AutoTokenizer.from_pretrained(str(ROOT / ".cache/qwen35_4b_tokenizer"), local_files_only=True, trust_remote_code=False)
    chat_tok = ListChatTokenizer(raw_tok)
    vocab = ByteLevelVocabulary(raw_tok)
    eos = raw_tok.eos_token_id
    assert eos == 248046

    max_total_train, max_total_dev = 0, 0
    for r in all_train_90:
        plen, tlen = _verify_dfa_reachability(vocab, eos, raw_tok, chat_tok, r)
        r["prompt_tokens"] = plen
        r["target_tokens"] = tlen
        max_total_train = max(max_total_train, plen + tlen)
    for r in dev_17:
        plen, tlen = _verify_dfa_reachability(vocab, eos, raw_tok, chat_tok, r)
        r["prompt_tokens"] = plen
        r["target_tokens"] = tlen
        max_total_dev = max(max_total_dev, plen + tlen)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUT_DIR / "stage3c_v3_train_90.json"
    dev_path = OUT_DIR / "stage3c_v3_dev_17.json"
    train_bytes = (json.dumps({"version": "stage3c_v3_train_90_v1", "protocol": PROTOCOL, "rows": all_train_90}, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    dev_bytes = (json.dumps({"version": "stage3c_v3_dev_17_v1", "protocol": PROTOCOL, "rows": dev_17}, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    train_path.write_bytes(train_bytes)
    dev_path.write_bytes(dev_bytes)

    route_counts = {}
    multi_3plus = 0
    for r in all_train_90:
        st = r["target_plan"]["status"]
        route_counts[st] = route_counts.get(st, 0) + 1
        if st == "draft" and len(r["target_plan"]["passages"]) >= 3:
            multi_3plus += 1

    manifest = {
        "version": "stage3c_v3_dataset_manifest_v1",
        "date": "2026-12-08",
        "protocol": PROTOCOL,
        "train_count": len(all_train_90),
        "dev_count": len(dev_17),
        "train_composition": {
            "approved_base_37": len(base_train_37),
            "virgin_15_families_45": len(new_train_45),
            "pure_invented_outside_collection_8": len(outside_8),
        },
        "train_route_counts": route_counts,
        "train_drafts_with_3plus_passages": multi_3plus,
        "max_total_tokens_train": max_total_train,
        "max_total_tokens_dev": max_total_dev,
        "all_rows_verified_token_by_token_in_SelectionPlanJSON_dfa": True,
        "disjoint_from": ["DEV17", "RES_EVAL_21_V2_V4", "V5_6_FAMILIES", "V6_6_FAMILIES"],
        "train_path": str(train_path.relative_to(ROOT)),
        "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "dev_path": str(dev_path.relative_to(ROOT)),
        "dev_sha256": hashlib.sha256(dev_bytes).hexdigest(),
    }
    manifest_path = OUT_DIR / "stage3c_v3_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

# Larger Indian datasets and a grounded LLM expansion

Research checked on 27 November 2026. The user has requested actual LLM-generated
scenario explanations and a larger Indian collection. This supersedes the earlier
classifier-only application boundary. The selected BUILD classifier and its
completed experiments remain valid, separately measured work; they do not train
the system to explain a person's legal situation.

## Recommended next increment

Add a pretrained instruction LLM as an inference component, with retrieved source
passages in its prompt. Keep the existing classifier for organising evidence.
Expand the evidence library through reviewed, source-linked judgments and dated
legislation. Training the LLM on all downloaded judgments is a separate project
and is not necessary to implement retrieval-augmented generation (RAG).

For a situation such as a broken kettle and a refused warranty repair, the new
workflow should retrieve relevant provisions/cases, explain the issues that those
sources support, identify important factual differences, and ask for missing
facts. Every supported proposition should point to an actual supplied passage.
The model must be allowed to report insufficient evidence. A retrieved case's
outcome is not a prediction of the user's outcome.

Recommended data acquisition order:

1. Public Supreme Court metadata, followed by a bounded candidate queue. The
   metadata-only download below is complete; it downloaded no judgment PDFs.
2. Review candidates for housing, goods/warranty and insurance relevance; obtain
   the first useful 100–300 additional full judgments with source/rights records.
   Preserve PDF pages/character offsets before adding them to a new corpus
   version. The 600-row discovery queue is not 600 verified consumer judgments.
3. Add a small number of relevant India Code provisions and necessary rules with
   explicit version/commencement dates. The official site has migrated from
   `indiacode.nic.in` to `indiacode.gov.in`; old links may redirect or fail.
   [Official migration notice](https://www.indiacode.nic.in/).
4. Obtain scenario-level evaluation labels from legally knowledgeable reviewers.
   Public outcome corpora do not supply that gold standard automatically.

## What each dataset actually provides

Sizes are decimal download sizes, not estimates of RAM, extracted text or search
index size. Hugging Face licence tags below describe publisher metadata and do
not erase source-specific rights/provenance obligations.
The [repository-metadata snapshot](../reports/corpus_expansion/dataset_source_snapshot.json)
retains the checked Hugging Face revisions, gate/licence metadata and file sizes;
none of those gated data files were downloaded.

| Source | Actual target/use | Size/access and terms | Recommendation |
| --- | --- | --- | --- |
| [AWS Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) | Original judgment PDFs plus structured court/date/party/case metadata; evidence library, not supervised role/answer labels | Public, no AWS account; CC BY 4.0. Live S3 listing: 77 metadata Parquet files, **48,614,001 bytes**; 77 English TAR objects, **22,697,164,800 bytes** | Best primary expansion route for page-linked RAG. Download metadata first, then relevant PDF objects/archives selectively |
| [OpenNyAI InJudgements](https://huggingface.co/datasets/opennyaiorg/InJudgements_dataset) | Judgment full text and IndianKanoon URLs; eight broad case types assigned through an act-name/search heuristic | Two Parquet files, **293,270,280 bytes**. HF gate; Apache-2.0 metadata. Selected cited cases cover 1950–2017 | CPU-practical discovery/retrieval collection. These are not consumer-role, scenario-answer or expert relevance labels; page-linked PDFs require additional source resolution |
| [ILDC](https://github.com/Exploration-Lab/CJPE/blob/main/Data/README.md) | About 35K Supreme Court cases, principally binary appeal-outcome prediction; small expert explanation resource | Author repository permits academic research and explicitly excludes commercial use. Current complete official download size/access were **not verified**; do not substitute an unverified mirror | A separate academic outcome benchmark; low priority for this scenario-explanation product |
| [NyayaAnumana classification](https://huggingface.co/datasets/L-NLProc/NyayaAnumana-Classification-Data) | Paper reports **702,945** processed cases across court levels; rejection/acceptance/partial-acceptance tasks | HF gate, Apache-2.0 metadata; repository **15.1 GB** compressed. Binary train/dev/test ZIPs alone total **8,119,631,011 bytes** | Optional later outcome research. Do not download every binary/ternary variant for RAG; the variants overlap |
| [NyayaAnumana explanation files](https://huggingface.co/datasets/L-NLProc/NyayaAnumana-Explanation-Data) | Named files are `PREDEX_TEST_3044.csv` and `Input_ILDC_54rows.csv`: explanation **test** resources | HF gate, Apache-2.0 metadata; **88,401,253 bytes** of CSVs | Inspect for a separate, preserved explanation evaluation. Do not train on these test files and then report their scores as fresh evaluation |
| [ILSIC](https://github.com/Law-AI/ilsic) | **8,127** layperson queries mapped to relevant Indian statutory references; separate court/lay comparison sets | Authors link a Google Drive dataset folder. Exact folder download size not verified. **Dataset: CC BY-NC-SA 4.0** in paper; repository software: MIT | Closer to scenario-to-statute retrieval than outcome corpora. However only **32** consumer-law queries (27 train/3 validation/2 test); inadequate as this project's consumer answer benchmark |
| [Aalap instruction dataset](https://huggingface.co/datasets/opennyaiorg/aalap_instruction_dataset) | Legal task instructions: issues, arguments, timelines, statute ingredients, summaries and other tasks; many outputs are synthetic | HF gate; **97,051,698 bytes**. Mixed per-task licences, including CC0, MIT, Apache-2.0, CC BY-NC 4.0 and other | Optional instruction-behaviour research later. Not a trusted replacement for source judgments or independent answer assessment |
| [Open India Law](https://github.com/Vaquill-AI/open-india-law) | Publisher's structured judgment chunks, legislation/regulator provisions and provenance | Publisher states data/compilation CC BY 4.0 and scripts Apache-2.0; HF currently gated. SC Parquet alone **3,761,559,020 bytes**; central legislation Parquet **26,515,484 bytes** | Possible later structured-text expansion. Verify source URLs, dates, extraction and version status; existing PDF page mappings will not transfer automatically |

ILDC's original purpose/count are documented in its
[ACL 2021 paper](https://aclanthology.org/2021.acl-long.313/).
NyayaAnumana's [COLING 2025 paper](https://aclanthology.org/2025.coling-main.738/)
describes keyword/context-based outcome labelling and removal of metadata such as
party names, dates and case numbers during preprocessing. That makes its processed
classification text a poor substitute for citable original judgments. Its
reported outcome F1 does not establish scenario-answer correctness.

The [ILSIC EACL 2026 paper](https://aclanthology.org/2026.findings-eacl.354/)
reports the dataset terms and category counts, and finds that court-only training
does not transfer reliably to layperson queries. It inconsistently reports 567
versus 569 statutory references in different sections; inspect released labels
before depending on an exact class count. Those references are not 569 separate
Acts. Dataset licensing must not be inferred from the repository's software MIT
licence.

Aalap's publisher explicitly recommends supplying authentic precedents/statutes
to the LLM and discloses missing precedent information in generated arguments.
Preserve its per-task licences and synthetic-output provenance.
[Publisher dataset card](https://huggingface.co/datasets/opennyaiorg/aalap_instruction_dataset).

## Completed public metadata acquisition

The script [download_indian_case_metadata.py](../scripts/download_indian_case_metadata.py)
downloaded **77 files / 48,614,001 bytes** into
`data/raw/indian_case_metadata/year=YYYY/metadata.parquet`.
The [source manifest](../data/raw/indian_case_metadata/source_manifest.json)
records object URLs, retrieval time, listed size, ETag, last-modified time, local
SHA-256 and attribution/rights notes. S3 ETags are retained as object metadata;
they are not treated as SHA-256 publisher checksums.

```bash
.venv/bin/python scripts/download_indian_case_metadata.py
```

This uses four concurrent requests to the public AWS bucket, not high-concurrency
scraping of court websites. An unchanged listed object with matching local size
and SHA-256 is reusable. A changed upstream object is recorded when rerun, so
preserve/version a manifest used by any completed experiment before refreshing.

The live listing is more useful for planning selective downloads than a single
stale aggregate. At this check the publisher README says about 52.24 GB, while its
`dataset_sizes.csv` totals 69.34 GB; these totals are not the same as the selected
English-TAR-only object total above. Use an explicit object list and leave space
for extracted PDFs, text, embeddings, indexes and backups.
[Publisher README](https://github.com/vanga/indian-supreme-court-judgments),
[size table](https://github.com/vanga/indian-supreme-court-judgments/blob/main/dataset_sizes.csv).

No 22.7 GB PDF archive, High Court bulk collection, NyayaAnumana ZIP or gated
Hugging Face dataset was downloaded in this step. The existing website collection,
MongoDB notes/pins/corrections and frozen ML reports are unchanged by these scripts.
Raw Parquet files are excluded from repository publication by their local
`.gitignore`; the provenance manifest is retained.

## Reproduce metadata inspection and candidate discovery

Neither the system Python nor the project environment had a Parquet reader.
PyArrow **26.0.1** was installed into the separate ignored project cache
`.cache/metadata-python`, with no dependency installation into the frozen ML
environment. The optional reader requirement is
[requirements-metadata.txt](../requirements-metadata.txt).

```bash
.venv/bin/python -m pip install --only-binary=:all: --no-deps --target .cache/metadata-python --cache-dir .cache/pip -r requirements-metadata.txt
.venv/bin/python scripts/find_consumer_case_candidates.py --limit 600
```

The discovery script checks every input size/hash, inspects actual Parquet schemas,
and searches only available title, petitioner, respondent and description fields.
It saved the [actual schema/count/filter report](../reports/corpus_expansion/metadata_candidates.json)
and an unreviewed queue at
`data/processed/corpus_expansion/consumer_candidates.jsonl`. Each candidate records
its original metadata object/hash/row index, original metadata and exact inclusion
signals. The actual run read **43,594 metadata rows** and found **1,348** rows
matching at least one discovery signal, then retained a balanced queue of **600**.
These are row counts, not verified unique judgments.

| Discovery signal | All matched rows | Included in the 600-row queue |
| --- | ---: | ---: |
| Consumer reference | 47 | 47 |
| Housing | 412 | 195 |
| Goods/warranty/manufacturer | 178 | 178 |
| Insurance | 729 | 198 |

Signals overlap, so columns do not sum to distinct row counts. The deterministic
queue alternates across signal groups, prioritises consumer references, and sorts
recorded dates chronologically. Inspection found dates use `DD-MM-YYYY`; the code
parses them rather than sorting their raw strings. All 1,348 matching rows had
parseable dates in this snapshot. There are 18 metadata columns: 76 annual objects
use string fields throughout and one has a null-only `author_judge` field.
Descriptions can contain clipped report headnotes; these must not be passed off
as judgment-body quotations or used to claim exact page evidence.

Post-run checks verified all 77 sizes/SHA-256 values, the saved filter-code hash,
the queue's 600 unreviewed statuses and chronological-date handling. PyArrow is
absent from the ML environment unless the separate cache is explicitly added to
the script's import path. The selected role model still has SHA-256
`ff6e99faa4b07b32afe1ebab0d702b8856a6067fd70e76349a2256a593564012`.

Words such as insurance, builders or a vehicle manufacturer's name are only
discovery signals. For example, insurer/vehicle-party names often retrieve
motor-accident compensation litigation rather than warranty/consumer disputes.
Missing metadata matches do not mean a case is irrelevant. Read full judgments
before accepting a candidate, assigning a category or deriving a training label.
The current queue must not silently become a gold-labelled dataset.

## Evaluation needed for actual LLM explanations

Keep role classification, source retrieval and generated-answer assessment as
three separate results. The role classifier's BUILD macro-F1 and the current
known-target retrieval score cannot be relabelled as legal-answer accuracy.

Before tuning the new answer prompt/retriever, create a small scenario protocol:

1. Prepare approximately 60 original consumer scenarios, covering all three
   matters plus missing-fact and out-of-scope situations. Group related scenarios
   by underlying factual problem/case, and split groups into development and a
   held-out evaluation set. Do not place paraphrases of one scenario in both.
2. Ask legally knowledgeable reviewers to identify relevant source passages,
   required issues, necessary qualifications/factual distinctions and unsupported
   conclusions. Preserve disagreements and the date/version of legislation.
3. Freeze model file/hash, generation settings, prompt, corpus/index version and
   retrieval settings before evaluating the held-out scenarios. Compare the same
   LLM without retrieved evidence against source-grounded generation; retain the
   non-generative evidence view as a transparent baseline.
4. Report retrieval Recall@k, claim-level citation support/correctness, invented
   case/provision rate, important issue coverage, relevant factual distinctions,
   missing-information handling and appropriate abstention. Blind reviewer order
   where feasible. Include observed latency/RAM on this actual laptop.
5. Check source IDs against an allowed retrieved list and exact quotations against
   stored source text. These mechanical checks establish provenance, not whether
   a cited passage legally supports a generated proposition; that needs substantive
   review. Do not claim automated verification solves legal correctness.

LLM-inference availability, measured speed and answer quality must be documented
after actual integration. Existing report/presentation material remains a draft
until the new Qwen/LLM chapter records what was genuinely built and evaluated.
A larger disk would not itself improve answer quality. Expand a useful reviewed
corpus and measure the new model first; this metadata step needed about 49 MB,
plus the separate optional reader cache.

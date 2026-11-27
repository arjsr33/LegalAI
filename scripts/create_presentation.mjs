#!/usr/bin/env node
/** Rebuild the editable college presentation from saved project evidence.
 * Use the bundled Node runtime. No training, search requests or dataset edits.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const RUNTIME = '/home/arjun/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const SKILL = '/home/arjun/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations';
process.env.RUNTIME_NODE_MODULES ||= path.join(RUNTIME, 'node/node_modules');
process.env.RUNTIME_NODE ||= process.execPath;
process.env.RUNTIME_PYTHON ||= path.join(RUNTIME, 'python/bin/python3');
const { FileBlob, Presentation, PresentationFile } = await import(pathToFileURL(path.join(RUNTIME, 'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')));
const { applyPresentationChartFont, finalizePresentation } = await import(pathToFileURL(path.join(SKILL, 'container_tools/artifact_tool_utils.mjs')));
const OUT = path.join(ROOT, 'output/presentation');
const BUILD = path.join(OUT, '.build');
const FINAL = path.join(OUT, 'deliverables');
const PREVIEW = path.join(OUT, 'previews');
const draft = process.argv.includes('--draft');
const withoutScreenshots = process.argv.includes('--without-screenshots');
const revision = process.argv.find(a => a.startsWith('--revision='))?.split('=')[1] || 'v1';
if (!/^[a-zA-Z0-9_-]+$/.test(revision)) throw new Error('Use a simple revision label');
await Promise.all([BUILD, FINAL, PREVIEW].map(p => fs.mkdir(p, { recursive: true })));
const json = async relative => JSON.parse(await fs.readFile(path.join(ROOT, relative), 'utf8'));
const digest = async relative => createHash('sha256').update(await fs.readFile(path.join(ROOT, relative))).digest('hex');
const exists = async relative => fs.access(path.join(ROOT, relative)).then(() => true).catch(() => false);
const metrics = await json('reports/role_v2/summary.json');
const ingestion = await json('reports/ingestion/validation.json');
const queries = await json('data/evaluation/retrieval_queries.json');
const querySha = await digest('data/evaluation/retrieval_queries.json');
const development = await json('reports/retrieval/development_v1.json');
const evaluation = await exists('reports/retrieval/evaluation_v1.json') ? await json('reports/retrieval/evaluation_v1.json') : null;
const applicationChecks = await json('reports/application/automated_checks.json');
const frontendChecks = await json('reports/application/frontend_checks.json');
const transportCheck = await json('reports/application/transport_comparison.json');
const testCount = applicationChecks.python_tests.tests_run + applicationChecks.node_tests.passed + frontendChecks.tests_passed;
if (!evaluation && !draft) throw new Error('Final export requires the saved evaluation report');
for (const report of [development, evaluation].filter(Boolean)) {
  if (report.query_set_sha256 !== querySha) throw new Error('Retrieval query hash differs from the frozen reports');
}
const shots = ['home', 'search', 'reader', 'comparison', 'packet'];
if (!draft && !withoutScreenshots) for (const name of shots) {
  if (!await exists(`output/screenshots/${name}.jpg`)) throw new Error(`Missing actual screenshot: ${name}.jpg`);
}
const FONT = 'Arial';
const C = { navy: '#142D42', teal: '#087F75', mint: '#EAF5F1', ink: '#1B3345', muted: '#536A78', pale: '#F7F9F9', line: '#D4E0E2', white: '#FFFFFF', amber: '#956121' };
const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
function text(s, value, x, y, width, height, size = 22, options = {}) {
  const shape = s.shapes.add({ geometry: 'textbox', name: options.name || value.slice(0, 45),
    position: { left: x, top: y, width, height }, fill: 'none', line: { fill: 'none', width: 0 } });
  shape.text = value;
  shape.text.style = { fontFamily: FONT, fontSize: `${size}pt`, color: options.color || C.ink,
    bold: options.bold || false, alignment: options.align || 'left', verticalAlignment: 'top', insets: 0 };
  return shape;
}
function slide(title, note, sources = []) {
  const s = p.slides.add(); s.background.fill = C.white;
  text(s, title, 64, 42, 1152, 68, 32, { bold: true });
  text(s, 'BHARAT LEGAL AI', 64, 670, 700, 24, 11, { color: C.muted });
  text(s, String(p.slides.items.length).padStart(2, '0'), 1164, 670, 52, 24, 11, { align: 'right', color: C.muted });
  s.speakerNotes.text = note + '\n\nSources:\n' + sources.join('\n');
  return s;
}
function label(s, heading, body, x, y, width, options = {}) {
  text(s, heading, x, y, width, 44, options.size || 23, { bold: true, color: C.teal });
  text(s, body, x, y + 51, width, options.height || 100, options.bodySize || 20);
}
function node(s, value, x, y, width = 234, height = 112) {
  const n = s.shapes.add({ geometry: 'rect', name: value, position: { left: x, top: y, width, height },
    fill: C.mint, line: { fill: C.teal, style: 'solid', width: 1.5 } });
  n.text = value; n.text.style = { fontFamily: FONT, fontSize: '20pt', color: C.ink,
    bold: true, alignment: 'center', verticalAlignment: 'middle', insets: 10 };
  return n;
}
function connect(s, a, b, fromSide = 'right', toSide = 'left') {
  s.shapes.connect(a, b, { kind: 'straight', fromSide, toSide,
    line: { fill: C.teal, style: 'solid', width: 2 }, tail: { type: 'arrow', width: 'med', length: 'med' } });
}
async function image(s, name, x, y, width, height) {
  const relative = `output/screenshots/${name}.jpg`;
  if (!await exists(relative)) {
    text(s, `Draft: ${name} screenshot pending`, x, y + 100, width, 100, 22, { color: C.muted }); return;
  }
  const bytes = await fs.readFile(path.join(ROOT, relative));
  s.images.add({ blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: 'image/jpeg', alt: `Actual local application ${name} view`, fit: 'contain',
    position: { left: x, top: y, width, height } });
}
function bar(s, categories, series, position, config = {}) {
  // Six decimal places are more precise than the displayed three and avoid
  // Excel's 15-significant-digit ceiling when embedding editable chart data.
  const chartSeries = series.map(row => ({ ...row, values: row.values.map(v => Number(v.toFixed(6))) }));
  const chart = s.charts.add('bar', { position, categories, series: chartSeries,
    barOptions: { direction: config.direction || 'column', grouping: 'clustered', gapWidth: 70 },
    hasLegend: series.length > 1,
    legend: { position: 'bottom', textStyle: { typeface: FONT, fontSize: '17pt', fill: C.ink } },
    chartFill: C.white, plotAreaFill: C.white,
    xAxis: { textStyle: { typeface: FONT, fontSize: `${config.axisSize || 17}pt`, fill: C.ink },
      ...(config.direction === 'bar' ? { min: 0, max: config.max || 1, numberFormatCode: config.format || '0.0', majorGridlines: { fill: C.line, width: .7 } } : { majorGridlines: null }) },
    yAxis: { textStyle: { typeface: FONT, fontSize: `${config.axisSize || 17}pt`, fill: C.ink },
      ...(config.direction === 'bar' ? { majorGridlines: null } : { min: 0, max: config.max || 1, numberFormatCode: config.format || '0.0', majorGridlines: { fill: C.line, width: .7 } }) },
    dataLabels: { showValue: true, position: 'outEnd', numberFormatCode: config.labels || '0.000',
      textStyle: { typeface: FONT, fontSize: `${config.labelSize || 17}pt`, bold: true, fill: C.ink } },
  });
  applyPresentationChartFont(chart, { fontFamily: FONT }); return chart;
}
const M = metrics.metrics;
const sourcesML = ['reports/role_v2/summary.json', 'reports/role_v2/selection.json',
  'reports/role_v2/grouped_cv.json', 'reports/role_v2/exploratory_test_results.json'];

// 1. Minimal cover with intentionally blank, editable identity fields.
{
  const s = p.slides.add(); s.background.fill = C.navy;
  text(s, 'Bharat Legal AI', 72, 122, 1100, 100, 48, { bold: true, color: C.white });
  text(s, 'Indian Consumer Dispute\nResearch Desk', 76, 242, 1060, 120, 32, { color: '#A8E4D6' });
  text(s, 'Local evidence search and reviewable machine learning', 76, 406, 1080, 90, 24, { color: C.white });
  for (const [i, title] of ['Student', 'Enrollment', 'Supervisor'].entries()) {
    const x = 76 + i * 386;
    text(s, title, x, 586, 350, 25, 14, { color: '#A8E4D6' });
    text(s, '', x, 618, 350, 45, 20, { color: C.white, name: `${title} editable identity` });
  }
  s.speakerNotes.text = 'Introduce the local research desk and the target user: a student or researcher comparing selected Indian consumer-dispute judgments. The workflow produces a packet of original evidence and notes. The college identity fields remain blank because no author or supervisor details were supplied.\n\nSource: docs/PROJECT_STATE.md; docs/IMPLEMENTATION_PLAN.md.';
}
// 2. Problem and useful workflow.
{
  const s = slide('The research task', 'A legal researcher needs to find comparable facts, inspect the court’s actual text and keep a traceable record. General assistants also support document analysis. This project’s contribution is a repeatable local workflow with saved evidence, corrections and export. ' + (withoutScreenshots ? 'This slide uses an editable workflow diagram. Browser screenshot capture was unavailable, so no earlier-interface image is presented as the React application.' : 'The image is the implemented home screen.'), ['docs/IMPLEMENTATION_PLAN.md', ...(withoutScreenshots ? ['Website/frontend/src/main.jsx'] : ['output/screenshots/home.jpg'])]);
  text(s, 'Finding a case is only the start', 64, 150, 510, 86, 27, { bold: true });
  text(s, 'Arguments, cited cases and the present court’s order can say different things.', 64, 254, 495, 112, 22);
  text(s, 'Search an issue\nInspect the source page\nCompare selected cases\nExport evidence and notes', 64, 395, 500, 205, 23, { color: C.teal });
  if (withoutScreenshots) {
    const a = node(s, 'Issue and category', 652, 165, 500, 76);
    const b = node(s, 'Original source evidence', 652, 283, 500, 76);
    const c = node(s, 'Comparison and notes', 652, 401, 500, 76);
    const d = node(s, 'Cited research packet', 652, 519, 500, 76);
    connect(s, a, b, 'bottom', 'top'); connect(s, b, c, 'bottom', 'top'); connect(s, c, d, 'bottom', 'top');
  } else await image(s, 'home', 592, 160, 624, 418);
}
// 3. Source scope, editable count chart.
{
  const s = slide('A bounded Indian consumer corpus', 'The collection contains 52 selected Supreme Court judgments, separate from BUILD supervised training data. The chart counts judgments, not a representative sample of all Indian consumer disputes. Statute snapshots have different version status. The 1986 Act is historical, RERA is an original Gazette enactment, and the 2019 Act PDF states as on 1 September 2026. Preserve source-specific terms and the unresolved BUILD licence metadata discrepancy.', ['data/dataset_inventory.json', 'data/raw/statutes/manifest.json', 'data/raw/build/source_manifest.json', 'https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/']);
  bar(s, ['Housing', 'Goods /\nwarranties', 'Insurance'], [{ name: 'Judgments', values: [18, 14, 20], fill: C.teal }],
    { left: 62, top: 170, width: 620, height: 395 }, { max: 25, format: '0', labels: '0', axisSize: 18, labelSize: 22 });
  text(s, '52 judgments', 740, 165, 460, 65, 35, { bold: true, color: C.teal });
  text(s, '3 statute references', 740, 248, 460, 54, 26, { bold: true });
  text(s, 'Consumer Protection Act 2019\nRERA 2016\nConsumer Protection Act 1986', 740, 320, 460, 145, 20);
  text(s, 'Selected snapshots with explicit version limits', 740, 498, 460, 100, 21, { color: C.muted });
}
// 4. Explicitly requested editable evidence architecture.
{
  const s = slide('Local application architecture', 'The React/Tailwind browser uses an Express gateway with Helmet. Express forwards document, retrieval and saved-model operations to the local Python service. SQLite FTS5 remains the evidence index rather than the JavaScript workspace database. The MongoDB persistence adapter stores application work separately and the health endpoint must identify its actual storage mode. A local file fallback does not establish a successful MongoDB connection. No public deployment is claimed. Connectors and nodes are editable native slide objects.', ['Website/frontend/package.json', 'Website/backend/package.json', 'Website/backend/src/app.mjs', 'bharat_legal_ai/ingestion.py', 'bharat_legal_ai/database.py', 'bharat_legal_ai/search.py', 'bharat_legal_ai/app.py', 'docs/DEPLOYMENT.md']);
  const a = node(s, 'React + Tailwind CSS\nBrowser workspace', 64, 185, 290, 124);
  const b = node(s, 'Express + Helmet\nApplication gateway', 474, 185, 310, 124);
  const c = node(s, 'Local Python service\nSearch + role model', 914, 185, 302, 124);
  connect(s, a, b); connect(s, b, c);
  const d = node(s, 'MongoDB adapter\nWorkspace persistence', 474, 420, 310, 124);
  const e = node(s, 'Saved corpus + FTS5\nCPU model artifact', 914, 420, 302, 124);
  connect(s, b, d, 'bottom', 'top'); connect(s, c, e, 'bottom', 'top');
  text(s, 'Original PDFs retain\nphysical page locations', 64, 420, 350, 115, 22);
  text(s, 'Source evidence, model predictions and review records remain distinct', 64, 594, 1152, 65, 21, { color: C.teal });
}
// 5. Original-source proof.
{
  const q = queries.queries.find(q => q.id === 'H01'); const source = q.expected_documents[0];
  const quote = source.evidence[0].source_quote.split(' The Law Commission')[0];
  const s = slide('Evidence retains its original location', `The example is a literal normalised source quotation from ${source.title}, physical PDF page 15. Whitespace normalisation applies only to this evaluation anchor. The application retains original extracted page text and exact offsets. The quotation is court text in the source, but determining its applicability to a new dispute still requires legal review. Machine offset checks do not prove perfect OCR or legal segmentation.`, ['reports/ingestion/validation.json', 'data/processed/corpus/manifest.json', source.relative_path, source.source_url]);
  text(s, '1,254 physical pages', 64, 148, 555, 58, 30, { color: C.teal, bold: true });
  text(s, '3,360 located passages', 654, 148, 562, 58, 30, { color: C.teal, bold: true });
  text(s, '“' + quote + '”', 64, 265, 1152, 175, 29);
  text(s, 'Pioneer Urban v. Govindan Raghavan\n2 April 2019, physical PDF page 15', 64, 466, 1152, 91, 21, { color: C.muted });
  text(s, 'All 55 files passed source-hash and offset checks', 64, 595, 1152, 45, 21, { bold: true });
}
// 6. Local supervised ML.
{
  const s = slide('A trained CPU model organises passages', 'The supervised task assigns one of 13 rhetorical roles to a supplied passage. The cleaned training variant has 28,010 rows in 242 retained documents, with 240 contributing labelled rows. Development contains 2,890 rows in 30 judgments. Train-only TF-IDF, context text, structure and transitions avoid neighbouring gold-label leakage. The application’s automatic chunks differ from BUILD gold spans. Use macro-F1 because role frequencies are imbalanced.', ['bharat_legal_ai/features.py', 'bharat_legal_ai/sequence.py', 'bharat_legal_ai/model.py', 'data/processed/build/preparation_report.json', 'reports/role_v2/data_audit.json']);
  label(s, 'Inputs', 'Word TF-IDF\nPrevious and next passage text\nPosition and formatting features', 64, 150, 540, { height: 155 });
  label(s, 'Prediction', 'Balanced LinearSVC, C = 1\nSequence weight 0.15, temperature 0.5\n13 reviewable rhetorical roles', 674, 150, 542, { height: 155 });
  label(s, 'Supervised data', '28,010 training spans\n2,890 development spans\nWhole judgments stay together', 64, 405, 540, { height: 150 });
  label(s, 'Laptop deployment', 'i5-6200U with about 16 GB RAM\nSaved model about 10.7 MiB\nNo GPU or generative API required', 674, 405, 542, { height: 150 });
}
// 7. Native ablation chart, using exact saved candidate data.
{
  const ids = ['svc__words__c1__ordinary', 'svc__words_context__c1__ordinary', 'svc__words_structure__c1__ordinary', 'svc__words_context_structure__c1__ordinary', 'svc__words_context_structure__c1__balanced'];
  const values = [];
  for (const id of ids) values.push((await json(`reports/role_v2/candidates/${id}.json`)).metrics.macro_f1);
  values.push(M.development.v2.macro_f1);
  const s = slide('Development experiments', 'This chart presents selected comparisons from 13 full-training candidates. The first four use ordinary LinearSVC C=1. The fifth changes to balanced class weights with the combined feature profile. The final bar adds the selected sequence decoder. Nineteen new classifier fits include six additional grouped-CV fits. All selection used development data. The full report also contains character-feature and logistic-regression comparisons.', ['reports/role_v2/candidates/', 'reports/role_v2/decoder_selection.json', 'experiments/role_v2_plan.json', ...sourcesML]);
  bar(s, ['Words', '+ context', '+ structure', '+ both', 'Balanced classes', '+ sequence decoder'],
    [{ name: 'Dev macro-F1', values, fill: C.teal }], { left: 64, top: 142, width: 1152, height: 440 },
    { direction: 'bar', max: .7, labels: '0.000', axisSize: 18, labelSize: 18 });
  text(s, 'Development macro-F1. Selected comparisons from 13 candidates.', 64, 603, 1152, 46, 19, { color: C.muted });
}
// 8. Native paired result chart with visible evaluation qualifications.
{
  const s = slide('Role classification results', 'Each bar represents macro-F1 across 13 roles on BUILD supplied annotated spans. Development guided selection. Three-fold grouped CV is an internal robustness check with whole-judgment groups. The original test was inspected after baseline v1, so the later v2 comparison is exploratory. Scores do not measure retrieval, consumer-domain segmentation or legal-answer correctness. Accuracy alone would conceal rare-role weaknesses.', sourcesML);
  bar(s, ['Development', 'Grouped CV mean', 'Reused test'], [
    { name: 'Baseline v1', values: [M.development.v1.macro_f1, M.grouped_cv.mean_fold_macro_f1.baseline, M.reused_test_exploratory.v1.macro_f1], fill: '#A3B2BC' },
    { name: 'Selected v2', values: [M.development.v2.macro_f1, M.grouped_cv.mean_fold_macro_f1.selected, M.reused_test_exploratory.v2.macro_f1], fill: C.teal },
  ], { left: 64, top: 145, width: 1152, height: 390 }, { max: 1, labels: '0.000', axisSize: 18 });
  text(s, 'Reused test: exploratory comparison on a previously inspected set', 64, 556, 1152, 42, 21, { color: C.amber, bold: true });
  text(s, 'BUILD supplied spans. Fresh consumer-domain labels remain future evaluation work.', 64, 607, 1152, 40, 19, { color: C.muted });
}
// 9. Actual evidence-search and reader screenshots.
{
  const s = slide('Search results and original pages', 'Demonstrate the actual React website. Enter delayed possession refund, filter housing, open a matching passage and inspect its physical source page. The text view highlights the exact extracted span. The Original PDF tab opens the saved source. Model roles remain reviewable and corrections preserve the model prediction. CUA DOM interaction verified search, source highlighting, correction/reset and the PDF page link. ' + (withoutScreenshots ? 'This diagram does not constitute visual screenshot proof.' : 'The slide embeds authentic React search and reader captures recovered and inspected on 27 November 2026.'), ['Website/frontend/src/main.jsx', 'bharat_legal_ai/app.py', ...(withoutScreenshots ? [] : ['output/screenshots/search.jpg', 'output/screenshots/reader.jpg'])]);
  if (withoutScreenshots) {
    const a = node(s, 'Issue query\nCategory filter', 64, 173, 290, 124);
    const b = node(s, 'Ranked passages\nCase and PDF page', 474, 173, 310, 124);
    const c = node(s, 'Source reader\nOriginal PDF', 914, 173, 302, 124);
    connect(s, a, b); connect(s, b, c);
    label(s, 'Evidence inspection', 'Exact page text and stored offsets connect a result to its original document.', 64, 365, 550, { size: 23, bodySize: 22, height: 125 });
    label(s, 'Reviewable labels', 'Human review records preserve the original model prediction.', 674, 365, 542, { size: 23, bodySize: 22, height: 125 });
    text(s, 'GUI captures unavailable: browser screenshot service failed', 64, 598, 1152, 47, 20, { color: C.muted });
    s.speakerNotes.text += '\n\nCapture limitation: this is an editable implementation workflow, not a GUI screenshot. CUA screenshot capture failed. Earlier prototype screenshots are excluded.';
  } else {
    await image(s, 'search', 64, 150, 556, 370); await image(s, 'reader', 660, 150, 556, 370);
    label(s, 'Issue search', 'Ranked passages with category and role filters', 64, 536, 556, { size: 22, bodySize: 19, height: 80 });
    label(s, 'Source inspection', 'Original text, physical page and reviewable role', 660, 536, 556, { size: 22, bodySize: 19, height: 80 });
  }
}
// 10. Actual comparison and packet screenshots.
{
  const s = slide('Comparison produces a traceable packet', 'Select two or three cases, inspect their passages grouped by predicted facts, arguments, reasoning and present-court order, and save useful passages. Comparison retains both parties’ argument roles and displays the role labels. Add notes in the research packet. Export HTML or PDF with case date, physical page, exact quotation, original source URL and label provenance. Predictions may group evidence incorrectly, so the source page remains essential. CUA DOM interaction verified two loaded comparison cases, saved passages and packet title/notes persisting after reload. ' + (withoutScreenshots ? 'Browser image capture remained unavailable.' : 'Authentic React comparison and packet captures show the implemented workflow. Three frontend tests and a rapid-navigation browser check verify that the autosave draft survives remounts.'), ['Website/frontend/src/main.jsx', 'Website/frontend/src/packetStore.js', 'reports/application/frontend_checks.json', 'Website/backend/src/app.mjs', 'Website/backend/src/workspace.mjs', 'bharat_legal_ai/app.py', ...(withoutScreenshots ? [] : ['output/screenshots/comparison.jpg', 'output/screenshots/packet.jpg'])]);
  if (withoutScreenshots) {
    const a = node(s, 'Compare cases\nInspect role groups', 64, 182, 244, 124);
    const b = node(s, 'Save passages\nOriginal quotations', 366, 182, 244, 124);
    const c = node(s, 'Research notes\nMongoDB records', 668, 182, 244, 124);
    const d = node(s, 'HTML or PDF\nSource citations', 970, 182, 246, 124);
    connect(s, a, b); connect(s, b, c); connect(s, c, d);
    text(s, 'The exported record retains the quotation, case date, physical page and original source URL.', 64, 386, 1152, 105, 27);
    text(s, 'Saved selections and review records persist separately from the trained artifact.', 64, 510, 1152, 74, 22, { color: C.teal });
    text(s, 'GUI captures unavailable: browser screenshot service failed', 64, 608, 1152, 40, 20, { color: C.muted });
    s.speakerNotes.text += '\n\nCapture limitation: native editable workflow replaces screenshots because browser capture failed. No old-interface image is presented as the React UI.';
  } else {
    await image(s, 'comparison', 64, 150, 556, 370); await image(s, 'packet', 660, 150, 556, 370);
    label(s, 'Case comparison', 'Read evidence alongside other selected cases', 64, 536, 556, { size: 22, bodySize: 19, height: 80 });
    label(s, 'Saved research packet', 'Keep quotations, notes and source citations', 660, 536, 556, { size: 22, bodySize: 19, height: 80 });
  }
}
// 11. Actual retrieval report as an editable native table.
{
  const dev = development.summary_by_split.development.overall;
  const ev = evaluation?.summary_by_split.evaluation.overall;
  const s = slide('Retrieval and application checks', 'Thirty developer-curated queries were frozen before search-rank inspection, with five development and five evaluation queries in each category. Each query has a distinct expected case with a verified PDF, hash, physical page and quotation. These are functional known-target checks, not exhaustive expert relevance labels. The evaluator deduplicates passage rankings into cases, paginates to five distinct cases, and keeps errors in the denominator. Table latency measures the original Python API on localhost:8000 including HTTP pagination/parsing. It is not browser end-to-end latency. The Express gateway repeated all 30 already inspected queries with unchanged top cases and passages. This transport regression is not a new independent evaluation. The evaluation miss concerns the 42-month apartment-possession query H04. The 56 distinct automated tests comprise 45 Python, eight real gateway/Mongo checks and three frontend autosave checks. No independent usability or consumer-domain role study is claimed.', ['data/evaluation/retrieval_queries.json', 'reports/retrieval/development_v1.json', 'reports/retrieval/evaluation_v1.json', 'reports/retrieval/express_transport_regression_v1.json', 'reports/application/transport_comparison.json', 'reports/application/automated_checks.json', 'reports/application/frontend_checks.json', 'scripts/evaluate_retrieval.py', `Frozen query-set SHA-256: ${querySha}`]);
  const fmt = v => v == null ? 'Pending' : v.toFixed(3);
  const values = [['Split', 'Queries', 'Hit@5', 'MRR@5', 'API ms'],
    ['Development', String(dev.queries), fmt(dev.known_target_case_hit_at_5), fmt(dev.known_target_case_mrr_at_5), String(Math.round(dev.latency_median_seconds * 1000))],
    ['Evaluation', ev ? String(ev.queries) : 'Pending', fmt(ev?.known_target_case_hit_at_5), fmt(ev?.known_target_case_mrr_at_5), ev ? String(Math.round(ev.latency_median_seconds * 1000)) : 'Pending']];
  const table = s.tables.add({ rows: 3, columns: 5, left: 64, top: 166, width: 1152, height: 190,
    columnWidths: [310, 190, 200, 200, 252], values });
  table.borders.assign({ fill: C.line, style: 'solid', width: 1 });
  for (let r = 0; r < 3; r++) for (let c = 0; c < 5; c++) {
    const cell = table.getCell(r, c); cell.fill = r ? C.white : C.navy;
    cell.text.style = { fontFamily: FONT, fontSize: '20pt', color: r ? C.ink : C.white, bold: r === 0, insets: 12 };
  }
  text(s, `${testCount} checks passed: ${applicationChecks.python_tests.tests_run} Python, ${applicationChecks.node_tests.passed} gateway, ${frontendChecks.tests_passed} frontend`, 64, 390, 1152, 52, 23, { bold: true, color: C.teal });
  text(s, '30 developer-curated known-target queries. Expert review remains pending.', 64, 458, 1152, 60, 21);
  text(s, `Express repeated ${transportCheck.queries} queries with unchanged top cases and passages.`, 64, 528, 1152, 60, 21);
  text(s, ev ? `Evaluation ${Math.round(ev.known_target_case_hit_at_5 * ev.queries)}/${ev.queries}. One housing miss. Median original Python API timings shown.` : 'Evaluation measurement pending', 64, 605, 1152, 45, 18, { color: C.muted });
}
// 12. Honest limits and local handoff.
{
  const s = slide('Limits and demonstration handoff', 'Close with the evidence and limitations. Keyword ranking can miss paraphrases. OCR and automatic chunk boundaries need inspection. Role scores on BUILD do not establish accuracy on consumer PDFs, and arguments/rare roles remain difficult. The corpus is selected, statutes have dated version limits, and the tool does not determine legal entitlement. Run the local demo, inspect original pages, compare cases and export evidence. Future independent labels and a task-based user study would support stronger claims.', ['docs/DEMO_SCRIPT.md', 'docs/IMPLEMENTATION_PLAN.md', 'docs/EXPERIMENT_RESULTS.md', 'data/raw/statutes/manifest.json']);
  label(s, 'Current limits', 'Selected corpus and dated statutes\nOCR and segmentation errors\nReviewable, imperfect role labels\nKeyword search can miss paraphrases', 64, 164, 548, { height: 220, bodySize: 21 });
  label(s, 'Local demonstration', 'Search a consumer-dispute issue\nInspect the original PDF page\nCompare evidence and save notes\nExport the research packet', 674, 164, 542, { height: 220, bodySize: 21 });
  text(s, 'Next evaluation: independent consumer-domain labels and real research tasks', 64, 516, 1152, 90, 24, { color: C.teal, bold: true });
}

if (p.slides.items.length !== 12) throw new Error('Expected exactly 12 slides');
const candidatePath = path.join(BUILD, `candidate_${revision}.pptx`);
await (await PresentationFile.exportPptx(p)).save(candidatePath);
async function renderAll(deck) {
  for (const [i, s] of deck.slides.items.entries()) {
    const stem = `slide-${String(i + 1).padStart(2, '0')}`;
    const png = await deck.export({ slide: s, format: 'png', scale: 1 });
    await fs.writeFile(path.join(PREVIEW, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
    const layout = await s.export({ format: 'layout' });
    await fs.writeFile(path.join(BUILD, `${stem}.layout.json`), await layout.text());
    console.log(`Rendered ${stem}`);
  }
  const montage = await deck.export({ format: 'webp', montage: true });
  await fs.writeFile(path.join(PREVIEW, 'montage.webp'), new Uint8Array(await montage.arrayBuffer()));
}
if (!draft) {
  const finalPath = path.join(FINAL, `Bharat_Legal_AI_${revision}.pptx`);
  await finalizePresentation({ workspaceDir: ROOT, candidatePath, finalPath,
    pythonExecutable: path.join(RUNTIME, 'python/bin/python3'),
    integrityValidatorPath: path.join(SKILL, 'container_tools/inspect_presentation_package_integrity.py'),
    layoutValidatorPath: path.join(SKILL, 'container_tools/inspect_presentation_layout_geometry.py'),
    layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-bullet-geometry', '--validate-heading-fit', '--require-native-table-slide', '11'],
    explicitTotalSlideCount: 12, requiredNativeTableOwnerSlides: [11], requiredNativeChartOwnerSlides: [3, 7, 8],
    materializeLiteralChartWorkbooks: true, fontPolicy: { basis: 'design', families: [FONT] },
    verifyArtifactToolImport: true, receiptPath: path.join(BUILD, `${revision}.validation.json`),
  });
  // Inspect previews from the actual final file after chart-workbook packaging.
  const finalDeck = await PresentationFile.importPptx(await FileBlob.load(finalPath));
  await renderAll(finalDeck);
  const sources = ['reports/role_v2/summary.json', 'reports/ingestion/validation.json', 'data/evaluation/retrieval_queries.json',
    'reports/retrieval/development_v1.json', 'reports/retrieval/evaluation_v1.json',
    'reports/retrieval/express_transport_regression_v1.json', 'reports/application/transport_comparison.json',
    'reports/application/automated_checks.json', 'reports/application/frontend_checks.json',
    'Website/frontend/package.json', 'Website/backend/package.json', 'Website/backend/src/app.mjs', 'Website/backend/src/workspace.mjs', 'Website/backend/src/launch.mjs',
    ...(withoutScreenshots ? [] : shots.map(n => `output/screenshots/${n}.jpg`))];
  await fs.writeFile(path.join(OUT, `source_manifest_${revision}.json`), JSON.stringify({ slides: 12,
    final_path: path.relative(ROOT, finalPath), pptx_sha256: await digest(path.relative(ROOT, finalPath)),
    sources: await Promise.all(sources.map(async source => ({ path: source, sha256: await digest(source) }))),
    native_charts: [3, 7, 8], native_tables: [11], editable_architecture: [4],
    screen_capture_status: withoutScreenshots ? 'Unavailable: browser capture failed; editable workflows replace screenshots.' : 'Actual application screenshots embedded.',
    verification_limit: 'Artifact Tool rendering and package checks do not establish an inspection in Microsoft PowerPoint.',
  }, null, 2) + '\n');
  console.log(`Final presentation: ${finalPath}`);
} else {
  await renderAll(p);
  console.log(`Private draft only: ${candidatePath}`);
}

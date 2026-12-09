/** MongoDB is the website's authoritative mutable research store. */

export const DEFAULT_TITLE = 'Consumer dispute research packet';
export const ROLES = ['ANALYSIS', 'ARG_PETITIONER', 'ARG_RESPONDENT', 'FAC', 'ISSUE', 'NONE', 'PREAMBLE', 'PRE_NOT_RELIED', 'PRE_RELIED', 'RATIO', 'RLC', 'RPC', 'STA'];

export function originalPrediction(passage) {
  // The Python index is read-only to this website. Ignore legacy SQLite edits.
  return { ...passage, role: passage.predicted_role ?? null, corrected_role: null };
}

export class MongoWorkspace {
  constructor(db) {
    this.db = db;
    this.workspaceCollection = db.collection('workspaces');
    this.pins = db.collection('pins');
    this.corrections = db.collection('corrections');
  }

  async initialize() {
    await this.workspaceCollection.updateOne({ _id: 'default' }, { $setOnInsert: {
      title: DEFAULT_TITLE, notes: '', updated_at: new Date().toISOString(),
    } }, { upsert: true });
    await this.pins.createIndex({ created_at: 1 });
  }

  async overlay(passages) {
    if (!passages.length) return [];
    const edits = await this.corrections.find({ _id: { $in: passages.map(p => p.passage_id) } }).toArray();
    const roles = new Map(edits.map(edit => [edit._id, edit.role]));
    return passages.map(passage => {
      const original = originalPrediction(passage);
      const corrected = original.region === 'judgment' ? roles.get(original.passage_id) ?? null : null;
      return { ...original, corrected_role: corrected, role: corrected ?? original.predicted_role };
    });
  }

  async workspace() {
    const data = await this.workspaceCollection.findOne({ _id: 'default' });
    const pins = await this.pins.find({}).sort({ created_at: 1, _id: 1 }).toArray();
    return { title: data.title, notes: data.notes, updated_at: data.updated_at,
      pins: await this.overlay(pins.map(pin => pin.passage)) };
  }

  async update(fields) {
    await this.workspaceCollection.updateOne({ _id: 'default' }, { $set: {
      ...fields, updated_at: new Date().toISOString(),
    } });
    return this.workspace();
  }

  async pin(passage) {
    await this.pins.updateOne({ _id: passage.passage_id }, { $setOnInsert: {
      passage: originalPrediction(passage), created_at: new Date().toISOString(),
    } }, { upsert: true });
    return this.update({});
  }

  async unpin(identifier) {
    await this.pins.deleteOne({ _id: identifier });
    return this.update({});
  }

  async correct(passage, role) {
    const old = await this.corrections.findOne({ _id: passage.passage_id });
    const at = new Date().toISOString();
    // Preserve clear operations and history in the same atomic Mongo document.
    await this.corrections.updateOne({ _id: passage.passage_id }, {
      $set: { role, updated_at: at },
      $push: { history: { previous_role: old?.role ?? null, role, at } },
    }, { upsert: true });
    return (await this.overlay([passage]))[0];
  }

  async counts() {
    return { corrections: await this.corrections.countDocuments({ role: { $ne: null } }),
      pins: await this.pins.countDocuments({}) };
  }
}

"""Local research storage with separate model predictions and human corrections."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = ROOT / "data/app/research.db"
DEFAULT_TITLE = "Consumer dispute research packet"
ROLES = tuple("ANALYSIS ARG_PETITIONER ARG_RESPONDENT FAC ISSUE NONE PREAMBLE PRE_NOT_RELIED PRE_RELIED RATIO RLC RPC STA".split())
CATEGORIES = ("housing", "goods_warranty", "insurance", "statute")
PASSAGE_COLUMNS = """p.*, d.metadata_json, pr.role AS predicted_role,
    pr.model_sha256 AS prediction_model_sha256, c.role AS corrected_role,
    COALESCE(c.role, pr.role) AS effective_role"""
PASSAGE_JOINS = """FROM passages p JOIN documents d ON d.id=p.document_id
    LEFT JOIN predictions pr ON pr.passage_id=p.id
    LEFT JOIN corrections c ON c.passage_id=p.id"""


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def document_json(row):
    document = json.loads(row["metadata_json"])
    document["pdf_url"] = f"/api/documents/{document['id']}/pdf"
    return document


def passage_json(row):
    return {"passage_id": row["id"], "document_id": row["document_id"],
            "text": row["text"], "page_number": row["page_number"],
            "start": row["start"], "end": row["end"],
            "page_start": row["page_start"], "page_end": row["page_end"],
            "ordinal": row["ordinal"], "region": row["region"],
            "role": row["effective_role"], "predicted_role": row["predicted_role"],
            "corrected_role": row["corrected_role"],
            "prediction_model_sha256": row["prediction_model_sha256"],
            "score": -float(row["rank"]) if "rank" in row.keys() else 0.0,
            "document": document_json(row)}


class ResearchStore:
    def __init__(self, path=DEFAULT_DATABASE):
        self.path = Path(path)

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self):
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS documents(
                    id TEXT PRIMARY KEY,title TEXT NOT NULL,category TEXT NOT NULL,kind TEXT,
                    date TEXT,metadata_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pages(
                    id TEXT PRIMARY KEY,document_id TEXT NOT NULL REFERENCES documents(id),
                    page_number INTEGER NOT NULL,text TEXT NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,
                    UNIQUE(document_id,page_number));
                CREATE TABLE IF NOT EXISTS passages(
                    id TEXT PRIMARY KEY,document_id TEXT NOT NULL REFERENCES documents(id),
                    page_number INTEGER NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,
                    page_start INTEGER NOT NULL,page_end INTEGER NOT NULL,text TEXT NOT NULL,
                    search_text TEXT NOT NULL,region TEXT NOT NULL,ordinal INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS passage_document ON passages(document_id,ordinal);
                CREATE INDEX IF NOT EXISTS document_filters ON documents(category,date);
                CREATE VIRTUAL TABLE IF NOT EXISTS passage_fts USING fts5(
                    passage_id UNINDEXED,document_id UNINDEXED,text,title,tokenize='porter unicode61');
                CREATE TABLE IF NOT EXISTS predictions(
                    passage_id TEXT PRIMARY KEY REFERENCES passages(id),role TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,experiment TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS corrections(
                    passage_id TEXT PRIMARY KEY REFERENCES passages(id),role TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS correction_events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,passage_id TEXT NOT NULL,
                    old_role TEXT,new_role TEXT,created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS workspace(
                    id INTEGER PRIMARY KEY CHECK(id=1),title TEXT NOT NULL,notes TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pins(
                    passage_id TEXT PRIMARY KEY REFERENCES passages(id),created_at TEXT NOT NULL);
            """)
            connection.execute("INSERT OR IGNORE INTO workspace VALUES(1,?,?,?)", (DEFAULT_TITLE, "", now()))

    def metadata(self, key, default=None):
        with self.connection() as connection:
            row = connection.execute("SELECT value_json FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put_metadata(self, key, value):
        with self.connection() as connection:
            connection.execute("INSERT INTO metadata VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                               (key, json.dumps(value, ensure_ascii=False)))

    def import_corpus(self, documents, pages, passages, fingerprint, manifest):
        """Idempotent import; a changed corpus never silently erases a workspace."""
        self.initialize()
        previous = self.metadata("corpus_fingerprint")
        if previous == fingerprint:
            return False
        with self.connection() as connection:
            user_rows = sum(connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                            for table in ("pins", "corrections", "correction_events"))
            workspace = connection.execute("SELECT title,notes FROM workspace WHERE id=1").fetchone()
            if previous and (user_rows or workspace["notes"] or workspace["title"] != DEFAULT_TITLE):
                raise ValueError("Corpus changed while research edits exist. Use a new database path to preserve the current workspace.")
            for table in ("predictions", "passage_fts", "passages", "pages", "documents"):
                connection.execute(f"DELETE FROM {table}")
            titles = {}
            for document in documents:
                if document["category"] not in CATEGORIES:
                    raise ValueError(f"Unsupported category: {document['category']}")
                titles[document["id"]] = document["title"]
                connection.execute("INSERT INTO documents VALUES(?,?,?,?,?,?)", (
                    document["id"], document["title"], document["category"], document.get("kind"),
                    document.get("date"), json.dumps(document, ensure_ascii=False)))
            connection.executemany("INSERT INTO pages VALUES(:id,:document_id,:page_number,:text,:start,:end)", pages)
            connection.executemany("""INSERT INTO passages VALUES(
                :id,:document_id,:page_number,:start,:end,:page_start,:page_end,:text,:search_text,:region,:ordinal)""", passages)
            connection.executemany("INSERT INTO passage_fts(passage_id,document_id,text,title) VALUES(?,?,?,?)",
                                   [(p["id"], p["document_id"], p["search_text"], titles[p["document_id"]]) for p in passages])
            for key, value in (("corpus_fingerprint", fingerprint), ("corpus_manifest", manifest), ("indexed_at", now())):
                connection.execute("INSERT INTO metadata VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                                   (key, json.dumps(value, ensure_ascii=False)))
        return True

    def documents(self, category=None, query=None, limit=200):
        conditions, parameters = [], []
        if category:
            conditions.append("category=?")
            parameters.append(category)
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append("title LIKE ? ESCAPE '\\'")
            parameters.append(f"%{escaped}%")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connection() as connection:
            rows = connection.execute("SELECT * FROM documents" + where + " ORDER BY date DESC,title LIMIT ?", [*parameters, limit]).fetchall()
        return [document_json(row) for row in rows]

    def document(self, identifier):
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM documents WHERE id=?", (identifier,)).fetchone()
        return document_json(row) if row else None

    def page(self, document_id, number):
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM pages WHERE document_id=? AND page_number=?", (document_id, number)).fetchone()
        return dict(row) if row else None

    def passage(self, identifier):
        with self.connection() as connection:
            row = connection.execute(f"SELECT {PASSAGE_COLUMNS} {PASSAGE_JOINS} WHERE p.id=?", (identifier,)).fetchone()
        return passage_json(row) if row else None

    def passages(self, document_id, page=None, role=None, limit=1000):
        conditions, parameters = ["p.document_id=?"], [document_id]
        if page is not None:
            conditions.append("p.page_number=?")
            parameters.append(page)
        if role:
            conditions.append("COALESCE(c.role,pr.role)=?")
            parameters.append(role)
        with self.connection() as connection:
            rows = connection.execute(f"SELECT {PASSAGE_COLUMNS} {PASSAGE_JOINS} WHERE " + " AND ".join(conditions)
                                      + " ORDER BY p.ordinal LIMIT ?", [*parameters, limit]).fetchall()
        return [passage_json(row) for row in rows]

    def stats(self):
        with self.connection() as connection:
            categories = {row[0]: row[1] for row in connection.execute("SELECT category,count(*) FROM documents GROUP BY category")}
            documents = sum(categories.values())
            passages = connection.execute("SELECT count(*) FROM passages").fetchone()[0]
            predictions = connection.execute("SELECT count(*) FROM predictions").fetchone()[0]
            corrections = connection.execute("SELECT count(*) FROM corrections").fetchone()[0]
        return {"documents": documents, "judgments": documents - categories.get("statute", 0),
                "statutes": categories.get("statute", 0), "passages": passages,
                "predictions": predictions, "corrections": corrections, "categories": categories}

    def set_predictions(self, predictions, model_sha, experiment):
        timestamp = now()
        with self.connection() as connection:
            connection.executemany("""INSERT INTO predictions VALUES(?,?,?,?,?)
                ON CONFLICT(passage_id) DO UPDATE SET role=excluded.role,model_sha256=excluded.model_sha256,
                experiment=excluded.experiment,created_at=excluded.created_at""",
                [(identifier, role, model_sha, experiment, timestamp) for identifier, role in predictions])

    def prediction_ids(self, model_sha):
        with self.connection() as connection:
            return {row[0] for row in connection.execute("SELECT passage_id FROM predictions WHERE model_sha256=?", (model_sha,))}

    def workspace(self):
        with self.connection() as connection:
            workspace = dict(connection.execute("SELECT title,notes,updated_at FROM workspace WHERE id=1").fetchone())
            rows = connection.execute(f"SELECT {PASSAGE_COLUMNS} {PASSAGE_JOINS} JOIN pins pin ON pin.passage_id=p.id ORDER BY pin.created_at,p.ordinal").fetchall()
        workspace["pins"] = [passage_json(row) for row in rows]
        return workspace

    def update_workspace(self, title=None, notes=None):
        current = self.workspace()
        with self.connection() as connection:
            connection.execute("UPDATE workspace SET title=?,notes=?,updated_at=? WHERE id=1",
                               (title if title is not None else current["title"], notes if notes is not None else current["notes"], now()))
        return self.workspace()

    def pin(self, passage_id, remove=False):
        if self.passage(passage_id) is None:
            raise KeyError("Passage not found")
        with self.connection() as connection:
            if remove:
                connection.execute("DELETE FROM pins WHERE passage_id=?", (passage_id,))
            else:
                connection.execute("INSERT OR IGNORE INTO pins VALUES(?,?)", (passage_id, now()))
            connection.execute("UPDATE workspace SET updated_at=? WHERE id=1", (now(),))
        return self.workspace()

    def correct(self, passage_id, role):
        passage = self.passage(passage_id)
        if passage is None:
            raise KeyError("Passage not found")
        if role is not None and (role not in ROLES or passage["region"] != "judgment"):
            raise ValueError("Role corrections are available only for judgment-body passages and valid role labels")
        with self.connection() as connection:
            old = passage["corrected_role"]
            if role is None:
                connection.execute("DELETE FROM corrections WHERE passage_id=?", (passage_id,))
            else:
                connection.execute("INSERT INTO corrections VALUES(?,?,?) ON CONFLICT(passage_id) DO UPDATE SET role=excluded.role,updated_at=excluded.updated_at",
                                   (passage_id, role, now()))
            connection.execute("INSERT INTO correction_events(passage_id,old_role,new_role,created_at) VALUES(?,?,?,?)", (passage_id, old, role, now()))
        return self.passage(passage_id)

"""Parameterized keyword evidence retrieval using SQLite FTS5 and BM25."""

import re

from .database import PASSAGE_COLUMNS, PASSAGE_JOINS, passage_json


STOPWORDS = frozenset("a an the and or to of in on with for by is are be was were it this that what how can do does if i we you my us our when which who from as at have has had would should could will their then than about".split())


def match_query(query):
    words = list(dict.fromkeys(word.lower() for word in re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", query, re.UNICODE)
                               if word.lower() not in STOPWORDS))[:20]
    return " OR ".join('"' + word.replace('"', '""') + '"' for word in words)


def search_passages(store, query="", category=None, date_from=None, date_to=None, role=None, limit=20, offset=0):
    expression = match_query(query)
    if query.strip() and not expression:
        return {"query": query, "total": 0, "results": []}
    conditions, parameters = [], []
    joins = PASSAGE_JOINS
    rank = "0.0"
    if expression:
        joins += " JOIN passage_fts ON passage_fts.passage_id=p.id"
        conditions.append("passage_fts MATCH ?")
        parameters.append(expression)
        rank = "bm25(passage_fts,0.0,0.0,1.0,2.0)"
    for condition, value in (("d.category=?", category), ("d.date>=?", date_from),
                             ("d.date<=?", date_to), ("COALESCE(c.role,pr.role)=?", role)):
        if value:
            conditions.append(condition)
            parameters.append(value)
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    with store.connection() as connection:
        total = connection.execute("SELECT count(*) " + joins + where, parameters).fetchone()[0]
        rows = connection.execute(f"SELECT {PASSAGE_COLUMNS},{rank} AS rank " + joins + where
                                  + " ORDER BY rank,d.date DESC,p.document_id,p.ordinal LIMIT ? OFFSET ?",
                                  [*parameters, limit, offset]).fetchall()
    return {"query": query, "total": total, "results": [passage_json(row) for row in rows]}

"""Persistent SQLite (WAL) storage for Loom trees with zero-loss legacy JSON import."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


DATA_DIR = Path(__file__).parent / "data" / "trees"
DATA_DIR.mkdir(parents=True, exist_ok=True)

_DB_LOCK = threading.RLock()
_INITIALIZED_DBS: set[str] = set()


def _safe_id(tree_id: str) -> str:
    safe_id = "".join(c for c in str(tree_id) if c.isalnum() or c in ("-", "_"))
    if not safe_id:
        raise ValueError("Invalid tree id")
    return safe_id


def _db_path() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / "inky.db"


def _connect() -> sqlite3.Connection:
    db_file = _db_path()
    conn = sqlite3.connect(str(db_file), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")

    db_key = str(db_file.resolve())
    if db_key not in _INITIALIZED_DBS:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trees (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                root_id TEXT NOT NULL,
                active_node_id TEXT NOT NULL,
                preview TEXT NOT NULL DEFAULT '',
                node_count INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nodes (
                tree_id TEXT NOT NULL,
                id TEXT NOT NULL,
                data_json TEXT NOT NULL,
                PRIMARY KEY (tree_id, id),
                FOREIGN KEY (tree_id) REFERENCES trees(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_tree ON nodes(tree_id);
            CREATE TABLE IF NOT EXISTS legacy_imports (
                filename TEXT PRIMARY KEY
            );
            """
        )
        _INITIALIZED_DBS.add(db_key)
    _import_legacy_json_files(conn)
    return conn


def _import_legacy_json_files(conn: sqlite3.Connection) -> None:
    """Import any untouched legacy *.json loom files in DATA_DIR into SQLite once.

    Original JSON files are NEVER deleted or modified so user data always has a safe backup.
    """
    json_files = list(DATA_DIR.glob("*.json"))
    if not json_files:
        return
    already = {
        row["filename"]
        for row in conn.execute("SELECT filename FROM legacy_imports").fetchall()
    }
    pending = [p for p in json_files if p.name not in already]
    if not pending:
        return

    for path in pending:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "id" not in data or "nodes" not in data:
                conn.execute(
                    "INSERT OR IGNORE INTO legacy_imports(filename) VALUES (?)",
                    (path.name,),
                )
                continue
            tid = _safe_id(data["id"])
            exists = conn.execute("SELECT 1 FROM trees WHERE id = ?", (tid,)).fetchone()
            if not exists:
                _write_full_tree(conn, tid, data, preserve_updated_at=True)
            conn.execute(
                "INSERT OR IGNORE INTO legacy_imports(filename) VALUES (?)",
                (path.name,),
            )
        except Exception:
            continue
    conn.commit()


def _extract_preview(nodes: dict[str, Any], root_id: str) -> str:
    root_node = nodes.get(root_id) if isinstance(nodes, dict) else None
    if isinstance(root_node, dict):
        return (root_node.get("text") or "")[:120]
    return ""


def _write_full_tree(
    conn: sqlite3.Connection,
    safe_tid: str,
    tree: dict[str, Any],
    *,
    preserve_updated_at: bool = False,
) -> dict[str, Any]:
    now = time.time()
    created_at = float(tree.get("createdAt") or now)
    updated_at = float(tree.get("updatedAt") or now) if preserve_updated_at else now
    tree["updatedAt"] = updated_at
    root_id = str(tree.get("rootId") or "")
    active_node_id = str(tree.get("activeNodeId") or root_id)
    title = str(tree.get("title") or "Untitled Loom")
    nodes = tree.get("nodes") or {}
    preview = _extract_preview(nodes, root_id)

    conn.execute(
        """
        INSERT INTO trees(id, title, root_id, active_node_id, preview, node_count, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            root_id = excluded.root_id,
            active_node_id = excluded.active_node_id,
            preview = excluded.preview,
            node_count = excluded.node_count,
            updated_at = excluded.updated_at
        """,
        (safe_tid, title, root_id, active_node_id, preview, len(nodes), created_at, updated_at),
    )
    conn.execute("DELETE FROM nodes WHERE tree_id = ?", (safe_tid,))
    rows = [
        (safe_tid, str(nid), json.dumps(ndata, ensure_ascii=False, separators=(",", ":")))
        for nid, ndata in nodes.items()
    ]
    if rows:
        conn.executemany(
            "INSERT INTO nodes(tree_id, id, data_json) VALUES (?, ?, ?)",
            rows,
        )
    return tree


def create_default_tree(title: str = "Untitled Loom", root_text: str = "") -> dict[str, Any]:
    now = time.time()
    tree_id = f"tree_{uuid.uuid4().hex[:10]}"
    root_id = f"node_{uuid.uuid4().hex[:10]}"
    tree = {
        "id": tree_id,
        "title": title,
        "createdAt": now,
        "updatedAt": now,
        "rootId": root_id,
        "activeNodeId": root_id,
        "nodes": {
            root_id: {
                "id": root_id,
                "parentId": None,
                "children": [],
                "text": root_text,
                "tokens": [],
                "source": "human",
                "createdAt": now,
                "bookmarked": False,
                "collapsed": False,
                "sampler": None,
                "meta": {},
            }
        },
    }
    return save_tree(tree)


def list_trees() -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT id, title, node_count, preview, created_at, updated_at
                FROM trees
                ORDER BY updated_at DESC
                """
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "nodeCount": int(r["node_count"]),
                    "preview": r["preview"],
                    "createdAt": float(r["created_at"]),
                    "updatedAt": float(r["updated_at"]),
                }
                for r in rows
            ]
        finally:
            conn.close()


def get_tree(tree_id: str) -> dict[str, Any] | None:
    try:
        safe_tid = _safe_id(tree_id)
    except ValueError:
        return None
    with _DB_LOCK:
        conn = _connect()
        try:
            trow = conn.execute(
                """
                SELECT id, title, root_id, active_node_id, created_at, updated_at
                FROM trees
                WHERE id = ?
                """,
                (safe_tid,),
            ).fetchone()
            if trow is None:
                return None
            node_rows = conn.execute(
                "SELECT id, data_json FROM nodes WHERE tree_id = ?",
                (safe_tid,),
            ).fetchall()
            nodes = {r["id"]: json.loads(r["data_json"]) for r in node_rows}
            return {
                "id": trow["id"],
                "title": trow["title"],
                "createdAt": float(trow["created_at"]),
                "updatedAt": float(trow["updated_at"]),
                "rootId": trow["root_id"],
                "activeNodeId": trow["active_node_id"],
                "nodes": nodes,
            }
        finally:
            conn.close()


def save_tree(tree: dict[str, Any]) -> dict[str, Any]:
    safe_tid = _safe_id(tree["id"])
    with _DB_LOCK:
        conn = _connect()
        try:
            _write_full_tree(conn, safe_tid, tree, preserve_updated_at=False)
            conn.commit()
            return tree
        finally:
            conn.close()


def patch_tree(
    tree_id: str,
    *,
    title: str | None = None,
    active_node_id: str | None = None,
    upsert_nodes: list[dict[str, Any]] | None = None,
    delete_node_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """Incrementally upsert/delete changed nodes in O(changed_nodes) instead of rewriting the full tree."""
    try:
        safe_tid = _safe_id(tree_id)
    except ValueError:
        return None
    with _DB_LOCK:
        conn = _connect()
        try:
            trow = conn.execute(
                "SELECT id, title, root_id, active_node_id, preview FROM trees WHERE id = ?",
                (safe_tid,),
            ).fetchone()
            if trow is None:
                return None

            root_id = trow["root_id"]
            next_title = title if title is not None else trow["title"]
            next_active = active_node_id if active_node_id is not None else trow["active_node_id"]
            next_preview = trow["preview"]

            if delete_node_ids:
                conn.executemany(
                    "DELETE FROM nodes WHERE tree_id = ? AND id = ?",
                    [(safe_tid, str(nid)) for nid in delete_node_ids],
                )

            if upsert_nodes:
                rows = []
                for nd in upsert_nodes:
                    nid = str(nd.get("id") or "")
                    if not nid:
                        continue
                    if nid == root_id:
                        next_preview = (nd.get("text") or "")[:120]
                    rows.append(
                        (
                            safe_tid,
                            nid,
                            json.dumps(nd, ensure_ascii=False, separators=(",", ":")),
                        )
                    )
                if rows:
                    conn.executemany(
                        """
                        INSERT INTO nodes(tree_id, id, data_json)
                        VALUES (?, ?, ?)
                        ON CONFLICT(tree_id, id) DO UPDATE SET data_json = excluded.data_json
                        """,
                        rows,
                    )

            now = time.time()
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM nodes WHERE tree_id = ?",
                (safe_tid,),
            ).fetchone()
            node_count = int(count_row["cnt"]) if count_row else 0

            conn.execute(
                """
                UPDATE trees
                SET title = ?, active_node_id = ?, preview = ?, node_count = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_title, next_active, next_preview, node_count, now, safe_tid),
            )
            conn.commit()
            return {
                "id": safe_tid,
                "title": next_title,
                "activeNodeId": next_active,
                "nodeCount": node_count,
                "updatedAt": now,
            }
        finally:
            conn.close()


def delete_tree(tree_id: str) -> bool:
    try:
        safe_tid = _safe_id(tree_id)
    except ValueError:
        return False
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM trees WHERE id = ?", (safe_tid,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

"""Persistent JSON storage for Loom trees."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


DATA_DIR = Path(__file__).parent / "data" / "trees"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# mtime_ns + file-size keyed summary cache so listing trees doesn't re-parse
# multi-megabyte JSON files on every Documents drawer open.
_SUMMARY_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}


def _tree_path(tree_id: str) -> Path:
    safe_id = "".join(c for c in tree_id if c.isalnum() or c in ("-", "_"))
    if not safe_id:
        raise ValueError("Invalid tree id")
    return DATA_DIR / f"{safe_id}.json"


def _build_summary(data: dict[str, Any]) -> dict[str, Any]:
    root_id = data.get("rootId")
    root_node = data.get("nodes", {}).get(root_id, {})
    return {
        "id": data["id"],
        "title": data.get("title", "Untitled Loom"),
        "nodeCount": len(data.get("nodes", {})),
        "preview": (root_node.get("text") or "")[:120],
        "createdAt": data.get("createdAt", 0),
        "updatedAt": data.get("updatedAt", 0),
    }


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
    save_tree(tree)
    return tree


def list_trees() -> list[dict[str, Any]]:
    summaries = []
    live_keys: set[str] = set()
    files = sorted(DATA_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files:
        key = str(path)
        live_keys.add(key)
        try:
            st = path.stat()
            cached = _SUMMARY_CACHE.get(key)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                summaries.append(cached[2])
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            summary = _build_summary(data)
            _SUMMARY_CACHE[key] = (st.st_mtime_ns, st.st_size, summary)
            summaries.append(summary)
        except Exception:
            continue
    for stale in list(_SUMMARY_CACHE.keys()):
        if stale not in live_keys:
            _SUMMARY_CACHE.pop(stale, None)
    return summaries


def get_tree(tree_id: str) -> dict[str, Any] | None:
    path = _tree_path(tree_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_tree(tree: dict[str, Any]) -> dict[str, Any]:
    tree["updatedAt"] = time.time()
    path = _tree_path(tree["id"])
    tmp_path = path.with_suffix(".tmp")
    # Compact JSON cuts multi-hundred-node loom files by >2x on disk and speeds parsing.
    tmp_path.write_text(
        json.dumps(tree, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp_path.replace(path)
    try:
        st = path.stat()
        _SUMMARY_CACHE[str(path)] = (st.st_mtime_ns, st.st_size, _build_summary(tree))
    except Exception:
        pass
    return tree


def delete_tree(tree_id: str) -> bool:
    path = _tree_path(tree_id)
    _SUMMARY_CACHE.pop(str(path), None)
    if path.exists():
        path.unlink()
        return True
    return False

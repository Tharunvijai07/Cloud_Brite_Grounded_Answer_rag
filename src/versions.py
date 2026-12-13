"""
versions.py — applies amendments to the base clauses, giving one version of
each clause per period.

An amendment paragraph such as
    **1.1** In §6.4.1(a), for "$120 per month" substitute "$175 per month".
is an edit, not a rule. Sending it to the LLM next to the old §6.4.1 leaves
the LLM to apply the edit itself. Instead, this module produces:

    §6.4.1 (before 1 March 2026)       valid_to   = 2026-03-01, text says $120
    §6.4.1 (as amended ..., from ...)  valid_from = 2026-03-01, text says $175

Supported edits (all three appear in Amendment No. 2026-01):
    substitute  In §X, for "OLD" substitute "NEW"
    table       In the table at §X, substitute the following — <markdown table>
    insert      After §X, insert — > **X.Y.ZA** <text>

An edit whose old text is not found raises ValueError: an amendment that no
longer matches the manual must be fixed, not silently ignored. Amendment
paragraphs that are not edits (e.g. transitional provisions) are kept as
ordinary chunks, valid from the amendment's effective date.
"""
import re
from typing import Any, Dict, List

from src.chunker import extract_cross_references
from src.dates import format_long

_CLAUSE = r"(\d+(?:\.\d+)+[A-Z]?)"
_SUBSTITUTE = re.compile(
    r'In §' + _CLAUSE + r'(?:\([a-z]\))?,\s*for "([^"]+)"(?:\s*\([^)]*\))?\s*substitute "([^"]+)"'
)
_TABLE = re.compile(r"In the table at §" + _CLAUSE + r",\s*substitute the following")
_INSERT = re.compile(r"After §" + _CLAUSE + r",\s*insert")
_INSERTED_CLAUSE = re.compile(r"^>\s*\*\*" + _CLAUSE + r"\*\*\s*(.*)$", re.MULTILINE)


def _strip_bold(text: str) -> str:
    return text.replace("**", "")


def _table_lines(text: str) -> List[str]:
    return [line for line in text.split("\n") if line.strip().startswith("|")]


def _replace_table(base_text: str, new_rows: List[str], clause_id: str) -> str:
    lines = base_text.split("\n")
    idx = [i for i, line in enumerate(lines) if line.strip().startswith("|")]
    if not idx:
        raise ValueError(f"Amendment replaces the table in §{clause_id}, but §{clause_id} has no table.")
    return "\n".join(lines[: idx[0]] + new_rows + lines[idx[-1] + 1:])


def _parse_edits(para: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Returns the edits in one amendment paragraph (empty if it is not an edit)."""
    text = para["text"]
    edits = []
    for cid, old, new in _SUBSTITUTE.findall(text):
        edits.append({"kind": "substitute", "clause": cid, "old": _strip_bold(old), "new": _strip_bold(new)})
    for cid in _TABLE.findall(text):
        edits.append({"kind": "table", "clause": cid, "rows": _table_lines(text)})
    for anchor in _INSERT.findall(text):
        for new_id, body in _INSERTED_CLAUSE.findall(text):
            edits.append({"kind": "insert", "clause": new_id, "after": anchor, "text": f"**{new_id}** {body}"})
    return edits


def apply_amendments(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Takes base and amendment chunks; returns versioned clauses plus the
    amendment paragraphs that are not edits. Every chunk gets valid_from and
    valid_to (ISO dates or None) and a version_id.
    """
    base = [dict(c) for c in chunks if c.get("doc_type") != "amendment"]
    paras = sorted(
        (dict(c) for c in chunks if c.get("doc_type") == "amendment"),
        key=lambda c: c.get("effective_date") or "",
    )
    for c in base:
        c.setdefault("valid_from", None)
        c.setdefault("valid_to", None)
        c["version_id"] = f"{c['clause_id']}@base"

    # clause_id -> its versions, oldest first
    versions: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for c in base:
        versions.setdefault(c["clause_id"], []).append(c)
        order.append(c["clause_id"])

    kept_paras = []
    for para in paras:
        edits = _parse_edits(para)
        effective = para["effective_date"]
        source = para["display_id"]  # e.g. "Amendment No. 2026-01 §1.1"
        if not edits:
            para["valid_from"], para["valid_to"] = effective, None
            para["version_id"] = para["clause_id"]
            kept_paras.append(para)
            continue

        for edit in edits:
            cid = edit["clause"]
            if edit["kind"] == "insert":
                anchor = versions.get(edit["after"], [None])[-1]
                if anchor is None:
                    raise ValueError(f"{source} inserts after §{edit['after']}, which does not exist.")
                new = {
                    **{k: anchor[k] for k in ("part", "section", "heading")},
                    "clause_id": cid,
                    "text": edit["text"],
                    "cross_references": extract_cross_references(edit["text"]),
                    "source_doc": para["source_doc"],
                }
                versions[cid] = []
                order.insert(order.index(edit["after"]) + 1, cid)
            else:
                if cid not in versions:
                    raise ValueError(f"{source} amends §{cid}, which does not exist in the manual.")
                current = versions[cid][-1]
                text = current["text"]
                if edit["kind"] == "substitute":
                    if edit["old"] not in text:
                        raise ValueError(f'{source}: "{edit["old"]}" not found in §{cid}.')
                    text = text.replace(edit["old"], edit["new"])
                else:
                    text = _replace_table(text, edit["rows"], cid)
                new = dict(current)
                new["text"] = text
                if edit["kind"] == "substitute":
                    # The chunker may use the clause's first sentence as its heading
                    new["heading"] = current.get("heading", "").replace(edit["old"], edit["new"])

            # A clause edited twice by the same amendment gets one new version
            latest = versions[cid][-1] if versions[cid] else None
            if latest is not None and latest.get("doc_type") == "amended" and latest["valid_from"] == effective:
                latest["text"] = new["text"]
                latest["heading"] = new.get("heading", latest.get("heading"))
                if source not in latest["amended_by"]:
                    latest["amended_by"].append(source)
            else:
                if latest is not None:
                    latest["valid_to"] = effective
                new.update({
                    "valid_from": effective,
                    "valid_to": None,
                    "effective_date": effective,
                    "doc_type": "amended",
                    "version_id": f"{cid}@{effective}",
                    "amended_by": [source],
                })
                versions[cid].append(new)

    # Display ids say which period each version covers
    out: List[Dict[str, Any]] = []
    for cid in order:
        for v in versions[cid]:
            if v.get("doc_type") == "amended":
                label = "inserted" if v is versions[cid][0] else "as amended"
                v["display_id"] = (
                    f"§{cid} ({label} by {', '.join(v['amended_by'])}, from {format_long(v['valid_from'])})"
                )
            elif v.get("valid_to"):
                v["display_id"] = f"§{cid} (before {format_long(v['valid_to'])})"
            out.append(v)
    return out + kept_paras

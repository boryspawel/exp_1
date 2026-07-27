#!/usr/bin/env python3
"""Deterministic, read-only export of the real tweet pilot from tweet_dataset.

This is deliberately dataset-specific: membership is the existing
``hard_relation_component`` field and quote edges are the reconstruction's
explicit ``quote_edges.csv`` records.  It never builds relations from URL,
conversation, text, author, or time heuristics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

ID_RE = re.compile(r"^[0-9]+$")
TIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (EST|EDT|UTC|GMT)$")
OFFSETS = {"EST": -5, "EDT": -4, "UTC": 0, "GMT": 0}

INVENTORY = ["relative_path", "size_bytes", "format", "compression", "delimiter", "encoding", "column_names", "row_count_or_estimate", "likely_role", "candidate_join_keys"]
COMPONENTS = ["component_id", "listed_component_size", "source_ranking_file", "selection_rule", "raw_membership_rows", "unique_tweet_ids", "exported_tweet_count", "excluded_record_count", "missing_text_count", "internal_quote_edge_count", "external_quote_count", "first_created_at", "last_created_at", "duration_seconds", "duplicate_group_count", "conflicting_duplicate_count", "export_status"]
EVENTS = ["component_id", "event_order", "tweet_id", "created_at", "created_at_raw", "text", "text_available", "author_id", "conversation_id", "language", "quote_target_id", "quote_target_internal", "external_quote_present", "relation_type", "source_file", "source_row_id"]
EDGES = ["component_id", "source_tweet_id", "target_tweet_id", "source_created_at", "target_created_at", "source_event_order", "target_event_order"]
EXCLUDED = ["component_id", "tweet_id", "source_file", "source_row_id", "reason", "details"]


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        f.write(text)
        tmp = f.name
    os.replace(tmp, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)
        tmp = f.name
    os.replace(tmp, path)


def rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def csv_profile(path: Path) -> tuple[list[str], int]:
    """Exact count with csv streaming, never materialising a data file."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        return header, sum(1 for _ in reader)


def role(path: Path, header: list[str]) -> str:
    name, cols = path.name.lower(), set(header)
    if name.startswith("top_components_hard"):
        return "hard_component_ranking"
    if name.startswith("top_components_resource"):
        return "resource_component_ranking_not_used"
    if name == "tweets_with_components.csv":
        return "hard_component_to_tweet_membership"
    if name == "tweets_ai.csv":
        return "main_tweet_table"
    if name == "quote_edges.csv":
        return "verified_quote_relations"
    if "reconstruction_summary" in name or "component_distribution" in name:
        return "reconstruction_report"
    if name in {"schema.json", "dataset_metadata.md", "file_manifest.json"}:
        return "dataset_metadata"
    if "lossy" in name:
        return "lossy_identifier_quarantine"
    return "supporting_or_unclassified"


def make_inventory(dataset: Path) -> list[dict[str, str]]:
    rows = []
    for p in sorted(x for x in dataset.rglob("*") if x.is_file()):
        suffix = "".join(p.suffixes).lower()
        fmt = "csv" if suffix.endswith(".csv") else "json" if suffix.endswith(".json") else "markdown" if suffix.endswith(".md") else "log" if suffix.endswith(".log") else "zip" if suffix.endswith(".zip") else "python" if suffix.endswith(".py") else "other"
        compression = "zip" if suffix.endswith(".zip") else "none"
        header: list[str] = []; count = ""
        delimiter = "," if fmt == "csv" else ""
        encoding = "utf-8-sig" if fmt == "csv" else "utf-8" if fmt in {"json", "markdown", "log", "python"} else ""
        if fmt == "csv":
            try:
                header, n = csv_profile(p); count = str(n)
            except (OSError, UnicodeError, csv.Error) as e:
                count = "inspection_error"; header = [f"ERROR:{type(e).__name__}"]
        keys = [c for c in header if re.search(r"(^id$|component|tweet|conversation|quote|parent|child|author|language)", c, re.I)]
        rows.append({"relative_path": rel(p, dataset), "size_bytes": str(p.stat().st_size), "format": fmt, "compression": compression, "delimiter": delimiter, "encoding": encoding, "column_names": json.dumps(header, ensure_ascii=False), "row_count_or_estimate": count, "likely_role": role(p, header), "candidate_join_keys": json.dumps(keys)})
    return rows


def parse_time(raw: str) -> str | None:
    m = TIME_RE.fullmatch(raw.strip())
    if not m:
        return None
    # Offset comes solely from the literal zone token in created_at; no zone is guessed.
    dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=OFFSETS[m.group(2)])))
    return dt.isoformat()


def nonempty(v: str | None) -> bool:
    return v is not None and v.strip() not in {"", "NA", "N/A", "null", "None"}


def excluded(rows: list[dict[str, str]], component: str, tweet: str, source: str, row: str, reason: str, details: str) -> None:
    rows.append({"component_id": component, "tweet_id": tweet, "source_file": source, "source_row_id": row, "reason": reason, "details": details})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--hard-components-file", type=Path)
    ap.add_argument("--min-component-size", type=int, default=10)
    ap.add_argument("--max-component-size", type=lambda v: None if v.lower() == "none" else int(v), default=50)
    args = ap.parse_args()
    dataset = args.dataset_root.resolve(); out = args.output_dir.resolve()
    if not dataset.is_dir():
        raise SystemExit(f"dataset root is not a directory: {dataset}")

    inventory = make_inventory(dataset)
    rank_candidates = sorted(dataset.glob("top_components_hard*.csv"))
    if not rank_candidates:
        rank_candidates = sorted(dataset.rglob("top_components_hard*.csv"))
    rank = args.hard_components_file.resolve() if args.hard_components_file else None
    if rank is None:
        if len(rank_candidates) != 1:
            raise SystemExit(f"expected exactly one hard ranking below {dataset}; found {len(rank_candidates)}")
        rank = rank_candidates[0]
    membership = dataset / "output/components_with_resources_safe/tweets_with_components.csv"
    tweets = dataset / "tweets_ai.csv"
    quote_edges = dataset / "output/components_with_resources_safe/quote_edges.csv"
    for p in (rank, membership, tweets, quote_edges):
        if not p.is_file():
            raise SystemExit(f"required verified source is unavailable: {p}")

    if args.min_component_size < 1 or (args.max_component_size is not None and args.max_component_size < args.min_component_size): raise SystemExit("invalid component-size bounds")
    selection = f"hard ranking: tweet_count >= {args.min_component_size}" + (f" and <= {args.max_component_size}" if args.max_component_size is not None else "")
    cohort: dict[str, int] = {}
    with rank.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cid, size = (r.get("component_id") or "").strip(), (r.get("tweet_count") or "").strip()
            if not cid or not size.isdigit():
                raise SystemExit("hard ranking schema must provide textual component_id and integer tweet_count")
            n = int(size)
            if n >= args.min_component_size and (args.max_component_size is None or n <= args.max_component_size): cohort[cid] = n
    if not cohort:
        raise SystemExit("hard ranking contains no components in the requested 10..50 cohort")

    raw_rows = defaultdict(int); member_ids: dict[str, set[str]] = defaultdict(set); membership_component: dict[str, str] = {}
    ex: list[dict[str, str]] = []
    msource = rel(membership, dataset)
    with membership.open("r", encoding="utf-8-sig", newline="") as f:
        for line, r in enumerate(csv.DictReader(f), start=2):
            cid = (r.get("hard_relation_component") or "").strip()
            tid = (r.get("id") or "").strip()
            if cid not in cohort: continue
            raw_rows[cid] += 1
            if not ID_RE.fullmatch(tid) or (r.get("id_quality") or "") != "exact_digit_string":
                excluded(ex, cid, tid, msource, str(line), "LOSSY_OR_INVALID_TWEET_ID", "membership id is not an exact digit string")
                continue
            member_ids[cid].add(tid)
            if tid in membership_component and membership_component[tid] != cid:
                excluded(ex, cid, tid, msource, str(line), "CONFLICTING_COMPONENT_MEMBERSHIP", f"also belongs to {membership_component[tid]}")
            else:
                membership_component[tid] = cid
    wanted = set(membership_component)

    candidates: dict[str, tuple[str, str, str, str, str, str]] = {}
    duplicate_groups = defaultdict(int); conflicts = set(); tsource = rel(tweets, dataset)
    with tweets.open("r", encoding="utf-8-sig", newline="") as f:
        for line, r in enumerate(csv.DictReader(f), start=2):
            tid = (r.get("id") or "").strip()
            if tid not in wanted: continue
            if not ID_RE.fullmatch(tid):
                excluded(ex, membership_component[tid], tid, tsource, str(line), "LOSSY_OR_INVALID_TWEET_ID", "tweet table id is not an exact digit string")
                conflicts.add(tid); continue
            value = ((r.get("created_at") or ""), (r.get("tweet") or ""), (r.get("conversation_id") or ""), (r.get("language") or ""), (r.get("quote_url") or ""), str(line))
            if tid not in candidates:
                candidates[tid] = value
            else:
                duplicate_groups[tid] += 1
                # Row number is provenance only, not a data conflict.
                if candidates[tid][:-1] != value[:-1]:
                    conflicts.add(tid)
    for tid in sorted(conflicts):
        excluded(ex, membership_component.get(tid, ""), tid, tsource, candidates.get(tid, ("", "", "", "", "", ""))[-1], "CONFLICTING_DUPLICATE_TWEET_ID", "non-identical selected tweet rows")

    valid: dict[str, dict[str, str]] = {}
    parse_fail = 0
    for tid in sorted(wanted):
        cid = membership_component[tid]
        if tid in conflicts: continue
        row = candidates.get(tid)
        if row is None:
            excluded(ex, cid, tid, tsource, "", "TWEET_RECORD_NOT_FOUND", "membership id absent from tweet table")
            continue
        normalized = parse_time(row[0])
        if normalized is None:
            parse_fail += 1; excluded(ex, cid, tid, tsource, row[-1], "INVALID_OR_AMBIGUOUS_CREATED_AT", row[0]); continue
        valid[tid] = {"component_id": cid, "created_at": normalized, "created_at_raw": row[0], "text": row[1], "conversation_id": row[2], "language": row[3], "quote_url": row[4], "source_row_id": row[5]}

    # Quote relation input is the existing parser output, never a local URL parser.
    verified_targets: dict[str, list[str]] = defaultdict(list)
    with quote_edges.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            parent, child = (r.get("parent_id") or "").strip(), (r.get("child_id") or "").strip()
            if child in valid and (r.get("edge_type") or "") == "quote" and ID_RE.fullmatch(parent):
                verified_targets[child].append(parent)

    event_rows: list[dict[str, Any]] = []; edge_rows: list[dict[str, Any]] = []
    by_component: dict[str, list[str]] = defaultdict(list)
    for tid, r in valid.items(): by_component[r["component_id"]].append(tid)
    event_index: dict[str, dict[str, Any]] = {}
    for cid in sorted(cohort):
        for order, tid in enumerate(sorted(by_component[cid], key=lambda x: (valid[x]["created_at"], x))):
            r = valid[tid]; targets = sorted(set(verified_targets.get(tid, [])))
            internal = [x for x in targets if x in valid and valid[x]["component_id"] == cid]
            if len(internal) > 1:
                excluded(ex, cid, tid, rel(quote_edges, dataset), "", "CONFLICTING_QUOTE_TARGETS", ",".join(internal)); internal = []
            target = internal[0] if internal else ""
            quote_url = nonempty(r["quote_url"])
            row = {"component_id": cid, "event_order": order, "tweet_id": tid, "created_at": r["created_at"], "created_at_raw": r["created_at_raw"], "text": r["text"], "text_available": str(nonempty(r["text"])).lower(), "author_id": "", "conversation_id": r["conversation_id"], "language": r["language"], "quote_target_id": target, "quote_target_internal": str(bool(target)).lower(), "external_quote_present": str(quote_url and not bool(target)).lower(), "relation_type": "QUOTE_INTERNAL" if target else "NONE", "source_file": tsource, "source_row_id": r["source_row_id"]}
            event_rows.append(row); event_index[tid] = row
    for row in event_rows:
        if row["relation_type"] == "QUOTE_INTERNAL":
            target = event_index[row["quote_target_id"]]
            edge_rows.append({"component_id": row["component_id"], "source_tweet_id": row["tweet_id"], "target_tweet_id": target["tweet_id"], "source_created_at": row["created_at"], "target_created_at": target["created_at"], "source_event_order": row["event_order"], "target_event_order": target["event_order"]})

    per = {cid: {"missing_text": 0, "external": 0, "internal": 0} for cid in cohort}
    for e in event_rows:
        per[e["component_id"]]["missing_text"] += e["text_available"] == "false"
        per[e["component_id"]]["external"] += e["external_quote_present"] == "true"
        per[e["component_id"]]["internal"] += e["relation_type"] == "QUOTE_INTERNAL"
    excl_per = defaultdict(int)
    for x in ex:
        if x["component_id"] in cohort: excl_per[x["component_id"]] += 1
    component_rows = []
    for cid in sorted(cohort):
        ev = [e for e in event_rows if e["component_id"] == cid]
        first, last = (ev[0]["created_at"], ev[-1]["created_at"]) if ev else ("", "")
        duration = ""
        if ev: duration = str(int((datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()))
        status = "BELOW_MIN_AFTER_VALIDATION" if len(ev) < 10 else "OK"
        component_rows.append({"component_id": cid, "listed_component_size": cohort[cid], "source_ranking_file": rel(rank, dataset), "selection_rule": selection, "raw_membership_rows": raw_rows[cid], "unique_tweet_ids": len(member_ids[cid]), "exported_tweet_count": len(ev), "excluded_record_count": excl_per[cid], "missing_text_count": per[cid]["missing_text"], "internal_quote_edge_count": per[cid]["internal"], "external_quote_count": per[cid]["external"], "first_created_at": first, "last_created_at": last, "duration_seconds": duration, "duplicate_group_count": sum(t in duplicate_groups for t in member_ids[cid]), "conflicting_duplicate_count": sum(t in conflicts for t in member_ids[cid]), "export_status": status})

    # Fail loudly on invariant violations before publishing files.
    assert all(int(r["listed_component_size"]) >= args.min_component_size and (args.max_component_size is None or int(r["listed_component_size"]) <= args.max_component_size) for r in component_rows)
    assert all(e["component_id"] in cohort for e in event_rows)
    assert len({e["tweet_id"] for e in event_rows}) == len(event_rows)
    assert all(e["relation_type"] in {"NONE", "QUOTE_INTERNAL"} for e in event_rows)
    assert all(event_index[x["target_tweet_id"]]["component_id"] == x["component_id"] for x in edge_rows)

    schema = {"dataset_root": str(dataset), "mappings": [
        {"canonical_field":"component_id", "source_file":msource, "source_column":"hard_relation_component", "transformation":"text, exact hard membership", "evidence":"reconstruction summary labels quote+conversation components; header contains hard_relation_component"},
        {"canonical_field":"tweet_id", "source_file":tsource, "source_column":"id", "transformation":"text; accept ^[0-9]+$ only", "evidence":"audit schema marks id as tweet_id and CSV string"},
        {"canonical_field":"created_at", "source_file":tsource, "source_column":"created_at", "transformation":"literal EST/EDT/UTC/GMT token to ISO-8601 numeric offset", "evidence":"audit schema calls it publication_time; values include timezone token"},
        {"canonical_field":"text", "source_file":tsource, "source_column":"tweet", "transformation":"preserved verbatim", "evidence":"audit schema marks tweet as text"},
        {"canonical_field":"author_id", "source_file":None, "source_column":None, "transformation":"unavailable; exported blank", "evidence":"no author field in source header"},
        {"canonical_field":"conversation_id", "source_file":tsource, "source_column":"conversation_id", "transformation":"text descriptive field only", "evidence":"reconstruction summary says it is not an immediate parent"},
        {"canonical_field":"quoted_status_id", "source_file":rel(quote_edges,dataset), "source_column":"parent_id", "transformation":"only existing parser output; used only when same-component final endpoint", "evidence":"quote_edges edge_type=quote, confidence=1.0"},
        {"canonical_field":"quote_url", "source_file":tsource, "source_column":"quote_url", "transformation":"presence flag only; no local target parsing", "evidence":"source header and reconstruction documentation"},
        {"canonical_field":"language", "source_file":tsource, "source_column":"language", "transformation":"preserved text", "evidence":"audit schema marks language available"},
        {"canonical_field":"source_row_id", "source_file":tsource, "source_column":None, "transformation":"1-based CSV physical row number including header", "evidence":"source has no supplied row identifier"}
    ]}
    status = "MAPPED_EXPORT_PARTIAL" if ex else "REAL_DATA_PILOT_EXPORT_READY"
    summary = {"status":status, "dataset_root":str(dataset), "source_files":[rel(rank,dataset),msource,tsource,rel(quote_edges,dataset)], "selection_rule":selection, "selected_component_count":len(cohort), "listed_tweet_count":sum(cohort.values()), "raw_membership_row_count":sum(raw_rows.values()), "unique_tweet_id_count":len(wanted), "exported_event_count":len(event_rows), "excluded_record_count":len(ex), "internal_quote_edge_count":len(edge_rows), "external_quote_count":sum(e["external_quote_present"] == "true" for e in event_rows), "missing_text_count":sum(e["text_available"] == "false" for e in event_rows), "timestamp_parse_failure_count":parse_fail, "exact_duplicate_count":sum(duplicate_groups.values()) - len(conflicts), "conflicting_duplicate_count":len(conflicts), "components_below_min_after_validation":sum(r["export_status"] == "BELOW_MIN_AFTER_VALIDATION" for r in component_rows), "decision":"PROCEED_WITH_VALID_COMPONENTS" if ex else "PROCEED_TO_DETERMINISTIC_STATE_AND_REVISION_OPERATOR"}

    atomic_csv(out / "dataset_inventory.csv", INVENTORY, inventory)
    atomic_json(out / "schema_mapping.json", schema)
    atomic_csv(out / "pilot_components.csv", COMPONENTS, component_rows)
    atomic_csv(out / "pilot_events.csv", EVENTS, event_rows)
    atomic_csv(out / "pilot_quote_edges.csv", EDGES, edge_rows)
    atomic_csv(out / "excluded_records.csv", EXCLUDED, sorted(ex, key=lambda x: tuple(x[k] for k in EXCLUDED)))
    atomic_json(out / "export_summary.json", summary)
    atomic_text(out / "validation_report.md", "# Real-data pilot validation report\n\nprevious run invalidated: SOURCE_PATH_MISMATCH\nprevious source: dataset/\ncurrent source: tweet_dataset/\n\n## Result\n\n`%s`\n\nValidated: hard ranking selection, textual IDs, unique canonical exported IDs, continuous event order, same-component internal quote endpoints, no conversation-parent or shared-resource relations, and read-only source access.\n" % status)
    files = [p for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"]
    atomic_json(out / "manifest.json", {"status":status, "sha256":{p.name:sha256(p) for p in files}})
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

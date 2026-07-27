#!/usr/bin/env python3
"""Explore a large tweet CSV and reconstruct discussion components conservatively.

The script deliberately separates three graph layers:

1. conversation components
   Tweets sharing the same ``conversation_id``. This is exact thread membership,
   but NOT an immediate reply/parent relation.

2. hard-relation components
   Conversation components additionally connected by exact tweet references
   parsed from ``quote_url``. Missing quoted tweets become external placeholder
   nodes, so several tweets quoting the same uncollected tweet can still meet in
   one component.

3. resource-expanded components (optional)
   Hard-relation components additionally connected through repeated normalized
   external URLs. This layer is exploratory and may create noisy mega-components.

The implementation uses multiple streaming passes over the CSV. It keeps only
identifiers and compact component labels in memory; tweet text is never retained.
It depends only on the Python standard library.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import sys
from array import array
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


REQUIRED_FIELDS = {"id", "conversation_id", "created_at", "tweet", "urls", "quote_url"}
DIGITS_RE = re.compile(r"^\d+$")
SCIENTIFIC_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
STATUS_ID_RE = re.compile(r"/(?:status|statuses)/(\d+)(?:[/?#]|$)", re.IGNORECASE)
MISSING_VALUES = {"", "na", "n/a", "none", "null", "nan"}
TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "dclid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "ref_src",
    "ref_url",
}


def increase_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def clean(value: Optional[str]) -> str:
    if value is None:
        return ""
    value = value.strip()
    return "" if value.lower() in MISSING_VALUES else value


def id_quality(value: str) -> str:
    if not value:
        return "missing"
    if DIGITS_RE.fullmatch(value):
        return "exact_digit_string"
    if SCIENTIFIC_RE.fullmatch(value):
        return "lossy_scientific_notation"
    return "nonstandard_string"


def parse_bool(value: str) -> bool:
    return clean(value).lower() in {"1", "true", "t", "yes", "y"}


def parse_python_list(value: str) -> List[str]:
    value = clean(value)
    if not value:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if isinstance(parsed, (list, tuple, set)):
        return [str(item).strip() for item in parsed if clean(str(item))]
    return []


def parse_tweet_status_id(url: str) -> str:
    url = clean(url)
    if not url:
        return ""
    match = STATUS_ID_RE.search(url)
    return match.group(1) if match else ""


def normalize_url(url: str, blocked_domains: set[str]) -> str:
    """Normalize an expanded external URL for exploratory resource grouping."""
    url = clean(url)
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    host = (parts.hostname or "").lower().removeprefix("www.")
    if not host or host in blocked_domains:
        return ""
    # Tweet/status URLs are relations, not generic shared resources.
    if STATUS_ID_RE.search(parts.path):
        return ""
    scheme = "https"
    port = parts.port
    netloc = host
    if port and not ((parts.scheme == "http" and port == 80) or (parts.scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/":
        path = path.rstrip("/")
    kept_query = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        key_lower = key.lower()
        if key_lower in TRACKING_QUERY_KEYS or key_lower.startswith(TRACKING_QUERY_PREFIXES):
            continue
        kept_query.append((key, value))
    kept_query.sort()
    query = urlencode(kept_query, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


class UnionFind:
    def __init__(self) -> None:
        self.parent = array("I")
        self.size = array("I")

    def add(self) -> int:
        idx = len(self.parent)
        if idx >= 2**32:
            raise OverflowError("Too many graph nodes for 32-bit UnionFind indices")
        self.parent.append(idx)
        self.size.append(1)
        return idx

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return ra


@dataclass
class FirstPassResult:
    id_to_idx: Dict[str, int]
    ids: List[str]
    uf: UnionFind
    profile: dict
    quote_pairs_path: Path
    url_counts: Counter[str]


def open_reader(path: Path, encoding: str) -> Tuple[object, csv.DictReader]:
    handle = path.open("r", encoding=encoding, newline="")
    reader = csv.DictReader(handle)
    if reader.fieldnames is None:
        handle.close()
        raise ValueError("CSV has no header")
    missing = REQUIRED_FIELDS - set(reader.fieldnames)
    if missing:
        handle.close()
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
    return handle, reader


def assign_stage_labels(uf: UnionFind, tweet_count: int) -> Tuple[array, Counter[int]]:
    """Assign compact, deterministic labels by first tweet occurrence."""
    root_to_label: Dict[int, int] = {}
    labels = array("I")
    sizes: Counter[int] = Counter()
    next_label = 1
    for idx in range(tweet_count):
        root = uf.find(idx)
        label = root_to_label.get(root)
        if label is None:
            label = next_label
            root_to_label[root] = label
            next_label += 1
        labels.append(label)
        sizes[label] += 1
    return labels, sizes


def component_stats(sizes: Counter[int]) -> dict:
    values = sorted(sizes.values())
    if not values:
        return {
            "component_count": 0,
            "tweet_count": 0,
            "singleton_count": 0,
            "max_size": 0,
            "p50_size": 0,
            "p90_size": 0,
            "p99_size": 0,
        }

    def percentile(p: float) -> int:
        pos = min(len(values) - 1, max(0, math.ceil(p * len(values)) - 1))
        return values[pos]

    return {
        "component_count": len(values),
        "tweet_count": sum(values),
        "singleton_count": sum(1 for value in values if value == 1),
        "max_size": values[-1],
        "p50_size": percentile(0.50),
        "p90_size": percentile(0.90),
        "p99_size": percentile(0.99),
    }


def first_pass(args: argparse.Namespace, out_dir: Path) -> FirstPassResult:
    id_to_idx: Dict[str, int] = {}
    ids: List[str] = []
    uf = UnionFind()
    conversation_representative: Dict[str, int] = {}
    id_quality_counts: Counter[str] = Counter()
    conversation_quality_counts: Counter[str] = Counter()
    quote_parse_counts: Counter[str] = Counter()
    url_counts: Counter[str] = Counter()

    row_count = 0
    duplicate_id_rows = 0
    missing_id_rows = 0
    conversation_root_rows = 0
    retweet_rows = 0
    rows_with_quote_url = 0
    rows_with_urls = 0
    skipped_lossy_tweet_rows = 0
    ignored_lossy_conversation_memberships = 0

    quote_pairs_path = out_dir / "_quote_pairs.tmp.tsv"
    quarantine_path = out_dir / "lossy_id_rows.csv"
    with quote_pairs_path.open("w", encoding="utf-8", newline="") as quote_tmp, quarantine_path.open(
        "w", encoding="utf-8", newline=""
    ) as quarantine_out:
        quote_writer = csv.writer(quote_tmp, delimiter="\t", lineterminator="\n")
        quarantine_writer = csv.writer(quarantine_out)
        quarantine_writer.writerow(["row_number", "id", "conversation_id", "reason", "quote_url"])
        handle, reader = open_reader(args.input, args.encoding)
        try:
            for row_count, row in enumerate(reader, start=1):
                tweet_id = clean(row.get("id"))
                conversation_id = clean(row.get("conversation_id"))
                q_id = id_quality(tweet_id)
                q_conv = id_quality(conversation_id)
                id_quality_counts[q_id] += 1
                conversation_quality_counts[q_conv] += 1

                if not tweet_id:
                    missing_id_rows += 1
                    continue
                if q_id == "lossy_scientific_notation" and args.lossy_id_policy == "skip":
                    skipped_lossy_tweet_rows += 1
                    quarantine_writer.writerow(
                        [row_count, tweet_id, conversation_id, "lossy_tweet_id", clean(row.get("quote_url"))]
                    )
                    continue

                idx = id_to_idx.get(tweet_id)
                if idx is not None:
                    duplicate_id_rows += 1
                    # Keep the first occurrence as the canonical graph node.
                else:
                    idx = uf.add()
                    id_to_idx[tweet_id] = idx
                    ids.append(tweet_id)

                    if conversation_id:
                        if q_conv == "lossy_scientific_notation" and args.lossy_id_policy == "skip":
                            ignored_lossy_conversation_memberships += 1
                            quarantine_writer.writerow(
                                [row_count, tweet_id, conversation_id, "lossy_conversation_id", clean(row.get("quote_url"))]
                            )
                        else:
                            representative = conversation_representative.get(conversation_id)
                            if representative is None:
                                conversation_representative[conversation_id] = idx
                            else:
                                uf.union(idx, representative)

                if tweet_id == conversation_id and conversation_id:
                    conversation_root_rows += 1
                if parse_bool(row.get("retweet", "")):
                    retweet_rows += 1

                quote_url = clean(row.get("quote_url"))
                if quote_url:
                    rows_with_quote_url += 1
                    target_id = parse_tweet_status_id(quote_url)
                    if target_id:
                        quote_parse_counts["parsed_status_id"] += 1
                        quote_writer.writerow((idx, tweet_id, target_id, quote_url))
                    else:
                        quote_parse_counts["unparsed_quote_url"] += 1

                urls = parse_python_list(row.get("urls", ""))
                if urls:
                    rows_with_urls += 1
                if args.join_shared_urls:
                    for url in urls:
                        normalized = normalize_url(url, args.blocked_domains)
                        if normalized:
                            url_counts[normalized] += 1
        finally:
            handle.close()

    lossy_tweet_ids = id_quality_counts["lossy_scientific_notation"]
    lossy_conversation_ids = conversation_quality_counts["lossy_scientific_notation"]
    lossy_count = lossy_tweet_ids + lossy_conversation_ids
    if lossy_count and args.lossy_id_policy == "error":
        raise RuntimeError(
            "Scientific-notation IDs detected: "
            f"tweet_id_rows={lossy_tweet_ids}, conversation_id_rows={lossy_conversation_ids}. "
            "Re-export IDs as strings, or rerun with --lossy-id-policy skip to quarantine only affected data."
        )

    profile = {
        "input": str(args.input),
        "rows_read": row_count,
        "unique_tweet_ids": len(ids),
        "duplicate_id_rows": duplicate_id_rows,
        "missing_id_rows": missing_id_rows,
        "unique_conversation_ids_seen": len(conversation_representative),
        "conversation_root_rows": conversation_root_rows,
        "retweet_rows": retweet_rows,
        "rows_with_quote_url": rows_with_quote_url,
        "quote_url_parse": dict(quote_parse_counts),
        "rows_with_urls": rows_with_urls,
        "lossy_id_policy": args.lossy_id_policy,
        "skipped_lossy_tweet_rows": skipped_lossy_tweet_rows,
        "ignored_lossy_conversation_memberships": ignored_lossy_conversation_memberships,
        "lossy_id_quarantine": str(quarantine_path),
        "id_quality": dict(id_quality_counts),
        "conversation_id_quality": dict(conversation_quality_counts),
        "resource_url_unique_after_normalization": len(url_counts) if args.join_shared_urls else None,
    }
    return FirstPassResult(id_to_idx, ids, uf, profile, quote_pairs_path, url_counts)


def write_conversation_edges(
    args: argparse.Namespace,
    out_dir: Path,
    id_to_idx: Dict[str, int],
) -> None:
    path = out_dir / "conversation_membership_edges.csv"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "anchor_id",
                "tweet_id",
                "edge_type",
                "root_tweet_present",
                "confidence",
                "interpretation",
            ]
        )
        handle, reader = open_reader(args.input, args.encoding)
        try:
            seen_ids: set[str] = set()
            for row in reader:
                tweet_id = clean(row.get("id"))
                conversation_id = clean(row.get("conversation_id"))
                if not tweet_id or tweet_id in seen_ids or tweet_id not in id_to_idx:
                    continue
                seen_ids.add(tweet_id)
                if (
                    not conversation_id
                    or tweet_id == conversation_id
                    or (id_quality(conversation_id) == "lossy_scientific_notation" and args.lossy_id_policy == "skip")
                ):
                    continue
                root_present = conversation_id in id_to_idx
                anchor = conversation_id if root_present else f"conversation:{conversation_id}"
                writer.writerow(
                    [
                        anchor,
                        tweet_id,
                        "same_conversation",
                        str(root_present).lower(),
                        "1.0",
                        "exact membership; not an immediate reply edge",
                    ]
                )
        finally:
            handle.close()


def add_quote_edges(
    result: FirstPassResult,
    out_dir: Path,
) -> Tuple[int, int, int, Dict[str, int]]:
    resolved = 0
    unresolved = 0
    self_quotes = 0
    external_target_to_idx: Dict[str, int] = {}
    edge_path = out_dir / "quote_edges.csv"
    external_path = out_dir / "external_quote_nodes.csv"

    with result.quote_pairs_path.open("r", encoding="utf-8", newline="") as inp, edge_path.open(
        "w", encoding="utf-8", newline=""
    ) as out:
        reader = csv.reader(inp, delimiter="\t")
        writer = csv.writer(out)
        writer.writerow(
            [
                "parent_id",
                "child_id",
                "edge_type",
                "target_present_in_dataset",
                "confidence",
                "evidence",
            ]
        )
        for source_idx_raw, source_id, target_id, quote_url in reader:
            source_idx = int(source_idx_raw)
            if source_id == target_id:
                self_quotes += 1
                continue
            target_idx = result.id_to_idx.get(target_id)
            target_present = target_idx is not None
            if target_idx is None:
                target_idx = external_target_to_idx.get(target_id)
                if target_idx is None:
                    target_idx = result.uf.add()
                    external_target_to_idx[target_id] = target_idx
                unresolved += 1
            else:
                resolved += 1
            result.uf.union(source_idx, target_idx)
            writer.writerow(
                [
                    target_id,
                    source_id,
                    "quote",
                    str(target_present).lower(),
                    "1.0",
                    quote_url,
                ]
            )

    with external_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["external_tweet_id", "node_type"])
        for target_id in sorted(external_target_to_idx):
            writer.writerow([target_id, "uncollected_quoted_tweet"])

    return resolved, unresolved, self_quotes, external_target_to_idx


def add_resource_edges(
    args: argparse.Namespace,
    result: FirstPassResult,
    out_dir: Path,
) -> dict:
    if not args.join_shared_urls:
        return {
            "enabled": False,
            "eligible_urls": 0,
            "tweet_resource_edges": 0,
            "skipped_too_frequent_urls": 0,
        }

    eligible = {
        url
        for url, count in result.url_counts.items()
        if args.min_resource_frequency <= count <= args.max_resource_frequency
    }
    skipped_too_frequent = sum(1 for count in result.url_counts.values() if count > args.max_resource_frequency)
    resource_to_idx: Dict[str, int] = {}
    edge_count = 0
    edge_path = out_dir / "resource_edges.csv"

    with edge_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["tweet_id", "resource_url", "edge_type", "confidence", "interpretation"])
        handle, reader = open_reader(args.input, args.encoding)
        try:
            seen_ids: set[str] = set()
            for row in reader:
                tweet_id = clean(row.get("id"))
                if not tweet_id or tweet_id in seen_ids or tweet_id not in result.id_to_idx:
                    continue
                seen_ids.add(tweet_id)
                tweet_idx = result.id_to_idx[tweet_id]
                seen_urls_in_tweet: set[str] = set()
                for url in parse_python_list(row.get("urls", "")):
                    normalized = normalize_url(url, args.blocked_domains)
                    if not normalized or normalized not in eligible or normalized in seen_urls_in_tweet:
                        continue
                    seen_urls_in_tweet.add(normalized)
                    resource_idx = resource_to_idx.get(normalized)
                    if resource_idx is None:
                        resource_idx = result.uf.add()
                        resource_to_idx[normalized] = resource_idx
                    result.uf.union(tweet_idx, resource_idx)
                    edge_count += 1
                    writer.writerow(
                        [
                            tweet_id,
                            normalized,
                            "shared_external_resource",
                            "0.5",
                            "exploratory component join; not a conversational reply",
                        ]
                    )
        finally:
            handle.close()

    return {
        "enabled": True,
        "eligible_urls": len(eligible),
        "tweet_resource_edges": edge_count,
        "skipped_too_frequent_urls": skipped_too_frequent,
        "min_resource_frequency": args.min_resource_frequency,
        "max_resource_frequency": args.max_resource_frequency,
    }


def format_component(prefix: str, label: int) -> str:
    return f"{prefix}-{label:07d}"


def write_tweet_components(
    args: argparse.Namespace,
    out_dir: Path,
    result: FirstPassResult,
    conversation_labels: array,
    hard_labels: array,
    resource_labels: array,
) -> None:
    path = out_dir / "tweets_with_components.csv"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "id",
                "conversation_id",
                "created_at",
                "is_conversation_root",
                "quote_target_id",
                "quote_target_present",
                "conversation_component",
                "hard_relation_component",
                "resource_expanded_component",
                "id_quality",
                "conversation_id_quality",
                "warnings",
            ]
        )
        handle, reader = open_reader(args.input, args.encoding)
        try:
            seen_ids: set[str] = set()
            for row in reader:
                tweet_id = clean(row.get("id"))
                if not tweet_id or tweet_id in seen_ids or tweet_id not in result.id_to_idx:
                    continue
                seen_ids.add(tweet_id)
                idx = result.id_to_idx[tweet_id]
                conversation_id = clean(row.get("conversation_id"))
                quote_target = parse_tweet_status_id(row.get("quote_url", ""))
                warnings = []
                if id_quality(tweet_id) == "lossy_scientific_notation":
                    warnings.append("lossy_id")
                if id_quality(conversation_id) == "lossy_scientific_notation":
                    warnings.append("lossy_conversation_id")
                if clean(row.get("quote_url")) and not quote_target:
                    warnings.append("unparsed_quote_url")
                writer.writerow(
                    [
                        tweet_id,
                        conversation_id,
                        clean(row.get("created_at")),
                        str(bool(conversation_id and tweet_id == conversation_id)).lower(),
                        quote_target,
                        str(bool(quote_target and quote_target in result.id_to_idx)).lower(),
                        format_component("conv", conversation_labels[idx]),
                        format_component("hard", hard_labels[idx]),
                        format_component("resource", resource_labels[idx]),
                        id_quality(tweet_id),
                        id_quality(conversation_id),
                        ";".join(warnings),
                    ]
                )
        finally:
            handle.close()


def write_top_components(
    out_dir: Path,
    stage_name: str,
    sizes: Counter[int],
    limit: int,
) -> None:
    path = out_dir / f"top_components_{stage_name}.csv"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["component_id", "tweet_count"])
        for label, count in sizes.most_common(limit):
            writer.writerow([format_component(stage_name, label), count])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conservatively reconstruct tweet discussion components from conversation_id and quote_url."
    )
    parser.add_argument("input", type=Path, help="Input CSV")
    parser.add_argument("output_dir", type=Path, help="Directory for reports and graph tables")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument(
        "--lossy-id-policy",
        choices=("error", "skip", "opaque"),
        default="error",
        help=(
            "How to handle scientific-notation IDs: error=stop; "
            "skip=drop rows with lossy tweet IDs and ignore only lossy conversation memberships; "
            "opaque=retain lossy strings as opaque diagnostic identifiers."
        ),
    )
    parser.add_argument(
        "--allow-lossy-ids",
        action="store_true",
        help="Deprecated alias for --lossy-id-policy opaque.",
    )
    parser.add_argument(
        "--join-shared-urls",
        action="store_true",
        help="Create an additional exploratory component layer using repeated normalized external URLs.",
    )
    parser.add_argument("--min-resource-frequency", type=int, default=2)
    parser.add_argument("--max-resource-frequency", type=int, default=50)
    parser.add_argument("--top-components", type=int, default=100)
    parser.add_argument(
        "--blocked-domains",
        default="t.co,twitter.com,x.com,mobile.twitter.com",
        help="Comma-separated domains excluded from resource grouping.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    increase_csv_field_limit()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.input = args.input.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.allow_lossy_ids:
        args.lossy_id_policy = "opaque"

    args.blocked_domains = {
        domain.strip().lower().removeprefix("www.")
        for domain in args.blocked_domains.split(",")
        if domain.strip()
    }

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if args.min_resource_frequency < 2:
        parser.error("--min-resource-frequency must be at least 2")
    if args.max_resource_frequency < args.min_resource_frequency:
        parser.error("--max-resource-frequency must be >= --min-resource-frequency")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] First pass: IDs, conversation membership, quote references, profile", file=sys.stderr)
    result = first_pass(args, out_dir)

    print("[2/6] Freeze conversation-only components", file=sys.stderr)
    conversation_labels, conversation_sizes = assign_stage_labels(result.uf, len(result.ids))
    write_conversation_edges(args, out_dir, result.id_to_idx)

    print("[3/6] Add quote edges and external quote placeholders", file=sys.stderr)
    quote_resolved, quote_unresolved, quote_self, external_targets = add_quote_edges(result, out_dir)
    hard_labels, hard_sizes = assign_stage_labels(result.uf, len(result.ids))

    print("[4/6] Optionally add shared-resource edges", file=sys.stderr)
    resource_report = add_resource_edges(args, result, out_dir)
    resource_labels, resource_sizes = assign_stage_labels(result.uf, len(result.ids))

    print("[5/6] Write tweet-level component mapping", file=sys.stderr)
    write_tweet_components(
        args,
        out_dir,
        result,
        conversation_labels,
        hard_labels,
        resource_labels,
    )

    print("[6/6] Write summaries", file=sys.stderr)
    summary = {
        "profile": result.profile,
        "relation_reconstruction": {
            "conversation_id": {
                "meaning": "exact conversation/thread membership; immediate reply parent is unavailable",
                **component_stats(conversation_sizes),
            },
            "quote_url": {
                "meaning": "exact quote target when a tweet status ID can be parsed from quote_url",
                "resolved_targets_in_dataset": quote_resolved,
                "unresolved_external_targets": quote_unresolved,
                "unique_external_target_nodes": len(external_targets),
                "self_quote_rows_skipped": quote_self,
                **component_stats(hard_sizes),
            },
            "shared_resource": {
                "meaning": "exploratory grouping by normalized external URL; not a reply relation",
                **resource_report,
                **component_stats(resource_sizes),
            },
        },
        "important_limitations": [
            "conversation_id does not identify the immediate parent of a reply",
            "quote_url reconstructs quote edges only when it contains a parseable tweet status ID",
            "retweet=true has no reconstructable source edge unless another field or URL identifies the original tweet",
            "scientific-notation tweet IDs may be irreversibly rounded and must not be repaired by numeric conversion",
            "with lossy_id_policy=skip, rows with lossy tweet IDs are excluded and lossy conversation memberships are ignored",
            "shared-URL components are exploratory and should be kept separate from hard conversational relations",
        ],
    }

    with (out_dir / "reconstruction_summary.json").open("w", encoding="utf-8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)
        out.write("\n")

    write_top_components(out_dir, "conv", conversation_sizes, args.top_components)
    write_top_components(out_dir, "hard", hard_sizes, args.top_components)
    write_top_components(out_dir, "resource", resource_sizes, args.top_components)

    try:
        result.quote_pairs_path.unlink()
    except FileNotFoundError:
        pass

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

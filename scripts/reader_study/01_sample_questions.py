"""
Prepare a reader study dataset from LLM RAG results.

Samples N cases with the following stratified sampling strategy:
  - LLM correctness:  guaranteed n_incorrect per group, remainder correct
  - Question type:    fixed ratio (question_type_ratios) enforced at study level
  - Disease category: custom ratio (category_ratios) enforced at study level
  - English only, valid questions only, no visual-reasoning questions

With fixed_groups set, the groups are read from a hand-picks file instead of
sampled (MedQA and PubMed cases alike); the same filters, exclusion lists and
correct/incorrect quotas are checked, and everything after sampling is unchanged.

Cleans each used-source text with an LLM in parallel and writes one structured
JSON file per physician group for upload to a reader study platform.

Used by every arm. The ranking arm then extends the sample with
01b_ranking_add_pubmed_cases.py (PubMed case reports) and
01c_ranking_add_investigation.py (Q2 questions); 00_pipeline.py calls all three.

Usage:
    python scripts/reader_study/01_sample_questions.py [--config configs/reader_study/reader_study_sample_questions.yaml]
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mermaid_to_text import ParseError, mermaid_to_text  # noqa: E402

load_dotenv()


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    input_csv: str
    categories_csv: str
    output_dir: Path | None
    n_groups: int
    n_correct: int
    n_incorrect: int
    random_seed: int
    max_workers: int
    exclude_visual: bool
    max_used_sources: int | None
    clean_sources: bool
    correct_strata_dimensions: list[str]
    incorrect_strata_dimensions: list[str]
    question_type_ratios: dict[str, float]
    category_ratios: dict[str, float]
    category_merge_map: dict[str, str]
    allowed_question_types: list[str]
    allowed_question_structures: list[str]
    provider: str
    model: str
    local_base_url: str
    system_prompt: str
    difficulty_csv: str | None           # path to question_difficulty.csv sidecar
    priority_difficulties: list[str]     # difficulty levels to prioritise (e.g. ["medium", "hard"])
    guideline_report_csv: str | None     # when set, report what fraction of sampled questions are guideline-sourced
    category_first: bool  # when True, category ratio is the outer constraint and question_type is inner
    exclude_ids_from: list[str]          # glob patterns for JSON files whose question_ids to exclude from sampling
    keep_figures: bool                   # carry figures/tables through cleaning for 05_render_docs.py to embed
    corpus_root: Path                    # where MinerU vlm/images/ folders live (figure lookup by hash)
    min_figure_px: int                   # figures smaller than this on either side are icons and get dropped
    max_figures_per_source: int | None   # exclude questions citing a source with more figures than this
    reuse_incorrect_if_short: bool       # incorrect pool too small → use every case once, then repeat some (never twice in one group)
    same_case_ids: list[list[str]]       # id sets that are the same case: never put in one group, never picked for a repeat
    fixed_groups: dict | None            # {file, section}: hand-picked groups instead of sampling (see load_fixed_groups)
    pubmed_input_csv: str | None         # PubMed case-report results, for the PMC ids in fixed_groups

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls(
            input_csv=cfg["input_csv"],
            categories_csv=cfg["categories_csv"],
            # Optional: 00_pipeline.py supplies it per arm via --output-dir.
            output_dir=Path(cfg["output_dir"]) if cfg.get("output_dir") else None,
            n_groups=cfg["n_groups"],
            n_correct=cfg["n_correct"],
            n_incorrect=cfg["n_incorrect"],
            random_seed=cfg["random_seed"],
            max_workers=cfg["max_workers"],
            exclude_visual=cfg["exclude_visual"],
            max_used_sources=cfg.get("max_used_sources", None),
            clean_sources=cfg.get("clean_sources", True),
            correct_strata_dimensions=cfg.get("correct_strata_dimensions", ["disease_category", "question_type"]),
            incorrect_strata_dimensions=cfg.get("incorrect_strata_dimensions", ["question_type"]),
            question_type_ratios=cfg.get("question_type_ratios", {}),
            category_ratios=cfg.get("category_ratios", {}),
            category_merge_map=cfg.get("category_merge_map", {}),
            allowed_question_types=cfg.get("allowed_question_types", []),
            allowed_question_structures=cfg.get("allowed_question_structures", []),
            provider=cfg["provider"],
            model=cfg["model"],
            local_base_url=cfg.get("local_base_url", ""),
            system_prompt=cfg["cleaning_system_prompt"].strip(),
            difficulty_csv=cfg.get("difficulty_csv", None),
            priority_difficulties=cfg.get("priority_difficulties", ["medium", "hard"]),
            guideline_report_csv=cfg.get("guideline_report_csv", None),
            category_first=cfg.get("category_first", False),
            exclude_ids_from=cfg.get("exclude_ids_from", []),
            keep_figures=cfg.get("keep_figures", False),
            corpus_root=Path(cfg.get("corpus_root", "./Data")),
            min_figure_px=cfg.get("min_figure_px", 100),
            max_figures_per_source=cfg.get("max_figures_per_source", None),
            reuse_incorrect_if_short=cfg.get("reuse_incorrect_if_short", False),
            same_case_ids=[[str(q) for q in ids] for ids in cfg.get("same_case_ids", [])],
            fixed_groups=cfg.get("fixed_groups"),
            pubmed_input_csv=cfg.get("pubmed_input_csv"),
        )


# ── Data loading ──────────────────────────────────────────────────────────────

@dataclass
class LoadedData:
    rows: list[dict]
    prevalence_map: dict[str, str]
    type_map: dict[str, str]
    category_map: dict[str, str]
    structure_map: dict[str, str]


class DataLoader:
    def __init__(
        self,
        input_csv: str,
        categories_csv: str,
        exclude_visual: bool,
        max_used_sources: int | None = None,
        category_merge_map: dict[str, str] | None = None,
        allowed_question_types: list[str] | None = None,
        allowed_question_structures: list[str] | None = None,
    ):
        self.input_csv = input_csv
        self.categories_csv = categories_csv
        self.exclude_visual = exclude_visual
        self.max_used_sources = max_used_sources
        self.category_merge_map = category_merge_map or {}
        self.allowed_question_types = allowed_question_types or []
        self.allowed_question_structures = allowed_question_structures or []

    def load(self) -> LoadedData:
        rows = self._load_input_rows()
        prevalence_map, type_map, category_map, visual_map, language_map, valid_map, structure_map = self._load_categories()

        before = len(rows)
        rows = [r for r in rows if valid_map.get(r["question_id"], True)]
        print(f"  Excluded {before - len(rows)} invalid questions ({len(rows)} remaining)")

        before = len(rows)
        rows = [r for r in rows if language_map.get(r["question_id"], "english") == "english"]
        print(f"  Excluded {before - len(rows)} non-English questions ({len(rows)} remaining)")

        # Exclude rows where answer_options is malformed or the LLM response is not a valid option key.
        before = len(rows)
        rows = [r for r in rows if self._has_valid_llm_answer(r)]
        print(f"  Excluded {before - len(rows)} rows with malformed answer_options or invalid LLM response ({len(rows)} remaining)")

        if self.exclude_visual:
            before = len(rows)
            rows = [r for r in rows if not visual_map.get(r["question_id"], False)]
            print(f"  Excluded {before - len(rows)} visual-reasoning questions ({len(rows)} remaining)")

        if self.allowed_question_types:
            before = len(rows)
            rows = [r for r in rows if type_map.get(r["question_id"], "") in self.allowed_question_types]
            print(f"  Excluded {before - len(rows)} questions outside allowed types {self.allowed_question_types} ({len(rows)} remaining)")

        if self.allowed_question_structures:
            before = len(rows)
            rows = [r for r in rows if structure_map.get(r["question_id"], "") in self.allowed_question_structures]
            print(f"  Excluded {before - len(rows)} questions outside allowed structures {self.allowed_question_structures} ({len(rows)} remaining)")

        before = len(rows)
        rows = [r for r in rows if self._has_parseable_retrieved_documents(r)]
        print(f"  Excluded {before - len(rows)} rows with malformed retrieved_documents ({len(rows)} remaining)")

        before = len(rows)
        rows = [r for r in rows if self._citations_resolve(r)]
        print(f"  Excluded {before - len(rows)} rows citing documents that were never retrieved ({len(rows)} remaining)")

        if self.max_used_sources is not None:
            before = len(rows)
            rows = [r for r in rows if len(parse_doc_ids(r["used_sources"])) <= self.max_used_sources]
            print(f"  Excluded {before - len(rows)} questions with >{self.max_used_sources} used sources ({len(rows)} remaining)")

        return LoadedData(
            rows=rows,
            prevalence_map=prevalence_map,
            type_map=type_map,
            category_map=category_map,
            structure_map=structure_map,
        )

    @staticmethod
    def _has_valid_llm_answer(row: dict) -> bool:
        """Return True if answer_options is parseable and llm_response is one of the valid option keys."""
        try:
            answer_options = json.loads(row.get("answer_options", ""))
        except (TypeError, json.JSONDecodeError):
            return False

        if isinstance(answer_options, dict):
            valid_options = {str(k).strip() for k in answer_options}
        elif isinstance(answer_options, list):
            valid_options = {str(x).strip() for x in answer_options}
        else:
            return False

        return row.get("llm_response", "").strip() in valid_options

    @staticmethod
    def _has_parseable_retrieved_documents(row: dict) -> bool:
        """Return True if retrieved_documents is a JSON list."""
        try:
            retrieved_documents = json.loads(row.get("retrieved_documents", ""))
        except (TypeError, json.JSONDecodeError):
            return False
        return isinstance(retrieved_documents, list)

    @staticmethod
    def _citations_resolve(row: dict) -> bool:
        """Return True if every cited document id points at a retrieved document.

        The answering model occasionally cites an id beyond what was retrieved (e.g. "Document ID 20"
        with 5 documents); build_case silently drops those, which would show the AI answer with no sources.
        """
        n_docs = len(json.loads(row["retrieved_documents"]))
        ids = parse_doc_ids(row.get("used_sources", ""))
        return bool(ids) and all(1 <= i <= n_docs for i in ids)

    def _load_input_rows(self) -> list[dict]:
        print(f"Loading {self.input_csv} ...")
        with open(self.input_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"  {len(rows)} total rows")

        valid = [
            r for r in rows
            if r.get("used_sources", "").strip()
            and r["used_sources"].strip().lower() not in ("none", "", "nan")
            and re.search(r'Document', r["used_sources"])
        ]
        print(f"  {len(valid)} rows with parseable used_sources")
        return valid

    def _load_categories(self) -> tuple[dict, dict, dict, dict, dict, dict]:
        print(f"Loading {self.categories_csv} ...")
        prevalence_map: dict[str, str] = {}
        type_map: dict[str, str] = {}
        category_map: dict[str, str] = {}
        visual_map: dict[str, bool] = {}
        language_map: dict[str, str] = {}
        valid_map: dict[str, bool] = {}
        structure_map: dict[str, str] = {}

        with open(self.categories_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                qid = row["question_id"].strip()
                if not qid:
                    continue
                prev = row["disease_prevalence"].strip()
                if prev:
                    prevalence_map[qid] = prev
                visual_map[qid] = row["requires_visual_reasoning"].strip().lower() == "true"
                qt = row.get("question_type", "").strip()
                if qt:
                    type_map[qid] = qt
                raw_cat = row.get("disease_category", "").strip()
                if raw_cat:
                    category_map[qid] = self.category_merge_map.get(raw_cat, raw_cat)
                lang = row.get("language", "").strip().lower()
                if lang:
                    language_map[qid] = lang
                valid_map[qid] = row.get("is_valid", "true").strip().lower() != "false"
                qs = row.get("question_structure", "").strip()
                if qs:
                    structure_map[qid] = qs

        return prevalence_map, type_map, category_map, visual_map, language_map, valid_map, structure_map


# ── Stratified sampling ───────────────────────────────────────────────────────

class StratifiedSampler:
    STRATUM_SEP = "||"

    def __init__(
        self,
        prevalence_map: dict[str, str],
        type_map: dict[str, str],
        category_map: dict[str, str],
        question_type_ratios: dict[str, float] | None = None,
        category_ratios: dict[str, float] | None = None,
        priority_ids: set[str] | None = None,
        category_first: bool = False,
    ):
        self.prevalence_map = prevalence_map
        self.type_map = type_map
        self.category_map = category_map
        self.question_type_ratios = question_type_ratios or {}
        self.category_ratios = category_ratios or {}
        self.priority_ids = priority_ids  # question_ids to prefer within each stratum
        self.category_first = category_first

    def get_stratum_key(self, row: dict, dims: list[str]) -> str | None:
        """Build a joint stratum key from the given dimensions; returns None if any dimension is missing."""
        parts = []
        for dim in dims:
            if dim == "prevalence":
                val = self.prevalence_map.get(row["question_id"], "")
                if not val or val == "general":
                    return None
                parts.append(val)
            elif dim == "question_type":
                val = self.type_map.get(row["question_id"], "")
                if not val:
                    return None
                parts.append(val)
            elif dim == "disease_category":
                val = self.category_map.get(row["question_id"], "")
                if not val:
                    return None
                parts.append(val)
            else:
                raise ValueError(
                    f"Unknown stratum dimension: {dim!r}. Use prevalence, question_type, or disease_category."
                )
        return self.STRATUM_SEP.join(parts) if parts else None

    def sample_to_groups(
        self,
        strata_pool: dict[str, list],
        n_total: int,
        n_groups: int,
        label: str,
        dims: list[str],
        allow_reuse: bool = False,
        same_case: dict[str, int] | None = None,
    ) -> list[list]:
        """Sample n_total cases and assign exactly n_total / n_groups cases to each group.

        allow_reuse: when the pool is smaller than n_total, take every case once and fill
        the gap by repeating randomly chosen cases (each at most twice).
        same_case: question_id -> set index for ids that are the same case. Cases sharing
        an identity (same id, or same set) never land in the same group.
        """
        same_case = same_case or {}
        if n_total < 0:
            raise ValueError(f"Cannot sample a negative number of {label} cases: {n_total}")
        if n_groups <= 0:
            raise ValueError("n_groups must be positive")
        if n_total % n_groups != 0:
            raise ValueError(
                f"Cannot distribute {n_total} {label} cases evenly across {n_groups} groups. "
                "Choose n_total as a multiple of n_groups."
            )
        n_per_group = n_total // n_groups
        if n_total == 0:
            return [[] for _ in range(n_groups)]
        if not strata_pool:
            raise ValueError(f"No available strata for {label}; cannot sample {n_total} cases.")

        # Warn when a type's pool is too small to meet its configured ratio target.
        if self.question_type_ratios and "question_type" in dims:
            type_idx = dims.index("question_type")
            type_pool: dict[str, int] = {}
            for k, pool in strata_pool.items():
                parts = k.split(self.STRATUM_SEP)
                t = parts[type_idx] if type_idx < len(parts) else ""
                type_pool[t] = type_pool.get(t, 0) + len(pool)
            wsum = sum(self.question_type_ratios.get(t, 0.0) for t in type_pool)
            if wsum > 0:
                for t, pool_n in sorted(type_pool.items()):
                    target_n = round(self.question_type_ratios.get(t, 0.0) / wsum * n_total)
                    if pool_n < target_n:
                        print(
                            f"  Warning ({label}): {t!r} pool={pool_n} < target={target_n} "
                            f"({self.question_type_ratios.get(t, 0.0) / wsum:.0%} × {n_total}); "
                            f"deficit redistributed to other types by ratio"
                        )

        pool_total = sum(len(v) for v in strata_pool.values())
        n_repeat = n_total - pool_total if allow_reuse and pool_total < n_total else 0
        if n_repeat:
            # Every case once; the shortfall is filled by repeats below.
            counts = {k: len(v) for k, v in strata_pool.items()}
        else:
            counts = self._compute_counts(n_total, strata_pool, dims)
            counts = self._redistribute_surplus(counts, strata_pool, n_total, label, dims)
        if sum(counts.values()) != n_total - n_repeat:
            raise RuntimeError(
                f"Internal allocation error for {label}: expected {n_total - n_repeat}, got {sum(counts.values())}"
            )

        by_type: dict[str, list] = {}
        for stratum in sorted(counts):
            n = counts[stratum]
            if n == 0:
                continue
            cases = self._sample_from_stratum(strata_pool[stratum], n)
            n_priority = sum(1 for c in cases if self.priority_ids and c["question_id"] in self.priority_ids)
            guideline_note = f"  [{n_priority} priority]" if self.priority_ids else ""
            print(f"  Sampled {n:3d} {label} from {stratum!r} ({len(strata_pool[stratum])} available){guideline_note}")
            if "question_type" in dims:
                for case in cases:
                    t = self.type_map.get(case["question_id"], "unknown")
                    by_type.setdefault(t, []).append(case)
            else:
                by_type.setdefault(stratum, []).extend(cases)

        if n_repeat:
            # Repeat cases outside any same_case set, so a known duplicate pair never
            # turns into three copies of one case.
            eligible = sorted(
                (
                    (stratum, case)
                    for stratum, pool in strata_pool.items()
                    for case in pool
                    if case["question_id"] not in same_case
                ),
                key=lambda sc: sc[1]["question_id"],
            )
            if n_repeat > len(eligible) or n_groups < 2:
                raise ValueError(
                    f"Cannot draw {n_total} {label} samples — pool is {pool_total} and only "
                    f"{len(eligible)} cases can be repeated across {n_groups} groups"
                )
            repeats = random.sample(eligible, n_repeat)
            for stratum, case in repeats:
                t = self.type_map.get(case["question_id"], "unknown") if "question_type" in dims else stratum
                by_type.setdefault(t, []).append(case)
            print(f"  Pool short by {n_repeat}: repeating {sorted(c['question_id'] for _, c in repeats)} "
                  f"(each in a different group from its first copy)")

        def identity(case: dict) -> str | int:
            return same_case.get(case["question_id"], case["question_id"])

        # Cases sharing an identity must go to different groups. The greedy fill can
        # paint itself into a corner when that applies, so reshuffle and retry; without
        # repeats or same_case sets every identity is unique and the first pass succeeds.
        for _ in range(200):
            groups: list[list] = [[] for _ in range(n_groups)]
            per_group_type_counts: list[dict[str, int]] = [{} for _ in range(n_groups)]
            per_group_ids: list[set] = [set() for _ in range(n_groups)]
            stuck = False
            for t in sorted(by_type):
                cases = by_type[t]
                random.shuffle(cases)
                for case in cases:
                    room = [g for g in range(n_groups) if len(groups[g]) < n_per_group]
                    if not room:
                        raise RuntimeError(f"Internal assignment error for {label}: all groups are full.")
                    candidates = [g for g in room if identity(case) not in per_group_ids[g]]
                    if not candidates:
                        stuck = True
                        break
                    chosen = min(
                        candidates,
                        key=lambda g: (per_group_type_counts[g].get(t, 0), len(groups[g]), g),
                    )
                    groups[chosen].append(case)
                    per_group_type_counts[chosen][t] = per_group_type_counts[chosen].get(t, 0) + 1
                    per_group_ids[chosen].add(identity(case))
                if stuck:
                    break
            if not stuck:
                break
        else:
            raise RuntimeError(f"Could not keep same-case {label} cases in separate groups after 200 tries.")

        bad_sizes = {i + 1: len(g) for i, g in enumerate(groups) if len(g) != n_per_group}
        if bad_sizes:
            raise RuntimeError(
                f"Internal assignment error for {label}: expected {n_per_group}/group, got {bad_sizes}"
            )
        return groups

    def _sample_from_stratum(self, pool: list, n: int) -> list:
        """Sample n items from pool, drawing from priority_ids first when set."""
        if not self.priority_ids:
            return random.sample(pool, n)
        priority = [r for r in pool if r["question_id"] in self.priority_ids]
        non_priority = [r for r in pool if r["question_id"] not in self.priority_ids]
        n_priority = min(n, len(priority))
        n_fallback = n - n_priority
        return random.sample(priority, n_priority) + random.sample(non_priority, n_fallback)

    def _compute_counts(
        self,
        n_total: int,
        strata_pool: dict[str, list],
        dims: list[str],
    ) -> dict[str, int]:
        """Allocate sample counts to strata, honoring configured category/type ratios when present."""
        if n_total == 0:
            return {k: 0 for k in strata_pool}
        if not strata_pool:
            raise ValueError(f"No strata available; cannot sample {n_total} cases.")

        def split_key(key: str) -> list[str]:
            return key.split(self.STRATUM_SEP) if key else []

        def allocate_integer_budget(items: list[str], weights: dict[str, float], budget: int) -> dict[str, int]:
            if budget < 0:
                raise ValueError(f"Budget cannot be negative: {budget}")
            if not items:
                if budget:
                    raise ValueError(f"Cannot allocate non-zero budget {budget} to an empty item list")
                return {}
            clean_weights = {item: max(0.0, float(weights.get(item, 0.0))) for item in items}
            total_weight = sum(clean_weights.values())
            if total_weight <= 0:
                clean_weights = {item: 1.0 for item in items}
                total_weight = float(len(items))
            raw = {item: clean_weights[item] / total_weight * budget for item in items}
            counts = {item: int(raw[item]) for item in items}
            remainder = budget - sum(counts.values())
            for item in sorted(items, key=lambda x: (raw[x] % 1, x), reverse=True)[:remainder]:
                counts[item] += 1
            return counts

        def key_groups_by_dim(keys: list[str], dim: str) -> dict[str, list[str]]:
            idx = dims.index(dim)
            groups: dict[str, list[str]] = {}
            for key in keys:
                parts = split_key(key)
                if idx >= len(parts):
                    raise ValueError(f"Stratum key {key!r} does not match dimensions {dims!r}")
                groups.setdefault(parts[idx], []).append(key)
            return groups

        def allocate_within_keys(keys: list[str], budget: int) -> dict[str, int]:
            weights = {key: len(strata_pool[key]) for key in keys}
            return allocate_integer_budget(keys, weights, budget)

        all_keys = sorted(strata_pool)

        def allocate_with_optional_category_ratio(keys: list[str], budget: int) -> dict[str, int]:
            if self.category_ratios and "disease_category" in dims:
                category_groups = key_groups_by_dim(keys, "disease_category")
                category_weights = {
                    c: self.category_ratios.get(c, 0.0)
                    for c in category_groups
                }
                if sum(category_weights.values()) <= 0:
                    category_weights = {
                        c: sum(len(strata_pool[key]) for key in keys_for_category)
                        for c, keys_for_category in category_groups.items()
                    }
                category_budgets = allocate_integer_budget(sorted(category_groups), category_weights, budget)
                result: dict[str, int] = {}
                for category, keys_for_category in category_groups.items():
                    result.update(allocate_within_keys(keys_for_category, category_budgets[category]))
                return result
            return allocate_within_keys(keys, budget)

        def redistribute_within_type(type_counts: dict[str, int], type_budget: int) -> dict[str, int]:
            """Redistribute pool overages within a single type's strata before they can
            leak into other types during the global _redistribute_surplus pass.
            If the type's total pool is exhausted before filling type_budget, the
            deficit is parked on the largest-pool stratum so global redistribution
            moves it to whichever other type has room."""
            pool_sizes = {k: len(strata_pool[k]) for k in type_counts}
            for _ in range(len(type_counts) + 1):
                over = sum(max(0, type_counts[k] - pool_sizes[k]) for k in type_counts)
                if not over:
                    break
                type_counts = {k: min(type_counts[k], pool_sizes[k]) for k in type_counts}
                has_room = {k: pool_sizes[k] - type_counts[k] for k in type_counts if type_counts[k] < pool_sizes[k]}
                if not has_room:
                    break
                total_room = sum(has_room.values())
                raw_extra = {k: r / total_room * over for k, r in has_room.items()}
                extra = {k: int(v) for k, v in raw_extra.items()}
                rem = over - sum(extra.values())
                for k in sorted(has_room, key=lambda k: (raw_extra[k] % 1, k), reverse=True)[:rem]:
                    extra[k] += 1
                for k, e in extra.items():
                    type_counts[k] += e
            deficit = type_budget - sum(type_counts.values())
            if deficit > 0:
                # Type pool exhausted; park deficit on the stratum with the largest pool
                # so global _redistribute_surplus relocates it to a type with capacity.
                best = max(type_counts, key=lambda k: pool_sizes[k])
                type_counts[best] += deficit
            return type_counts

        def redistribute_within_group(group_counts: dict[str, int], group_budget: int) -> dict[str, int]:
            """Redistribute pool overages within a category's budget.
            When a type pool is exhausted, surplus is redistributed to other types weighted
            by their configured question_type_ratios (not by capacity), so that overflow from
            scarce types spreads proportionally across remaining types rather than flooding
            the type with the largest pool."""
            pool_sizes = {k: len(strata_pool[k]) for k in group_counts}
            for _ in range(len(group_counts) + 1):
                over = sum(max(0, group_counts[k] - pool_sizes[k]) for k in group_counts)
                if not over:
                    break
                group_counts = {k: min(group_counts[k], pool_sizes[k]) for k in group_counts}
                has_room = {k: pool_sizes[k] - group_counts[k] for k in group_counts if group_counts[k] < pool_sizes[k]}
                if not has_room:
                    break
                if self.question_type_ratios and "question_type" in dims:
                    type_idx = dims.index("question_type")
                    type_wts = {
                        k: self.question_type_ratios.get(
                            k.split(self.STRATUM_SEP)[type_idx] if len(k.split(self.STRATUM_SEP)) > type_idx else "",
                            0.0,
                        )
                        for k in has_room
                    }
                    wsum = sum(type_wts.values())
                    if wsum > 0:
                        raw_extra = {k: type_wts[k] / wsum * over for k in has_room}
                    else:
                        total_room = sum(has_room.values())
                        raw_extra = {k: r / total_room * over for k, r in has_room.items()}
                else:
                    total_room = sum(has_room.values())
                    raw_extra = {k: r / total_room * over for k, r in has_room.items()}
                extra = {k: int(v) for k, v in raw_extra.items()}
                rem = over - sum(extra.values())
                for k in sorted(has_room, key=lambda k: (raw_extra[k] % 1, k), reverse=True)[:rem]:
                    extra[k] += 1
                for k, e in extra.items():
                    group_counts[k] += e
            deficit = group_budget - sum(group_counts.values())
            if deficit > 0:
                best = max(group_counts, key=lambda k: pool_sizes[k])
                group_counts[best] += deficit
            return group_counts

        # Category-first: category ratio is the outer constraint, question_type is applied within
        # each category's budget. Guarantees the global category mix (e.g. 50% Neoplastic) before
        # distributing across types, so type-pool shortfalls don't erode the category target.
        if self.category_first and self.category_ratios and "disease_category" in dims:
            category_groups = key_groups_by_dim(all_keys, "disease_category")
            category_weights = {
                c: self.category_ratios.get(c, 0.0)
                for c in category_groups
            }
            if sum(category_weights.values()) <= 0:
                category_weights = {
                    c: sum(len(strata_pool[key]) for key in keys_for_cat)
                    for c, keys_for_cat in category_groups.items()
                }
            category_budgets = allocate_integer_budget(sorted(category_groups), category_weights, n_total)
            counts: dict[str, int] = {}
            for cat, keys_for_cat in category_groups.items():
                if self.question_type_ratios and "question_type" in dims:
                    type_groups_in_cat = key_groups_by_dim(keys_for_cat, "question_type")
                    type_weights = {
                        t: self.question_type_ratios.get(t, 0.0)
                        for t in type_groups_in_cat
                    }
                    if sum(type_weights.values()) <= 0:
                        type_weights = {
                            t: sum(len(strata_pool[key]) for key in keys_for_type)
                            for t, keys_for_type in type_groups_in_cat.items()
                        }
                    type_budgets_in_cat = allocate_integer_budget(sorted(type_groups_in_cat), type_weights, category_budgets[cat])
                    cat_counts: dict[str, int] = {}
                    for t, keys_for_type in type_groups_in_cat.items():
                        cat_counts.update(allocate_within_keys(keys_for_type, type_budgets_in_cat[t]))
                else:
                    cat_counts = allocate_within_keys(keys_for_cat, category_budgets[cat])
                counts.update(redistribute_within_group(cat_counts, category_budgets[cat]))
            return counts

        # Type is the outer (primary) constraint: study-level type mix is enforced first.
        # Category ratios are then applied within each type's budget, so Neoplastic
        # oversampling is attempted independently per type rather than as a global budget
        # that exhausts unevenly across types.
        if self.question_type_ratios and "question_type" in dims:
            type_groups = key_groups_by_dim(all_keys, "question_type")
            type_weights = {
                t: self.question_type_ratios.get(t, 0.0)
                for t in type_groups
            }
            if sum(type_weights.values()) <= 0:
                type_weights = {
                    t: sum(len(strata_pool[key]) for key in keys_for_type)
                    for t, keys_for_type in type_groups.items()
                }
            type_budgets = allocate_integer_budget(sorted(type_groups), type_weights, n_total)
            counts: dict[str, int] = {}
            for t, keys_for_type in type_groups.items():
                type_counts = allocate_with_optional_category_ratio(keys_for_type, type_budgets[t])
                counts.update(redistribute_within_type(type_counts, type_budgets[t]))
            return counts

        if self.category_ratios and "disease_category" in dims:
            category_groups = key_groups_by_dim(all_keys, "disease_category")
            category_weights = {
                c: self.category_ratios.get(c, 0.0)
                for c in category_groups
            }
            if sum(category_weights.values()) <= 0:
                category_weights = {
                    c: sum(len(strata_pool[key]) for key in keys_for_category)
                    for c, keys_for_category in category_groups.items()
                }
            category_budgets = allocate_integer_budget(sorted(category_groups), category_weights, n_total)
            counts = {}
            for category, keys_for_category in category_groups.items():
                counts.update(allocate_within_keys(keys_for_category, category_budgets[category]))
            return counts

        return allocate_within_keys(all_keys, n_total)

    def _redistribute_surplus(
        self,
        counts: dict[str, int],
        strata_pool: dict[str, list],
        n_total: int,
        label: str,
        dims: list[str] | None = None,
    ) -> dict[str, int]:
        """Cap each stratum at its pool size and redistribute the surplus.

        When dims includes 'question_type' and question_type_ratios are configured, surplus
        is allocated to type groups by configured ratio first, then distributed within each
        type by capacity.  This prevents overflow from scarce types flooding the type with
        the largest pool."""
        if sum(len(v) for v in strata_pool.values()) < n_total:
            raise ValueError(
                f"Cannot draw {n_total} {label} samples — "
                f"total pool size is only {sum(len(v) for v in strata_pool.values())}"
            )

        for _ in range(len(counts) + 1):
            surplus = sum(max(0, counts[k] - len(strata_pool[k])) for k in counts)
            if not surplus:
                break
            counts = {k: min(counts[k], len(strata_pool[k])) for k in counts}
            has_cap = {k: len(strata_pool[k]) - counts[k] for k in counts if counts[k] < len(strata_pool[k])}
            if not has_cap:
                raise ValueError(
                    f"Cannot draw {n_total} {label} samples — "
                    f"total pool size is only {sum(len(v) for v in strata_pool.values())}"
                )

            if self.question_type_ratios and dims and "question_type" in dims:
                type_idx = dims.index("question_type")

                # Group strata (that still have capacity) by question type
                type_strata: dict[str, list[str]] = {}
                for k in has_cap:
                    parts = k.split(self.STRATUM_SEP)
                    t = parts[type_idx] if type_idx < len(parts) else ""
                    type_strata.setdefault(t, []).append(k)

                # Per-type remaining capacity
                type_cap_total = {t: sum(has_cap[k] for k in ks) for t, ks in type_strata.items()}
                type_wts = {t: self.question_type_ratios.get(t, 0.0) for t in type_strata}
                wsum = sum(type_wts.values())

                if wsum > 0:
                    # Allocate surplus to type groups by configured ratio, capped at type capacity
                    type_raw = {t: type_wts[t] / wsum * surplus for t in type_strata}
                    type_alloc = {t: min(int(type_raw[t]), type_cap_total[t]) for t in type_strata}
                    rem_surplus = surplus - sum(type_alloc.values())
                    # Distribute remainder by largest-remainder (skipping capped types)
                    for t in sorted(type_strata, key=lambda t: (type_raw.get(t, 0.0) % 1, t), reverse=True):
                        if rem_surplus <= 0:
                            break
                        if type_alloc[t] < type_cap_total[t]:
                            type_alloc[t] += 1
                            rem_surplus -= 1
                    # If any remainder still (all types capped by int rounding), distribute to first with room
                    for t in sorted(type_strata):
                        if rem_surplus <= 0:
                            break
                        room = type_cap_total[t] - type_alloc[t]
                        if room > 0:
                            add = min(rem_surplus, room)
                            type_alloc[t] += add
                            rem_surplus -= add

                    # Within each type, distribute by stratum capacity
                    raw_extra: dict[str, float] = {}
                    for t, type_n in type_alloc.items():
                        ks = type_strata[t]
                        tot = sum(has_cap[k] for k in ks)
                        for k in ks:
                            raw_extra[k] = (has_cap[k] / tot * type_n) if tot > 0 else (type_n / len(ks))
                else:
                    total_cap = sum(has_cap.values())
                    raw_extra = {k: c / total_cap * surplus for k, c in has_cap.items()}
            else:
                total_cap = sum(has_cap.values())
                raw_extra = {k: c / total_cap * surplus for k, c in has_cap.items()}

            extra = {k: int(v) for k, v in raw_extra.items()}
            rem = surplus - sum(extra.values())
            for k in sorted(has_cap, key=lambda k: (raw_extra[k] % 1, k), reverse=True)[:rem]:
                extra[k] += 1
            for k, e in extra.items():
                counts[k] += e

        if any(counts[k] > len(strata_pool[k]) for k in counts):
            raise RuntimeError(f"Internal allocation error: some {label} strata remain over capacity.")
        if sum(counts.values()) != n_total:
            raise RuntimeError(
                f"Internal allocation error for {label}: expected {n_total}, got {sum(counts.values())}"
            )
        return counts


# ── Figures and tables ────────────────────────────────────────────────────────

# MinerU writes each figure as "![alt](images/<sha>.jpg)", usually followed by a
# <details><summary>TYPE</summary>...</details> block holding its own transcription:
# mermaid for a flowchart, a markdown table for a line chart, extracted labels for
# text_image, or a generic auto-caption for natural_image.
_FIGURE_RE = re.compile(
    r'!\[([^\]]*)\]\(([^)]*)\)'
    r'(?:\s*<details>\s*<summary>([^<]*)</summary>(.*?)</details>)?',
    re.DOTALL,
)
_TABLE_RE = re.compile(r'<table\b.*?</table>', re.DOTALL | re.IGNORECASE)
_MERMAID_RE = re.compile(r'```mermaid\n(.*?)```', re.DOTALL)
_PLACEHOLDER_RE = re.compile(r'\[\[(?:FIG|TABLE)_\d+\]\]')
_FIGURE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

FIGURE_PROMPT_SUFFIX = """
The text contains placeholder tokens such as [[FIG_1]] and [[TABLE_1]]. Each one stands for a figure or table that will be inserted later.
- Copy every placeholder exactly as written, on its own line, in its original position
- Do NOT remove, edit, merge, reorder, or invent placeholders
- Keep figure and table captions (e.g. "Figure 3. ...", "Table 2 ...") next to their placeholder"""


class FigureHandler:
    """Swaps figures and tables for placeholder tokens before LLM cleaning and puts
    them back after, so the cleaner can neither drop them nor mistype a 64-char
    image hash. A figure that resolves to a real image under corpus_root is kept as
    "![](images/<sha>.jpg)" for 05_render_docs.py to embed, and its <details>
    transcription is dropped (the image is the faithful source). Figures that don't
    resolve fall back to their transcription where one is usable; icons below
    min_px are dropped outright. Tables are passed through verbatim.
    """

    def __init__(self, corpus_root: Path, min_px: int):
        self.min_px = min_px
        self.index = {
            p.name: p for p in corpus_root.glob("*/**/vlm/images/*")
            if p.suffix.lower() in _FIGURE_EXTS
        }
        self._size_cache: dict[str, tuple[int, int]] = {}
        self.stats = {"figures": 0, "icons": 0, "unresolved": 0, "transcribed": 0, "tables": 0}
        print(f"  Indexed {len(self.index)} corpus figures under {corpus_root}")

    def _kind(self, src: str) -> str:
        """'figure', 'icon', or 'unresolved'."""
        name = Path(src).name
        path = self.index.get(name)
        if path is None:
            return "unresolved"
        if name not in self._size_cache:
            with Image.open(path) as im:
                self._size_cache[name] = im.size
        w, h = self._size_cache[name]
        return "figure" if min(w, h) >= self.min_px else "icon"

    def count_figures(self, text: str) -> int:
        return sum(1 for m in _FIGURE_RE.finditer(text) if self._kind(m.group(2)) == "figure")

    @staticmethod
    def _transcription(summary: str | None, body: str | None) -> str:
        """Text stand-in for a figure whose image can't be found. Only flowcharts and
        charts carry real content; natural_image/text_image captions are dropped."""
        summary = (summary or "").strip()
        body = (body or "").strip()
        if summary == "flowchart":
            m = _MERMAID_RE.search(body)
            if m:
                try:
                    return mermaid_to_text(m.group(1))
                except ParseError:
                    return ""
            return ""
        if summary in ("natural_image", "text_image") or not body:
            return ""
        return body

    def mask(self, text: str) -> tuple[str, dict[str, str]]:
        """Return (masked_text, {token: original}). Safe to call from one thread only."""
        placeholders: dict[str, str] = {}

        def _token(prefix: str, content: str) -> str:
            tok = f"[[{prefix}_{len(placeholders) + 1}]]"
            placeholders[tok] = content
            return f"\n\n{tok}\n\n"

        def _figure(m: re.Match) -> str:
            _alt, src, summary, body = m.groups()
            kind = self._kind(src)
            if kind == "icon":
                self.stats["icons"] += 1
                return ""
            if kind == "figure":
                self.stats["figures"] += 1
                return _token("FIG", f"![](images/{Path(src).name})")
            self.stats["unresolved"] += 1
            fallback = self._transcription(summary, body)
            if not fallback:
                return ""
            self.stats["transcribed"] += 1
            return _token("FIG", fallback)

        def _table(m: re.Match) -> str:
            self.stats["tables"] += 1
            return _token("TABLE", m.group(0))

        masked = _FIGURE_RE.sub(_figure, text)
        masked = _TABLE_RE.sub(_table, masked)
        return re.sub(r'\n{3,}', '\n\n', masked).strip(), placeholders

    @staticmethod
    def restore(text: str, placeholders: dict[str, str]) -> str | None:
        """Put originals back. None if the cleaner dropped, duplicated, or invented a token."""
        found = _PLACEHOLDER_RE.findall(text)
        if sorted(found) != sorted(placeholders):
            return None
        for tok, content in placeholders.items():
            text = text.replace(tok, content)
        return text


# ── Source cleaning ───────────────────────────────────────────────────────────

class SourceCleaner:
    def __init__(
        self,
        provider: str,
        model: str,
        local_base_url: str,
        system_prompt: str,
        max_workers: int,
        figure_handler: FigureHandler | None = None,
    ):
        self.provider = provider
        self.model = model
        self.system_prompt = system_prompt + (FIGURE_PROMPT_SUFFIX if figure_handler else "")
        self.max_workers = max_workers
        self.figure_handler = figure_handler
        self.client = self._make_client(local_base_url)

    def _make_client(self, local_base_url: str) -> OpenAI:
        if self.provider == "openai":
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.provider == "together":
            return OpenAI(api_key=os.getenv("TOGETHER_API_KEY"), base_url="https://api.together.xyz/v1")
        elif self.provider == "fireworks":
            return OpenAI(api_key=os.getenv("FIREWORKS_API_KEY"), base_url="https://api.fireworks.ai/inference/v1")
        elif self.provider == "local":
            return OpenAI(api_key="local", base_url=local_base_url)
        else:
            raise ValueError(
                f"Unknown provider {self.provider!r}. Use 'openai', 'together', 'fireworks', or 'local'."
            )

    def clean(self, unique_texts: dict[str, str], key_to_question_ids: dict[str, list[str]] | None = None) -> dict[str, str]:
        """Clean all unique source texts in parallel; returns a cache keyed by SHA-256 text hash."""
        print(f"  Cleaning with {self.provider}/{self.model} ({self.max_workers} workers) ...")
        cache: dict[str, str] = {}
        # Mask up front on this thread: FigureHandler keeps shared stats and a size cache.
        masked = {
            key: self.figure_handler.mask(raw) if self.figure_handler else (raw, {})
            for key, raw in unique_texts.items()
        }
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._clean_one, key, text, (key_to_question_ids or {}).get(key, []), placeholders): key
                for key, (text, placeholders) in masked.items()
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Cleaning sources"):
                key, cleaned = future.result()
                cache[key] = cleaned
        return cache

    def _clean_one(self, cache_key: str, raw_text: str, question_ids: list[str],
                   placeholders: dict[str, str] | None = None) -> tuple[str, str]:
        """raw_text is already masked when placeholders is non-empty."""
        placeholders = placeholders or {}
        extra = {}
        if self.provider == "openai" and self.model in ("gpt-5", "gpt-5-mini"):
            extra["reasoning_effort"] = "minimal"
        else:
            extra["temperature"] = 0

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    **extra,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": raw_text},
                    ],
                )
                cleaned = response.choices[0].message.content.strip()
                restored = FigureHandler.restore(cleaned, placeholders)
                if restored is not None:
                    return cache_key, restored
                print(f"\n  Placeholder mismatch (attempt {attempt + 1}): expected {sorted(placeholders)}, "
                      f"got {sorted(_PLACEHOLDER_RE.findall(cleaned))} — retrying. question_ids={question_ids}")
            except Exception as e:
                wait = 2 ** attempt
                print(f"\n  API error (attempt {attempt + 1}): {e} — retrying in {wait}s")
                time.sleep(wait)

        print(f"\n  WARNING: all retries failed — returning raw text. question_ids={question_ids} cache_key={cache_key}")
        # fall back to raw on repeated failure (figures still resolved, <details> still dropped)
        return cache_key, FigureHandler.restore(raw_text, placeholders)


# ── Module-level helpers ──────────────────────────────────────────────────────

def parse_doc_ids(used_sources: str) -> list[int]:
    # Brackets are the instructed format ("[Document ID N]") but local models
    # sometimes drop them, more often when citing a single document -- match
    # both "[Document ID N]" and bare "Document ID N".
    return [int(x) for x in re.findall(r'\[?Document(?:\s+ID)?\s+(\d+)\]?', used_sources or "")]


def _check_figures(cache: dict[str, str], handler: FigureHandler) -> None:
    """Fail loudly if any cleaned source still carries MinerU figure debris or
    points at an image 05_render_docs.py won't be able to embed."""
    problems = []
    for key, text in cache.items():
        for pattern, what in ((r'<details>', "<details> block"), (r'```mermaid', "mermaid code"),
                              (_PLACEHOLDER_RE.pattern, "unrestored placeholder")):
            if re.search(pattern, text):
                problems.append(f"{key[:12]}: {what}")
        for m in _FIGURE_RE.finditer(text):
            if handler._kind(m.group(2)) != "figure":
                problems.append(f"{key[:12]}: unresolvable image {m.group(2)}")
    if problems:
        raise RuntimeError("Figure check failed:\n  " + "\n  ".join(problems))


def text_cache_key(text: str) -> str:
    """Stable cache key for source-text deduplication without prefix collisions."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_case(case_index: int, row: dict, prevalence_map: dict, cache: dict) -> dict:
    retrieved_docs = json.loads(row["retrieved_documents"])
    answer_options = json.loads(row["answer_options"])
    cleaned_sources = []
    for doc_id in parse_doc_ids(row.get("used_sources", "")):
        idx = doc_id - 1
        if 0 <= idx < len(retrieved_docs):
            raw = str(retrieved_docs[idx])
            text = cache.get(text_cache_key(raw), raw)
            cleaned_sources.append({"document_id": doc_id, "text": text})
    return {
        "case_index": case_index,
        "question_id": row["question_id"],
        "disease_prevalence": prevalence_map.get(row["question_id"], "unknown"),
        "question": row["question"],
        "answer_options": answer_options,
        "correct_choice": row["correct_choice"],
        "llm_chosen_answer": row["llm_response"],
        "llm_is_correct": row["llm_response"].strip() == row["correct_choice"].strip(),
        "used_sources": cleaned_sources,
    }


def print_distribution(groups: list[list], type_map: dict, category_map: dict, prevalence_map: dict, structure_map: dict) -> None:
    """Print per-group question type and correctness counts as a sanity check."""
    all_types = sorted({type_map.get(r["question_id"], "unknown") for g in groups for r in g})
    header = f"  {'group':<12}  {'correct':>7}  {'incorrect':>9}  " + "  ".join(f"{t:<12}" for t in all_types)
    print(header)
    for g_idx, group_cases in enumerate(groups, start=1):
        n_correct = sum(1 for r in group_cases if r["llm_response"].strip() == r["correct_choice"].strip())
        n_incorrect = len(group_cases) - n_correct
        type_counts = {t: 0 for t in all_types}
        for r in group_cases:
            t = type_map.get(r["question_id"], "unknown")
            if t in type_counts:
                type_counts[t] += 1
        row_str = (
            f"  {f'group_{g_idx:02d}':<12}  {n_correct:>7}  {n_incorrect:>9}  "
            + "  ".join(f"{type_counts[t]:<12}" for t in all_types)
        )
        print(row_str)

    # Study-level category distribution
    print()
    all_cats = sorted({category_map.get(r["question_id"], "unknown") for g in groups for r in g})
    cat_counts: dict[str, int] = {c: 0 for c in all_cats}
    for g in groups:
        for r in g:
            c = category_map.get(r["question_id"], "unknown")
            if c in cat_counts:
                cat_counts[c] += 1
    print("  Study-level category distribution:")
    for cat, cnt in sorted(cat_counts.items()):
        print(f"    {cat:<30}: {cnt}")

    all_prevs = sorted({prevalence_map.get(r["question_id"], "unknown") for g in groups for r in g})
    prev_counts: dict[str, int] = {p: 0 for p in all_prevs}
    for g in groups:
        for r in g:
            p = prevalence_map.get(r["question_id"], "unknown")
            if p in prev_counts:
                prev_counts[p] += 1
    print("  Study-level prevalence distribution:")
    for prev, cnt in sorted(prev_counts.items()):
        print(f"    {prev:<30}: {cnt}")

    all_structs = sorted({structure_map.get(r["question_id"], "unknown") for g in groups for r in g})
    struct_counts: dict[str, int] = {s: 0 for s in all_structs}
    for g in groups:
        for r in g:
            s = structure_map.get(r["question_id"], "unknown")
            if s in struct_counts:
                struct_counts[s] += 1
    print("  Study-level question structure distribution:")
    for struct, cnt in sorted(struct_counts.items()):
        print(f"    {struct:<30}: {cnt}")


# ── Hand-picked groups ────────────────────────────────────────────────────────

# Slot name in the picks file -> whether the AI must be right on the cases listed there.
FIXED_GROUP_KEYS = {"ai_correct": True, "ai_wrong": False, "pubmed_ai_correct": True, "pubmed_ai_wrong": False}


def load_fixed_groups(cfg: Config, usable_rows: list[dict], excluded_ids: set[str],
                      max_figures=None) -> list[list[dict]]:
    """Hand-picked groups instead of sampling (fixed_groups: {file, section} in the config).

    Each group in the picks file lists ai_correct / ai_wrong (ids from input_csv) and
    optionally pubmed_ai_correct / pubmed_ai_wrong (PMC ids from pubmed_input_csv).
    Every id must pass the filters sampling would apply (usable_rows has them applied
    already; PubMed rows get the same citation, source-count and figure checks), stay
    off the exclusion lists, and sit in the slot that matches the AI's actual answer.
    Any miss stops the run, so a stale picks file can't slip through.
    """
    path, section = Path(cfg.fixed_groups["file"]), cfg.fixed_groups["section"]
    picks = yaml.safe_load(path.read_text(encoding="utf-8"))[section]
    names = sorted(picks)
    if len(names) != cfg.n_groups:
        raise SystemExit(f"{path} [{section}] has {len(names)} groups, but n_groups is {cfg.n_groups}")
    print(f"\n  Hand-picked groups from {path} [{section}] (no sampling)")

    pools = {"medqa": {r["question_id"]: r for r in usable_rows}, "pubmed": {}}
    if any(key.startswith("pubmed_") for group in picks.values() for key in group):
        if not cfg.pubmed_input_csv:
            raise SystemExit("fixed_groups lists PubMed cases, but pubmed_input_csv is not set")
        with open(cfg.pubmed_input_csv, newline="", encoding="utf-8") as f:
            pools["pubmed"] = {
                r["question_id"]: r for r in csv.DictReader(f)
                if DataLoader._has_valid_llm_answer(r)
                and DataLoader._has_parseable_retrieved_documents(r)
                and DataLoader._citations_resolve(r)
                and (cfg.max_used_sources is None or len(parse_doc_ids(r["used_sources"])) <= cfg.max_used_sources)
                and (max_figures is None or max_figures(r) <= cfg.max_figures_per_source)
            }

    problems: list[str] = []
    groups: list[list[dict]] = []
    for name in names:
        rows = []
        for key, ids in picks[name].items():
            if key not in FIXED_GROUP_KEYS:
                problems.append(f"{name}: unknown slot {key!r} (use {', '.join(FIXED_GROUP_KEYS)})")
                continue
            pool = pools["pubmed" if key.startswith("pubmed_") else "medqa"]
            for qid in map(str, ids or []):
                where = f"{name}/{key}/{qid}"
                row = pool.get(qid)
                if qid in excluded_ids:
                    problems.append(f"{where}: on an exclusion list (exclude_ids_from)")
                elif row is None:
                    problems.append(f"{where}: not usable (not in the results CSV, or dropped by a sampling filter)")
                elif (row["llm_response"].strip() == row["correct_choice"].strip()) != FIXED_GROUP_KEYS[key]:
                    problems.append(f"{where}: the AI is {'wrong' if FIXED_GROUP_KEYS[key] else 'right'} on this case")
                else:
                    rows.append(row)
        random.shuffle(rows)
        groups.append(rows)
    if problems:
        raise SystemExit("fixed_groups check failed:\n  " + "\n  ".join(problems))

    shown = {}
    for g_idx, rows in enumerate(groups, start=1):
        for r in rows:
            shown.setdefault(r["question_id"], []).append(g_idx)
    repeats = {qid: gs for qid, gs in shown.items() if len(gs) > 1}
    n_pubmed = sum(1 for qid in shown if qid in pools["pubmed"])
    print(f"  {len(shown)} distinct cases ({n_pubmed} PubMed); "
          f"{'shown to more than one group: ' + str(repeats) if repeats else 'none repeated across groups'}")
    return groups


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Prepare reader study JSON files from LLM RAG results.")
    parser.add_argument("--config", default="configs/reader_study/reader_study_sample_questions.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Sample and print distributions without cleaning sources or writing files")
    parser.add_argument("--output-dir", default=None,
                        help="Override the config's output_dir (00_pipeline.py points this at the arm's stage folder)")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    if cfg.output_dir is None and not args.dry_run:
        parser.error(f"{args.config} has no output_dir; pass --output-dir (00_pipeline.py does this per arm)")
    random.seed(cfg.random_seed)

    # Load and filter data
    data = DataLoader(
        cfg.input_csv,
        cfg.categories_csv,
        cfg.exclude_visual,
        cfg.max_used_sources,
        cfg.category_merge_map,
        cfg.allowed_question_types,
        cfg.allowed_question_structures,
    ).load()

    excluded_ids: set[str] = set()
    if cfg.exclude_ids_from:
        for pattern in cfg.exclude_ids_from:
            for path in glob.glob(pattern, recursive=True):
                with open(path, encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, dict):
                    items = next((v for v in items.values() if isinstance(v, list)), [])
                for item in items:
                    if isinstance(item, dict):
                        for key in ("question_id", "id", "qid", "ID"):
                            if key in item:
                                excluded_ids.add(str(item[key]))
                                break
        before = len(data.rows)
        data.rows = [r for r in data.rows if r["question_id"] not in excluded_ids]
        print(f"  Excluded {before - len(data.rows)} questions already used in {cfg.exclude_ids_from} ({len(data.rows)} remaining)")

    figure_handler: FigureHandler | None = None
    if cfg.keep_figures or cfg.max_figures_per_source is not None:
        figure_handler = FigureHandler(cfg.corpus_root, cfg.min_figure_px)

    _max_figures = None
    if cfg.max_figures_per_source is not None:
        def _max_figures(row: dict) -> int:
            docs = json.loads(row["retrieved_documents"])
            return max(figure_handler.count_figures(str(docs[i - 1])) for i in parse_doc_ids(row["used_sources"]))
        before = len(data.rows)
        data.rows = [r for r in data.rows if _max_figures(r) <= cfg.max_figures_per_source]
        print(f"  Excluded {before - len(data.rows)} questions citing a source with >{cfg.max_figures_per_source} figures ({len(data.rows)} remaining)")

    priority_ids: set[str] | None = None
    if cfg.difficulty_csv and cfg.priority_difficulties:
        with open(cfg.difficulty_csv, newline="", encoding="utf-8") as f:
            priority_ids = {
                row["question_id"].strip()
                for row in csv.DictReader(f)
                if row.get("difficulty", "").strip() in cfg.priority_difficulties
            }
        print(f"  Loaded {len(priority_ids)} priority question IDs (difficulties: {cfg.priority_difficulties}) from {cfg.difficulty_csv}")

    same_case = {qid: i for i, ids in enumerate(cfg.same_case_ids) for qid in ids}
    if cfg.fixed_groups:
        groups = load_fixed_groups(cfg, data.rows, excluded_ids, _max_figures)
    else:
        sampler = StratifiedSampler(
            data.prevalence_map,
            data.type_map,
            data.category_map,
            cfg.question_type_ratios,
            cfg.category_ratios,
            priority_ids=priority_ids,
            category_first=cfg.category_first,
        )

        # Build correct/incorrect pools with joint stratum keys
        correct_pool: dict[str, list] = {}
        incorrect_pool: dict[str, list] = {}
        for r in data.rows:
            if r["llm_response"].strip() == r["correct_choice"].strip():
                key = sampler.get_stratum_key(r, cfg.correct_strata_dimensions)
                if key:
                    correct_pool.setdefault(key, []).append(r)
            else:
                key = sampler.get_stratum_key(r, cfg.incorrect_strata_dimensions)
                if key:
                    incorrect_pool.setdefault(key, []).append(r)

        print(f"  Correct pool:   { {k: len(v) for k, v in sorted(correct_pool.items())} }")
        print(f"  Incorrect pool: { {k: len(v) for k, v in sorted(incorrect_pool.items())} }")

        n_correct_total = cfg.n_groups * cfg.n_correct
        n_incorrect_total = cfg.n_groups * cfg.n_incorrect
        print(f"\n  Sampling {n_correct_total} correct cases ({cfg.n_correct}/group):")
        correct_groups = sampler.sample_to_groups(
            correct_pool, n_correct_total, cfg.n_groups, "correct", cfg.correct_strata_dimensions,
            same_case=same_case,
        )
        print(f"  Sampling {n_incorrect_total} incorrect cases ({cfg.n_incorrect}/group):")
        incorrect_groups = sampler.sample_to_groups(
            incorrect_pool, n_incorrect_total, cfg.n_groups, "incorrect", cfg.incorrect_strata_dimensions,
            allow_reuse=cfg.reuse_incorrect_if_short, same_case=same_case,
        )

        groups: list[list] = []
        for g in range(cfg.n_groups):
            group_cases = correct_groups[g] + incorrect_groups[g]
            random.shuffle(group_cases)
            groups.append(group_cases)

    # A same-case pair could still meet across the correct/incorrect split (one copy
    # answered right, the other wrong). Fail loudly rather than ship it.
    for g_idx, group_cases in enumerate(groups, start=1):
        seen: dict = {}
        for r in group_cases:
            ident = same_case.get(r["question_id"], r["question_id"])
            if ident in seen:
                raise RuntimeError(
                    f"group_{g_idx:02d} has the same case twice: {seen[ident]} and {r['question_id']}"
                )
            seen[ident] = r["question_id"]

    for g_idx, group_cases in enumerate(groups, start=1):
        n_correct_actual = sum(
            1 for r in group_cases
            if r["llm_response"].strip() == r["correct_choice"].strip()
        )
        n_incorrect_actual = len(group_cases) - n_correct_actual
        if n_correct_actual != cfg.n_correct or n_incorrect_actual != cfg.n_incorrect:
            raise RuntimeError(
                f"group_{g_idx:02d} quota violation: expected "
                f"{cfg.n_correct} correct + {cfg.n_incorrect} incorrect, got "
                f"{n_correct_actual} correct + {n_incorrect_actual} incorrect"
            )

    n_per_group = cfg.n_correct + cfg.n_incorrect
    print(f"\n  {cfg.n_groups} groups x {n_per_group} cases ({cfg.n_correct} correct + {cfg.n_incorrect} incorrect) = {cfg.n_groups * n_per_group} total (seed={cfg.random_seed})")

    if priority_ids is not None:
        all_sampled = [r for g in groups for r in g]
        n_priority = sum(1 for r in all_sampled if r["question_id"] in priority_ids)
        n_fallback = len(all_sampled) - n_priority
        total = len(all_sampled)
        print(f"\n  Difficulty priority breakdown ({cfg.difficulty_csv}, levels={cfg.priority_difficulties}):")
        print(f"    Priority (medium/hard) : {n_priority:4d} / {total} ({n_priority / total * 100:.1f}%)")
        print(f"    Fallback (easy)        : {n_fallback:4d} / {total} ({n_fallback / total * 100:.1f}%)")

    if cfg.guideline_report_csv:
        with open(cfg.guideline_report_csv, newline="", encoding="utf-8") as f:
            guideline_ids = {row["question_id"].strip() for row in csv.DictReader(f)}
        all_sampled = [r for g in groups for r in g]
        n_guideline = sum(1 for r in all_sampled if r["question_id"] in guideline_ids)
        total = len(all_sampled)
        print(f"\n  Guideline source breakdown ({cfg.guideline_report_csv}):")
        print(f"    From guidelines : {n_guideline:4d} / {total} ({n_guideline / total * 100:.1f}%)")
        print(f"    From outside    : {total - n_guideline:4d} / {total} ({(total - n_guideline) / total * 100:.1f}%)")

    print("\n  Per-group question type and correctness distribution:")
    print_distribution(groups, data.type_map, data.category_map, data.prevalence_map, data.structure_map)

    if args.dry_run:
        print("\nDry run complete — no files written.")
        return

    # Collect unique source texts using full-content hashes to avoid prefix collisions.
    sampled = [case for g in groups for case in g]
    unique_texts: dict[str, str] = {}
    for row in sampled:
        retrieved_docs = json.loads(row["retrieved_documents"])
        for doc_id in parse_doc_ids(row.get("used_sources", "")):
            idx = doc_id - 1
            if 0 <= idx < len(retrieved_docs):
                raw = str(retrieved_docs[idx])
                unique_texts.setdefault(text_cache_key(raw), raw)

    total_chunks = sum(len(parse_doc_ids(r["used_sources"])) for r in sampled)
    print(f"  {total_chunks} total source chunks, {len(unique_texts)} unique")

    key_to_question_ids: dict[str, list[str]] = {}
    for row in sampled:
        retrieved_docs = json.loads(row["retrieved_documents"])
        for doc_id in parse_doc_ids(row.get("used_sources", "")):
            idx = doc_id - 1
            if 0 <= idx < len(retrieved_docs):
                key = text_cache_key(str(retrieved_docs[idx]))
                key_to_question_ids.setdefault(key, []).append(row["question_id"])

    # Clean source texts with LLM (or skip)
    keep = figure_handler if cfg.keep_figures else None
    if cfg.clean_sources:
        cache = SourceCleaner(
            cfg.provider, cfg.model, cfg.local_base_url, cfg.system_prompt, cfg.max_workers, keep,
        ).clean(unique_texts, key_to_question_ids)
    else:
        print("  Skipping LLM cleaning (clean_sources: false)")
        cache = {key: FigureHandler.restore(*keep.mask(raw)) for key, raw in unique_texts.items()} if keep else {}

    if keep:
        s = keep.stats
        print(f"  Figures: {s['figures']} kept, {s['icons']} icons dropped, {s['unresolved']} unresolved "
              f"({s['transcribed']} kept as text); {s['tables']} tables passed through")
        _check_figures(cache, keep)

    # Write one JSON file per group
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    print()
    for g_idx, group_rows in enumerate(groups, start=1):
        cases = [build_case(i + 1, row, data.prevalence_map, cache) for i, row in enumerate(group_rows)]
        group_dir = cfg.output_dir / f"group_{g_idx:02d}"
        group_dir.mkdir(parents=True, exist_ok=True)
        out_path = group_dir / f"group_{g_idx:02d}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)
        type_counts: dict[str, int] = {}
        for c in cases:
            qt = data.type_map.get(c["question_id"], "unknown")
            type_counts[qt] = type_counts.get(qt, 0) + 1
        n_inc = sum(1 for c in cases if not c["llm_is_correct"])
        print(f"  group_{g_idx:02d}/group_{g_idx:02d}.json  {len(cases)} cases  {n_inc} incorrect  {type_counts}")

    cleaned_note = f"{len(unique_texts)} unique cleaned" if cfg.clean_sources else "raw (no cleaning)"
    print(f"\nSaved {cfg.n_groups} groups -> {cfg.output_dir}/group_XX/group_XX.json")
    print(f"  {total_chunks} source chunks ({cleaned_note})")
    if cfg.clean_sources:
        print(f"  Run 02_doc_highlighting.py to add highlights to relevant lines.")


if __name__ == "__main__":
    main()

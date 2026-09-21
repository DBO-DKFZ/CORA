import csv
import json
import os
import re
import time
import argparse
import yaml
import random
import threading
import tqdm
import chromadb
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from sentence_transformers import CrossEncoder
from together import Together
from dotenv import load_dotenv
from typing import Dict, List, Tuple
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


REQUIRED_KEYS = ("input_json", "output_dir", "verbose", "embed_model", "chroma_path", "collection_name")


def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    return cfg


PLANNING_PROMPT = (
    "You are an intelligent retrieval planning agent for medical questions. "
    "Your job is to analyze the question and decide the best retrieval strategy. "
    "Think step-by-step about what information is needed."
)
REWRITE_PROMPT = (
    "You are a query reformulation expert. "
    "Rewrite medical questions to optimize retrieval from knowledge bases. "
    "Make queries more specific, add medical terminology, and focus on key concepts."
)
CRITIQUE_PROMPT = (
    "You are a critical evaluator of retrieved information. "
    "Assess whether the retrieved documents contain sufficient information "
    "to answer the question accurately. Be strict in your evaluation."
)


class AgenticRetriever:
    def __init__(
        self,
        input_file: str,
        output_dir: str,
        chroma_path: str,
        collection_name: str,
        embed_model,
        books_collection_name: str = "books",
        top_k: int = 3,
        verbose: bool = False,
        max_iterations: int = 3,
        enable_query_decomposition: bool = True,
        enable_self_critique: bool = True,
        agent_model: str = "openai/gpt-oss-120b",
        confidence_threshold: float = 0.7,
        provider: str = "together",
        local_base_url: str = "http://localhost:8000/v1",
        rerun_fallbacks: bool = False,
        categories_csv: str = None,
        question_structure_filter: List[str] = None,
        collection_description: str = None,
        books_collection_description: str = None,
        always_search_primary: bool = False,
        critique_strategy: str = "top_n",
        critique_truncate_chars: int = 500,
        critique_max_docs: int = 5,
        critique_max_chars: int = 32000,
        critique_per_doc_max_chars: int = 6000,
        output_critique_docs_only: bool = False,
        integrated_reranking: bool = True,
        reranker_model: str = "mixedbread-ai/mxbai-rerank-large-v1",
        reranker_candidate_pool_size: int = 100,
        reranker_top_k: int = 10,
        reranker_batch_size: int = 16,
        reranker_device: str = None,
    ):
        load_dotenv()
        self.input_file = input_file
        self.output_dir = output_dir
        self.embed_model = embed_model
        self.top_k = top_k
        self.verbose = verbose
        self.max_iterations = max_iterations
        self.enable_query_decomposition = enable_query_decomposition
        self.enable_self_critique = enable_self_critique
        self.agent_model = agent_model
        self.confidence_threshold = confidence_threshold
        self.rerun_fallbacks = rerun_fallbacks
        self.categories_csv = categories_csv
        self.question_structure_filter = question_structure_filter
        # What each collection actually contains, in prose, for the planner and
        # the critic. Without these the planner is asked to choose between "the
        # primary medical collection" and "the books collection" — two labels
        # with no content — so it cannot discriminate and picks both: on the
        # ophthalmology run it chose "both" for 94% of questions and "primary"
        # alone for 4 of 1,107. Left unset, the prompts keep that original
        # wording so existing configs behave exactly as before.
        self.collection_description = collection_description
        self.books_collection_description = books_collection_description
        # Guarantee the primary collection is searched for every question, so
        # the planner's only choice is primary-alone vs primary+books. Told what
        # each collection holds, the urology planner routed 69% of questions to
        # the books alone and to the guidelines alone for 7 of 254 — which means
        # the guideline corpus went unmeasured on most of the set. Enforced in
        # _normalize_collections as well as in the prompt, because the planner is
        # an LLM writing JSON and cannot be relied on to honour an instruction.
        self.always_search_primary = always_search_primary
        # How the retrieved documents are presented to the critic.
        #
        #   "truncate" (default) — every document, cut to critique_truncate_chars.
        #       The original behaviour, kept so existing configs are unchanged.
        #       Its problem is that the cut dominates: urology chunks average
        #       1,298 chars, so a 500-char cap showed the critic 19% of the text
        #       it was judging, and the cost grows every iteration because the
        #       document set is cumulative (measured 1.82x redundancy).
        #   "top_n" — the critique_max_docs best documents, complete.
        #       Ranked by true vector distance, not list position: documents
        #       arrive blocked by collection, so a plain slice took 85%
        #       guidelines at positions 0-9 and 94% books from position 10.
        #       Fixed-size, so it does not grow with iterations.
        if critique_strategy not in ("truncate", "top_n"):
            raise ValueError(
                f"critique_strategy must be 'truncate' or 'top_n', got {critique_strategy!r}")
        self.critique_strategy = critique_strategy
        self.critique_truncate_chars = critique_truncate_chars
        self.critique_max_docs = critique_max_docs
        self.critique_max_chars = critique_max_chars
        self.critique_per_doc_max_chars = critique_per_doc_max_chars
        self.output_critique_docs_only = output_critique_docs_only
        self.integrated_reranking = integrated_reranking
        self.reranker_top_k = reranker_top_k
        self.reranker_candidate_pool_size = reranker_candidate_pool_size
        self.reranker_batch_size = reranker_batch_size
        self.reranker = None
        if self.integrated_reranking and self.reranker_top_k is not None:
            # The saved set in agentic_retrieval is the embedding-distance top
            # reranker_top_k, reranked in place — the critic's top
            # critique_max_docs is only guaranteed to survive into it because
            # it's a shorter prefix of that same distance ranking. If
            # reranker_top_k were smaller, the saved set would be a strict
            # subset of what the critic verified, silently breaking that
            # guarantee.
            assert self.reranker_top_k >= self.critique_max_docs, (
                f"reranker_top_k ({self.reranker_top_k}) must be >= critique_max_docs "
                f"({self.critique_max_docs}) so the critic-judged-sufficient documents "
                f"are guaranteed to end up in the saved output.")
        if self.integrated_reranking:
            # Loaded once per process, not per question: it's a torch model, and
            # process() fans questions out over a ThreadPoolExecutor, so a single
            # shared instance (guarded by _reranker_lock below) is reused across
            # worker threads instead of reloading it per question.
            if verbose:
                print(f"Loading reranker: {reranker_model}")
            self.reranker = CrossEncoder(reranker_model, device=reranker_device)
            if verbose:
                print("Reranker loaded.\n")
        self._reranker_lock = threading.Lock()

        os.makedirs(output_dir, exist_ok=True)
        provider = provider.lower()
        if provider == "openai":
            self.agent_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif provider == "together":
            self.agent_client = Together(api_key=os.getenv("TOGETHER_API_KEY"))
        elif provider == "fireworks":
            self.agent_client = OpenAI(
                base_url="https://api.fireworks.ai/inference/v1",
                api_key=os.getenv("FIREWORKS_API_KEY"),
            )
        elif provider == "local":
            self.agent_client = OpenAI(base_url=local_base_url, api_key="none")
        else:
            raise ValueError(f"Unknown provider: {provider}")

        chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collection = chroma_client.get_collection(name=collection_name)
        self.books_collection = chroma_client.get_collection(name=books_collection_name)

    # ------------------------------------------------------------------ #
    #  LLM calls                                                           #
    # ------------------------------------------------------------------ #

    def _call_agent(self, system_prompt: str, user_prompt: str) -> str:
        while True:
            try:
                response = self.agent_client.chat.completions.create(
                    model=self.agent_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = response.choices[0].message.content
                # A successful call can still come back with content=None (seen
                # on Fireworks/minimax-m3, no exception raised). Left unhandled,
                # this propagates past _parse_json's .strip() as an
                # AttributeError, out of the worker thread, and kills the
                # entire process() run for every in-flight question — not just
                # this one. Treat it as a retryable failure, same as a network
                # exception, rather than let it surface.
                if not content:
                    if self.verbose:
                        print(f"[RETRY] empty response content (finish_reason="
                              f"{response.choices[0].finish_reason!r}) — retrying in 5s...")
                    time.sleep(5)
                    continue
                return content
            except Exception as e:
                if self.verbose:
                    print(f"[RETRY] {e} — retrying in 5s...")
                time.sleep(5)

    def _parse_json(self, response: str, fallback: dict) -> dict:
        text = re.sub(r'^```(?:json)?\s*', '', response.strip())
        text = re.sub(r'\s*```$', '', text).strip()
        parsed = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(1))
                except json.JSONDecodeError:
                    parsed = None
        if parsed is None:
            return fallback
        # A reply can be valid JSON and still omit keys the caller indexes into
        # directly. That used to escape the fallback entirely — the fallback is
        # only reached when parsing fails outright — and a critique missing
        # "recommendation" then killed the whole run via KeyError, because a
        # worker exception propagates out of fut.result() and aborts every
        # remaining question. Backfilling the fallback's keys keeps the contract
        # the callers rely on while preserving whatever the model did return.
        if isinstance(parsed, dict) and isinstance(fallback, dict):
            for k, v in fallback.items():
                parsed.setdefault(k, v)
        return parsed

    # ------------------------------------------------------------------ #
    #  Agentic pipeline steps                                              #
    # ------------------------------------------------------------------ #

    def _corpora_block(self) -> str:
        """The two collections described in prose, for prompts that must choose
        between them or judge what they could plausibly contain. Returns "" when
        neither description is configured, which leaves the prompts as they were."""
        if not (self.collection_description or self.books_collection_description):
            return ""
        lines = ["\n        AVAILABLE COLLECTIONS:"]
        if self.collection_description:
            lines.append(f'        - "primary": {" ".join(self.collection_description.split())}')
        if self.books_collection_description:
            lines.append(f'        - "books": {" ".join(self.books_collection_description.split())}')
        return "\n".join(lines) + "\n"

    def _normalize_collections(self, chosen) -> List[str]:
        """Coerce the planner's collection choice into a valid, canonically
        ordered list.

        The planner is an LLM writing JSON, so this absorbs a bare string
        ("books"), unknown collection names, and an empty list. When
        always_search_primary is set it also adds "primary" if the planner left
        it out, which is what makes books-alone unreachable rather than merely
        discouraged. With the flag off the choice passes through untouched apart
        from ordering, so existing configs behave exactly as before.
        """
        if isinstance(chosen, str):
            chosen = [chosen]
        # Case- and whitespace-insensitive: "Primary" is a choice, not a typo to
        # be silently replaced by the fallback.
        chosen = {str(c).strip().lower() for c in (chosen or [])}
        valid = [c for c in ("primary", "books") if c in chosen]
        if self.always_search_primary and "primary" not in valid:
            valid.insert(0, "primary")
        return valid or ["primary"]

    def plan_retrieval_strategy(self, question: str) -> dict:
        """Ask the LLM which collections to search, whether to decompose, and what concepts to focus on."""
        corpora = self._corpora_block()
        if self.always_search_primary:
            choose = ('1. Should we search "primary" alone, or "primary" together with '
                      '"books"? The primary collection is searched for every question, so '
                      'the only decision is whether to add the books collection to it. Add '
                      '"books" when the question needs what a textbook holds and the primary '
                      'collection is unlikely to carry it; choose "primary" alone when the '
                      'primary collection can answer the question on its own, since passages '
                      'that cannot contain the answer add noise.')
        elif corpora:
            choose = ("1. Which collection(s) should we search, given what each one contains? "
                      "Choose only the collection(s) likely to hold the answer — searching one "
                      "that cannot contain it adds noise.")
        else:
            choose = "1. Should we search the primary medical collection, books collection, or both?"
        prompt = f"""
        Analyze this medical question and plan the retrieval strategy.

        QUESTION: {question}
{corpora}
        Determine:
        {choose}
        2. Does this question require multiple sub-queries (e.g., definition + mechanism + treatment)?
        3. What are the key medical concepts/terms to focus on?

        Return a JSON object with:
        {{
            "collections_to_search": ["primary", "books"],
            "requires_decomposition": true/false,
            "key_concepts": ["concept1", "concept2"],
            "reasoning": "1-2 line explanation"
        }}
        """
        strategy = self._parse_json(self._call_agent(PLANNING_PROMPT, prompt), fallback={
            "collections_to_search": ["primary"],
            "requires_decomposition": False,
            "key_concepts": [],
            "reasoning": "Default fallback strategy",
        })
        strategy["collections_to_search"] = self._normalize_collections(
            strategy.get("collections_to_search"))
        return strategy

    def decompose_query(self, question: str) -> List[str]:
        """Break a complex question into 2-3 focused sub-queries for better retrieval."""
        prompt = f"""
        Break this complex medical question into 2-3 focused sub-queries for better retrieval.

        QUESTION: {question}

        Return a JSON array of sub-queries:
        ["sub-query 1", "sub-query 2", "sub-query 3"]

        If the question is already simple, return just the original question in an array.
        """
        response = self._call_agent(REWRITE_PROMPT, prompt)
        try:
            result = json.loads(response)
            return result if isinstance(result, list) else [question]
        except json.JSONDecodeError:
            return [question]

    def reformulate_query(self, query: str, iteration: int, gaps: List[str] = None) -> str:
        """Rewrite a query for a specific iteration, progressively broadening the search."""
        gaps_section = ""
        if gaps:
            gaps_list = "\n".join(f"  - {g}" for g in gaps)
            gaps_section = f"\nInformation gaps identified from previous retrieval:\n{gaps_list}\nPrioritize addressing these gaps in the reformulated query.\n"
        prompt = f"""
        This is retrieval iteration {iteration}. Reformulate this medical question for better retrieval.

        ORIGINAL QUERY: {query}
        {gaps_section}
        Iteration {iteration} strategy:
        - Iteration 1: Focus on core medical terminology and conditions
        - Iteration 2: Broaden to include related symptoms, mechanisms, or treatments
        - Iteration 3: Try alternative phrasings or related concepts

        Return ONLY the reformulated query, no explanation.
        """
        return self._call_agent(REWRITE_PROMPT, prompt)

    def _select_critique_docs(self, documents: List[str],
                              distances: Dict[str, float] = None) -> List[str]:
        """Return exactly the documents the critic is shown, in the order shown.

        Factored out of _critique_context so the *identity* of what the critic
        actually judged sufficiency on can be captured, not just its rendered
        text. This matters because, downstream, integrated_reranking's single
        post-loop rerank pass must reorder exactly this set (not truncate it)
        for the critic's sufficiency call and the saved documents to agree —
        see output_critique_docs_only and integrated_reranking in
        agentic_retrieval below.

        "truncate" shows every document (each individually char-truncated),
        so under that strategy this returns `documents` unchanged — there is
        no subset to identify. "top_n" ranks by embedding distance and keeps
        whole documents until critique_max_docs or the critique_max_chars
        budget runs out, whichever comes first; critique_per_doc_max_chars
        guards against a single outlier chunk (the longest in the urology
        corpora is 25,133 chars) eating the budget.
        """
        if self.critique_strategy == "truncate":
            return list(documents)

        distances = distances or {}
        # Unknown distance sorts last; ties keep retrieval order, so the result
        # is deterministic even when distances are missing entirely.
        ranked = sorted(documents, key=lambda d: distances.get(d, float("inf")))
        selected, used = [], 0
        for doc in ranked[:self.critique_max_docs]:
            text = doc[:self.critique_per_doc_max_chars]
            # Always include the best document, even if it alone exceeds the
            # budget; stop before overshooting on any later one.
            if selected and used + len(text) > self.critique_max_chars:
                break
            selected.append(doc)
            used += len(text)
        return selected

    def _critique_context(self, documents: List[str],
                          distances: Dict[str, float] = None) -> str:
        """Render the retrieved documents for the critic, per critique_strategy.

        "truncate" reproduces the original block exactly. "top_n" shows
        whatever _select_critique_docs kept, each doc's text capped at
        critique_per_doc_max_chars.
        """
        if self.critique_strategy == "truncate":
            return "\n\n".join(f"Doc {i+1}: {doc[:self.critique_truncate_chars]}..."
                                for i, doc in enumerate(documents))

        selected = self._select_critique_docs(documents, distances)
        parts = []
        for doc in selected:
            text = doc
            if len(text) > self.critique_per_doc_max_chars:
                text = text[:self.critique_per_doc_max_chars] + "..."
            parts.append(f"Doc {len(parts) + 1}: {text}")

        note = (f"(the {len(parts)} most relevant of {len(documents)} retrieved, "
                f"shown in full)\n\n") if len(parts) < len(documents) else ""
        return note + "\n\n".join(parts)

    def critique_retrieval(self, question: str, documents: List[str], iteration: int,
                           distances: Dict[str, float] = None) -> dict:
        """Evaluate whether the retrieved documents are sufficient to answer the question."""
        docs_text = self._critique_context(documents, distances)

        prompt = f"""
        Evaluate if the retrieved documents contain sufficient information to answer this question.

        QUESTION: {question}
{self._corpora_block()}
        RETRIEVED DOCUMENTS (Iteration {iteration}):
        {docs_text}

        Provide a critical assessment:
        1. Are the documents relevant?
        2. Do they contain enough detail to answer accurately?
        3. Are there gaps in the information?
        4. Should we retrieve more documents or proceed to answer?

        Return JSON:
        {{
            "sufficient": true/false,
            "confidence": 0.0-1.0,
            "gaps": ["gap1", "gap2"],
            "recommendation": "answer" | "retrieve_more" | "try_different_collection",
            "reasoning": "2-3 line explanation"
        }}
        """
        return self._parse_json(self._call_agent(CRITIQUE_PROMPT, prompt), fallback={
            "sufficient": False,
            "confidence": 0.5,
            "gaps": [],
            "recommendation": "retrieve_more",
            "reasoning": "Default assessment",
        })

    # ------------------------------------------------------------------ #
    #  Retrieval                                                           #
    # ------------------------------------------------------------------ #

    def retrieve_from_collection(self, query: str, collection) -> List[Tuple[str, float]]:
        """Embed query and return top-k (document, distance) pairs from a ChromaDB collection.

        The distance comes back alongside the text because it is the only thing
        that can rank documents across the two collections. Both were built with
        the same embedding model and both use ChromaDB's default squared-L2
        metric on normalised vectors, so a distance from the guidelines is
        directly comparable to one from the books.
        """
        embedding = self.embed_model.get_text_embedding(query)
        results = collection.query(query_embeddings=[embedding], n_results=self.top_k,
                                   include=["documents", "distances"])
        docs = results["documents"][0] if results.get("documents") else []
        dists = results["distances"][0] if results.get("distances") else []
        # Pad rather than zip-truncate: a missing distance must not silently
        # drop the document it belongs to.
        dists = list(dists) + [float("inf")] * (len(docs) - len(dists))
        return list(zip(docs, dists))

    def retrieve_for_queries(self, queries: List[str],
                             collections_to_search: List[str]) -> Tuple[List[str], Dict[str, float]]:
        """Run retrieval across all queries and collections.

        Returns the deduplicated documents in retrieval order, plus a
        {document: best distance seen} map. The map is returned rather than
        stored on self because process() runs questions in a ThreadPoolExecutor,
        so anything per-question kept on the instance would race between threads.
        """
        docs: List[str] = []
        best: Dict[str, float] = {}
        for query in queries:
            pairs: List[Tuple[str, float]] = []
            if "primary" in collections_to_search:
                pairs += self.retrieve_from_collection(query, self.collection)
            if "books" in collections_to_search:
                pairs += self.retrieve_from_collection(query, self.books_collection)
            for text, dist in pairs:
                # A document can surface for several sub-queries; keep its best.
                if dist < best.get(text, float("inf")):
                    best[text] = dist
                docs.append(text)

        # Deduplicate while preserving order
        seen = set()
        return [d for d in docs if not (d in seen or seen.add(d))], best

    # ------------------------------------------------------------------ #
    #  Reranking                                                            #
    # ------------------------------------------------------------------ #

    def _rerank_pool(self, question: str, documents: List[str],
                     distances: Dict[str, float] = None) -> Tuple[List[str], List[float]]:
        """Cross-encoder rerank of the candidate pool, fully ordered and
        untruncated — callers slice the returned (docs, scores) to whatever
        top-k they need.

        Deliberately not truncated here: the pipeline needs the critic's
        top-N-for-sufficiency and the answerer's top-K-for-generation to come
        from the *same* ranking, sliced to two different lengths, so the
        critic's view is a subset of what's finally saved by construction —
        not by separately computing each and forcing one into the other after
        the fact (which is what the previous design here did, and which still
        let a doc the critic never saw end up in the answerer's context on the
        rare question where the two rankings disagreed).

        Capped to reranker_candidate_pool_size by embedding distance before
        scoring, since the cross-encoder scores every (question, doc) pair
        with its own forward pass, and the cumulative pool across iterations
        (and a primary+books escalation) can otherwise grow well past what's
        worth scoring one at a time.
        """
        if not documents:
            return [], []

        distances = distances or {}
        pool = documents
        if (self.reranker_candidate_pool_size is not None
                and len(pool) > self.reranker_candidate_pool_size):
            pool = sorted(pool, key=lambda d: distances.get(d, float("inf")))
            pool = pool[:self.reranker_candidate_pool_size]

        pairs = [(question, doc) for doc in pool]
        # CrossEncoder.predict is not safe to call concurrently: process() runs
        # one question per worker thread against this single shared model
        # instance, so calls from different threads must not interleave inside
        # the same forward pass.
        with self._reranker_lock:
            scores = self.reranker.predict(pairs, batch_size=self.reranker_batch_size).tolist()

        ranked = sorted(zip(scores, pool), key=lambda x: x[0], reverse=True)
        if not ranked:
            return [], []
        ranked_scores, ranked_docs = zip(*ranked)
        return list(ranked_docs), list(ranked_scores)

    # ------------------------------------------------------------------ #
    #  Main agentic loop                                                   #
    # ------------------------------------------------------------------ #

    def agentic_retrieval(self, question: str, question_id: str = "") -> dict:
        """
        Full agentic retrieval pipeline:
          1. Plan the retrieval strategy (collections, decomposition).
          2. Optionally decompose the question into sub-queries.
          3. Retrieve documents, then iteratively reformulate and re-retrieve
             until the critique passes or max iterations is reached.
        Returns a dict with all retrieved documents and metadata.
        """
        prefix = f"[{question_id}] " if question_id else ""
        if self.verbose:
            print(f"\n{'='*60}\n{prefix}QUESTION: {question[:100]}...\n{'='*60}")

        strategy = self.plan_retrieval_strategy(question)
        if self.verbose:
            print(f"{prefix}[PLAN] collections={strategy['collections_to_search']}  "
                  f"decompose={strategy['requires_decomposition']}")
            print(f"{prefix}[PLAN] reasoning: {strategy['reasoning']}")

        should_decompose = strategy.get("requires_decomposition") and self.enable_query_decomposition
        queries = self.decompose_query(question) if should_decompose else [question]
        if self.verbose:
            print(f"{prefix}[DECOMPOSE] {len(queries)} sub-queries: {queries}" if should_decompose
                  else f"{prefix}[DECOMPOSE] skipped — using original question")

        plan_metadata = {
            # A copy, not the list itself. This used to alias
            # strategy["collections_to_search"], which the escalation below
            # mutates in place with .extend() — so an escalation retroactively
            # rewrote the recorded plan, and "collections" reported the final
            # state while claiming to be the plan. On the urology run that made
            # 13 escalations indistinguishable from questions planned as "both",
            # and 3 questions read as "both" whose escalation came too late to
            # retrieve anything. Per-iteration state is logged in
            # retrieval_history["collections_searched"] instead.
            "collections": list(strategy.get("collections_to_search", [])),
            "decomposed": should_decompose,
            "sub_queries": queries if should_decompose else [],
            "key_concepts": strategy.get("key_concepts", []),
            "reasoning": strategy.get("reasoning", ""),
        }

        all_documents = []
        retrieval_history = []
        # {document: best distance}, per question and per thread. Held in this
        # closure rather than on self because process() fans questions out over
        # a ThreadPoolExecutor; instance state would be shared between them.
        doc_distances: Dict[str, float] = {}

        def run_retrieval_iteration(queries: List[str], iteration: int) -> bool:
            """
            Retrieve docs, optionally critique them, and log the result.
            Returns True if retrieval should stop (sufficient docs or nothing retrieved).
            """
            nonlocal all_documents

            # Snapshot before the escalation below can extend the list, so this
            # records what this iteration actually searched rather than what the
            # next one will.
            searched = list(strategy["collections_to_search"])
            new_docs, new_distances = self.retrieve_for_queries(queries, searched)
            for text, dist in new_distances.items():
                if dist < doc_distances.get(text, float("inf")):
                    doc_distances[text] = dist
            all_documents = list(dict.fromkeys(all_documents + new_docs))  # merge + deduplicate

            if self.verbose:
                print(f"{prefix}  → new: {len(new_docs)} docs  |  total: {len(all_documents)} docs")

            critique = None
            should_stop = not new_docs  # stop if nothing was retrieved

            if self.enable_self_critique and new_docs:
                critique = self.critique_retrieval(question, all_documents, iteration,
                                                   distances=doc_distances)
                if self.verbose:
                    print(f"{prefix}[CRITIQUE] sufficient={critique['sufficient']}  "
                          f"confidence={critique['confidence']:.2f}  "
                          f"recommendation={critique['recommendation']}")
                    if critique.get("gaps"):
                        print(f"{prefix}[CRITIQUE] gaps: {critique['gaps']}")

                confident_enough = (critique["sufficient"]
                                    and critique["confidence"] > self.confidence_threshold)
                if confident_enough:
                    if self.verbose:
                        print(f"{prefix}[STOP] confidence {critique['confidence']:.2f} above threshold — stopping")
                    should_stop = True

                if critique["recommendation"] == "try_different_collection":
                    # Escalate to whichever collection is not already being searched,
                    # in either direction. This used to append "books"
                    # unconditionally, which was harmless while the planner never
                    # chose "primary" alone (0 of 90 urology, 4 of 1,107
                    # ophthalmology on the pre-description prompt) — but once the
                    # planner is told what each collection holds and starts routing
                    # selectively, a "books"-only start had no way to reach the
                    # guidelines when the critic asked for a different source.
                    missing = [c for c in ("primary", "books")
                               if c not in strategy["collections_to_search"]]
                    if missing:
                        strategy["collections_to_search"].extend(missing)
                        if self.verbose:
                            print(f"{prefix}[EXPAND] adding {', '.join(missing)} "
                                  f"collection(s) to search strategy")


            retrieval_history.append({
                "iteration": iteration,
                "query": queries if len(queries) > 1 else queries[0],
                "collections_searched": searched,
                "docs_retrieved": len(new_docs),
                "total_docs": len(all_documents),
                "critique": critique,
            })
            return should_stop

        # Initial retrieval pass
        if self.verbose:
            print(f"\n{prefix}--- Initial retrieval ---")
        sufficient = run_retrieval_iteration(queries, iteration=1)

        # Reformulation iterations (only if initial pass wasn't sufficient)
        if not sufficient:
            for i in range(1, self.max_iterations):
                if self.verbose:
                    print(f"\n{prefix}--- Reformulation iteration {i}/{self.max_iterations - 1} ---")

                last_gaps = (retrieval_history[-1].get("critique") or {}).get("gaps", [])
                reformulated = [self.reformulate_query(q, i, gaps=last_gaps) for q in queries]
                if self.verbose:
                    for orig, ref in zip(queries, reformulated):
                        if orig != ref:
                            print(f"{prefix}[REFORMULATE] {ref}")

                if run_retrieval_iteration(reformulated, iteration=i + 1):
                    break

        if self.verbose:
            print(f"\n{prefix}[DONE] {len(retrieval_history)} iteration(s) — {len(all_documents)} documents total")

        last_critique = (retrieval_history or [{}])[-1].get("critique") or {}
        final_sufficient = (
            bool(all_documents)
            and last_critique.get("sufficient", False)
            and last_critique.get("confidence", 0) > self.confidence_threshold
        )

        documents = all_documents
        result = {
            "plan":              plan_metadata,
            "conditions":        strategy.get("key_concepts", []),
            "retrieval_history": retrieval_history,
            "documents":         documents,
            "final_sufficient":  final_sufficient,
        }

        if self.integrated_reranking:
            # The saved pool is its own embedding-distance top reranker_top_k
            # (e.g. 10) — deliberately NOT the critic-verified top
            # critique_max_docs (e.g. 5). Both are slices of the same distance
            # ranking though, so the critic's 5 are always among these 10 by
            # construction (same metric, shorter prefix). output_critique_docs_only
            # is bypassed in this mode since it would instead save only the
            # critic's smaller set. all_retrieved_documents keeps the
            # untruncated cumulative pool for audit.
            distances = doc_distances or {}
            top_by_distance = sorted(all_documents, key=lambda d: distances.get(d, float("inf")))
            top_by_distance = top_by_distance[:self.reranker_top_k]
            result["documents"] = top_by_distance
            result["all_retrieved_documents"] = all_documents

            if top_by_distance:
                # A single rerank pass, after retrieval is done, over exactly
                # this saved top-reranker_top_k set — not the cumulative pool,
                # and not run per iteration. Since the pool handed in is
                # already exactly reranker_top_k long, this is a pure reorder:
                # mixedbread resorts these same documents by cross-encoder
                # relevance instead of embedding distance, nothing is added or
                # dropped.
                ranked_docs, ranked_scores = self._rerank_pool(
                    question, top_by_distance, distances=doc_distances)
                result["documents"] = ranked_docs
                result["reranker_scores"] = ranked_scores

        elif self.output_critique_docs_only:
            # Replace "documents" with exactly what the critic saw on the
            # final (sufficiency-determining) call — its embedding-distance
            # top critique_max_docs — instead of the full cumulative pool
            # across every iteration. Without this, a post-hoc reranker (or
            # the answerer) reorders/truncates all_documents independently of
            # what actually earned "sufficient" — measured on MedQA
            # gastroenterology, only 12% of questions kept the critic's full
            # top-5 through to a reranked top-10, mean overlap 2.65/5.
            # all_retrieved_documents keeps the un-truncated pool for audit.
            verified = self._select_critique_docs(all_documents, doc_distances)
            result["documents"] = verified
            result["all_retrieved_documents"] = all_documents

        return result

    # ------------------------------------------------------------------ #
    #  Output helpers                                                      #
    # ------------------------------------------------------------------ #

    def format_question(self, q_data: dict) -> str:
        prompt = f"{q_data['question']}\n\n"
        for k, v in q_data["answer_options"].items():
            prompt += f"{k}. {v}\n"
        return prompt

    def _fallback_qids(self) -> set:
        """Return question IDs in output_dir that have at least one fallback critique."""
        qids = set()
        for fname in os.listdir(self.output_dir):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(self.output_dir, fname), "r", encoding="utf-8") as f:
                record = json.load(f)
            history = record.get("retrieval_result", {}).get("retrieval_history", [])
            if any((s.get("critique") or {}).get("reasoning") == "Default assessment" for s in history):
                qids.add(os.path.splitext(fname)[0])
        return qids

    # ------------------------------------------------------------------ #
    #  Entry point                                                         #
    # ------------------------------------------------------------------ #

    def _process_one(self, q_id: str, q_data: dict) -> dict:
        t0 = time.time()
        retrieval_result = self.agentic_retrieval(q_data["question"], question_id=q_id)
        elapsed = time.time() - t0

        if self.verbose:
            print(f"[RECORD] [{q_id}] sufficient={retrieval_result['final_sufficient']}  "
                  f"docs={len(retrieval_result['documents'])}  "
                  f"iterations={len(retrieval_result['retrieval_history'])}  "
                  f"time={elapsed:.1f}s")

        record = {
            "question_id":     q_id,
            "question":        q_data["question"],
            "question_prompt": self.format_question(q_data),
            "answer_options":  q_data["answer_options"],
            "correct_choice":  q_data["correct_choice"][0],
            "answer_source":   "agentic_rag" if retrieval_result["final_sufficient"] else "agentic_rag_insufficient",
            "retrieval_result": retrieval_result,
        }

        with open(os.path.join(self.output_dir, f"{q_id}.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)

        return record

    def _filter_by_question_structure(self, questions: Dict[str, dict]) -> Dict[str, dict]:
        """Restrict questions to those whose question_structure (from categories_csv)
        is in question_structure_filter. No-op if either is unset."""
        if not self.question_structure_filter:
            return questions
        if not self.categories_csv:
            raise ValueError("question_structure_filter requires categories_csv to be set")

        allowed = set(self.question_structure_filter)
        with open(self.categories_csv, newline="", encoding="utf-8") as f:
            structure_by_id = {row["question_id"]: row.get("question_structure", "")
                                for row in csv.DictReader(f)}

        filtered = {q_id: q_data for q_id, q_data in questions.items()
                    if structure_by_id.get(q_id) in allowed}
        if self.verbose:
            print(f"question_structure_filter={sorted(allowed)}: "
                  f"{len(filtered)}/{len(questions)} questions kept.")
        return filtered

    def process(self, max_workers: int = 4):
        with open(self.input_file, "r") as f:
            questions = json.load(f)["questions"]

        questions = self._filter_by_question_structure(questions)

        already_done = {os.path.splitext(f)[0] for f in os.listdir(self.output_dir) if f.endswith(".json")}

        if self.rerun_fallbacks:
            fallback_qids = self._fallback_qids()
            already_done -= fallback_qids
            if self.verbose:
                print(f"rerun_fallbacks: {len(fallback_qids)} questions will be re-processed.")

        if self.verbose:
            print(f"Loaded {len(questions)} questions from {self.input_file}")
            print(f"Output directory: {self.output_dir}")
            if already_done:
                print(f"Skipping {len(already_done)} already-processed questions.\n")

        todo = {q_id: q_data for q_id, q_data in questions.items() if q_id not in already_done}

        new_records = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._process_one, q_id, q_data): q_id
                       for q_id, q_data in todo.items()}
            for fut in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Agentic retrieval"):
                new_records.append(fut.result())

        print(f"\nSaved {len(new_records)} new records → {self.output_dir}/")
        if self.verbose and new_records:
            avg_iters = sum(len(r["retrieval_result"]["retrieval_history"]) for r in new_records) / len(new_records)
            avg_docs = sum(len(r["retrieval_result"]["documents"]) for r in new_records) / len(new_records)
            print(f"Average iterations:        {avg_iters:.2f}")
            print(f"Average documents retrieved: {avg_docs:.2f}")


if __name__ == "__main__":
    set_seed(42)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()
    cfg = load_config(args.config)

    retriever = AgenticRetriever(
        input_file=cfg["input_json"],
        output_dir=cfg["output_dir"],
        chroma_path=cfg["chroma_path"],
        collection_name=cfg["collection_name"],
        embed_model=HuggingFaceEmbedding(model_name=cfg["embed_model"]),
        books_collection_name=cfg.get("books_collection_name", "books"),
        top_k=cfg.get("topk", 3),
        verbose=cfg["verbose"],
        max_iterations=cfg.get("max_iterations", 3),
        enable_query_decomposition=cfg.get("enable_query_decomposition", True),
        enable_self_critique=cfg.get("enable_self_critique", True),
        agent_model=cfg.get("agent_model", "openai/gpt-oss-120b"),
        provider=cfg.get("provider", "together"),
        local_base_url=cfg.get("local_base_url", "http://localhost:8000/v1"),
        confidence_threshold=cfg.get("confidence_threshold", 0.7),
        rerun_fallbacks=cfg.get("rerun_fallbacks", False),
        categories_csv=cfg.get("categories_csv"),
        question_structure_filter=cfg.get("question_structure_filter"),
        collection_description=cfg.get("collection_description"),
        books_collection_description=cfg.get("books_collection_description"),
        always_search_primary=cfg.get("always_search_primary", False),
        critique_strategy=cfg.get("critique_strategy", "truncate"),
        critique_truncate_chars=cfg.get("critique_truncate_chars", 500),
        critique_max_docs=cfg.get("critique_max_docs", 5),
        critique_max_chars=cfg.get("critique_max_chars", 32000),
        critique_per_doc_max_chars=cfg.get("critique_per_doc_max_chars", 4000),
        output_critique_docs_only=cfg.get("output_critique_docs_only", False),
        integrated_reranking=cfg.get("integrated_reranking", False),
        reranker_model=cfg.get("reranker_model", "mixedbread-ai/mxbai-rerank-large-v1"),
        reranker_candidate_pool_size=cfg.get("reranker_candidate_pool_size", 100),
        reranker_top_k=cfg.get("reranker_top_k", 10),
        reranker_batch_size=cfg.get("reranker_batch_size", 16),
        reranker_device=cfg.get("reranker_device"),
    )
    retriever.process()

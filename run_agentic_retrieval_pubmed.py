import json
import os
import re
import time
import argparse
import yaml
import random
import tqdm
import chromadb
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from together import Together
from dotenv import load_dotenv
from typing import List, Dict, Tuple
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


REQUIRED_KEYS = ("input_json", "output_dir", "verbose", "embed_model", "chroma_path")
COLLECTION_KEYS = ("case_reports_collection_name", "guidelines_collection_name", "books_collection_name")


def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    if not any(cfg.get(k) for k in COLLECTION_KEYS):
        raise KeyError(f"At least one of {COLLECTION_KEYS} is required.")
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
        case_reports_collection_name: str = None,
        guidelines_collection_name: str = None,
        books_collection_name: str = None,
        embed_model=None,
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
        keep_question_types: list = None,
        critique_strategy: str = "truncate",
        critique_truncate_chars: int = 500,
        critique_max_docs: int = 5,
        critique_max_chars: int = 32000,
        critique_per_doc_max_chars: int = 6000,
        output_critique_docs_only: bool = False,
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
        self.keep_question_types = set(keep_question_types) if keep_question_types else None

        # How the retrieved documents are presented to the critic -- ported
        # from run_agentic_retrieval.py (see its critique_strategy
        # comment for the full measurement). "truncate" (default) keeps every
        # document, cut to critique_truncate_chars, exactly matching this
        # script's original behaviour. "top_n" ranks by true vector distance
        # and shows the critique_max_docs best documents in full, capped by
        # critique_max_chars / critique_per_doc_max_chars.
        if critique_strategy not in ("truncate", "top_n"):
            raise ValueError(
                f"critique_strategy must be 'truncate' or 'top_n', got {critique_strategy!r}")
        self.critique_strategy = critique_strategy
        self.critique_truncate_chars = critique_truncate_chars
        self.critique_max_docs = critique_max_docs
        self.critique_max_chars = critique_max_chars
        self.critique_per_doc_max_chars = critique_per_doc_max_chars
        self.output_critique_docs_only = output_critique_docs_only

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

        # Any combination of the three named collections may be active, so the
        # same script runs the case-reports-only, guidelines+textbook-only, and
        # all-three-collections arms of the corpus ablation -- only the config
        # changes. Every configured collection is searched on every query;
        # there is no planner-based routing between them (unlike
        # run_agentic_retrieval.py's primary/books choice), since routing
        # would let the agent's own decisions confound the "which corpus is
        # available" comparison the ablation is measuring.
        named = {
            "case_reports": case_reports_collection_name,
            "guidelines": guidelines_collection_name,
            "books": books_collection_name,
        }
        active = {label: name for label, name in named.items() if name}
        if not active:
            raise ValueError(
                "At least one of case_reports_collection_name, "
                "guidelines_collection_name, books_collection_name is required.")

        chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collections = {label: chroma_client.get_collection(name=name)
                            for label, name in active.items()}
        if self.verbose:
            for label, name in active.items():
                print(f"Collection: {label}='{name}' "
                      f"({self.collections[label].count()} chunks)")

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
                # entire process() run for every in-flight question -- not just
                # this one (hit in production on the all-three-collections
                # gastro pubmed arm). Treat it as a retryable failure, same as a
                # network exception, rather than let it surface. Ported from
                # run_agentic_retrieval.py, which hit and fixed this first.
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
        # directly (e.g. critique['recommendation']). That used to escape the
        # fallback entirely -- the fallback was only reached when parsing failed
        # outright -- and a critique missing one key then killed the whole run
        # via KeyError, because a worker exception propagates out of
        # fut.result() and aborts every remaining question (hit in production:
        # 4/584 gastro pubmed questions unprocessed from exactly this).
        # Backfilling the fallback's keys keeps the contract callers rely on
        # while preserving whatever the model did return. Ported from
        # run_agentic_retrieval.py, which hit and fixed this first.
        #
        # A reply can also be VALID JSON of the wrong shape entirely -- e.g. a
        # bare list instead of the expected object -- which the isinstance
        # check below silently passed through unchanged, and every caller here
        # indexes into the result with string keys. Hit in production: the
        # planning-strategy call returned a list, and
        # strategy['requires_decomposition'] then crashed the same way the
        # missing-key case did. Treating a non-dict result (when a dict was
        # expected) as a parse failure closes that the same way.
        if not isinstance(parsed, dict):
            return fallback if isinstance(fallback, dict) else parsed
        if isinstance(fallback, dict):
            for k, v in fallback.items():
                parsed.setdefault(k, v)
        return parsed

    # ------------------------------------------------------------------ #
    #  Agentic pipeline steps                                              #
    # ------------------------------------------------------------------ #

    def plan_retrieval_strategy(self, question: str) -> dict:
        """Ask the LLM whether to decompose the question and what concepts to focus on."""
        prompt = f"""
        Analyze this medical question and plan the retrieval strategy.

        QUESTION: {question}

        Determine:
        1. Does this question require multiple sub-queries (e.g., definition + mechanism + treatment)?
        2. What are the key medical concepts/terms to focus on?

        Return a JSON object with:
        {{
            "requires_decomposition": true/false,
            "key_concepts": ["concept1", "concept2"],
            "reasoning": "1-2 line explanation"
        }}
        """
        return self._parse_json(self._call_agent(PLANNING_PROMPT, prompt), fallback={
            "requires_decomposition": False,
            "key_concepts": [],
            "reasoning": "Default fallback strategy",
        })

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

        Ported from run_agentic_retrieval.py -- see its own docstring for
        the full measurement (only 12% of MedQA gastroenterology questions
        kept the critic's full top-5 through to the reranker's top-10 without
        this). "truncate" shows every document, so there is no subset to
        identify and this returns `documents` unchanged. "top_n" ranks by
        distance and keeps whole documents until critique_max_docs or the
        critique_max_chars budget runs out, whichever comes first.
        """
        if self.critique_strategy == "truncate":
            return list(documents)

        distances = distances or {}
        ranked = sorted(documents, key=lambda d: distances.get(d, float("inf")))
        selected, used = [], 0
        for doc in ranked[:self.critique_max_docs]:
            text = doc[:self.critique_per_doc_max_chars]
            if selected and used + len(text) > self.critique_max_chars:
                break
            selected.append(doc)
            used += len(text)
        return selected

    def _critique_context(self, documents: List[str],
                          distances: Dict[str, float] = None) -> str:
        """Render the retrieved documents for the critic, per critique_strategy."""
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
            "recommendation": "answer" | "retrieve_more",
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

    def retrieve_for_queries(self, queries: List[str]) -> Tuple[List[str], Dict[str, float]]:
        """Embed each query, pull top-k from every active collection, dedupe (order-preserving).

        Returns the documents plus a {document: best distance seen} map, needed
        by the "top_n" critique_strategy to rank documents for the critic.
        Both were built with the same embedding model, so a distance from one
        collection is directly comparable to one from another.
        """
        docs: List[str] = []
        best: Dict[str, float] = {}
        for query in queries:
            embedding = self.embed_model.get_text_embedding(query)
            for collection in self.collections.values():
                results = collection.query(query_embeddings=[embedding], n_results=self.top_k,
                                           include=["documents", "distances"])
                batch_docs = results["documents"][0] if results.get("documents") else []
                batch_dists = results["distances"][0] if results.get("distances") else []
                batch_dists = list(batch_dists) + [float("inf")] * (len(batch_docs) - len(batch_dists))
                for text, dist in zip(batch_docs, batch_dists):
                    if dist < best.get(text, float("inf")):
                        best[text] = dist
                    docs.append(text)

        seen = set()
        return [d for d in docs if not (d in seen or seen.add(d))], best

    # ------------------------------------------------------------------ #
    #  Main agentic loop                                                   #
    # ------------------------------------------------------------------ #

    def agentic_retrieval(self, question: str, question_id: str = "") -> dict:
        """
        Full agentic retrieval pipeline:
          1. Plan whether to decompose the question.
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
            print(f"{prefix}[PLAN] decompose={strategy['requires_decomposition']}")
            print(f"{prefix}[PLAN] reasoning: {strategy['reasoning']}")

        should_decompose = strategy.get("requires_decomposition") and self.enable_query_decomposition
        queries = self.decompose_query(question) if should_decompose else [question]
        if self.verbose:
            print(f"{prefix}[DECOMPOSE] {len(queries)} sub-queries: {queries}" if should_decompose
                  else f"{prefix}[DECOMPOSE] skipped — using original question")

        plan_metadata = {
            "decomposed": should_decompose,
            "sub_queries": queries if should_decompose else [],
            "key_concepts": strategy.get("key_concepts", []),
            "reasoning": strategy.get("reasoning", ""),
        }

        all_documents = []
        retrieval_history = []
        # {document: best distance}, held in this closure rather than on self
        # because process() fans questions out over a ThreadPoolExecutor.
        doc_distances: Dict[str, float] = {}

        def run_retrieval_iteration(queries: List[str], iteration: int) -> bool:
            """
            Retrieve docs, optionally critique them, and log the result.
            Returns True if retrieval should stop (sufficient docs or nothing retrieved).
            """
            nonlocal all_documents

            new_docs, new_distances = self.retrieve_for_queries(queries)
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

            retrieval_history.append({
                "iteration": iteration,
                "query": queries if len(queries) > 1 else queries[0],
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

        if self.output_critique_docs_only:
            # Replace "documents" with exactly what the critic saw on the final
            # call, instead of the full cumulative pool -- see
            # run_agentic_retrieval.py's identical block for why this
            # matters. all_retrieved_documents keeps the un-truncated pool for
            # audit; only what feeds the reranker/answerer is narrowed.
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

    def process(self, max_workers: int = 4):
        with open(self.input_file, "r") as f:
            questions = json.load(f)["questions"]

        if self.keep_question_types is not None:
            n_before = len(questions)
            questions = {
                qid: q for qid, q in questions.items()
                if (q.get("metadata") or {}).get("question_type") in self.keep_question_types
            }
            if self.verbose:
                print(f"Question-type filter {sorted(self.keep_question_types)}: "
                      f"kept {len(questions)}/{n_before} questions.")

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
        case_reports_collection_name=cfg.get("case_reports_collection_name"),
        guidelines_collection_name=cfg.get("guidelines_collection_name"),
        books_collection_name=cfg.get("books_collection_name"),
        embed_model=HuggingFaceEmbedding(model_name=cfg["embed_model"]),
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
        keep_question_types=cfg.get("keep_question_types"),
        critique_strategy=cfg.get("critique_strategy", "truncate"),
        critique_truncate_chars=cfg.get("critique_truncate_chars", 500),
        critique_max_docs=cfg.get("critique_max_docs", 5),
        critique_max_chars=cfg.get("critique_max_chars", 32000),
        critique_per_doc_max_chars=cfg.get("critique_per_doc_max_chars", 4000),
        output_critique_docs_only=cfg.get("output_critique_docs_only", False),
    )
    retriever.process()
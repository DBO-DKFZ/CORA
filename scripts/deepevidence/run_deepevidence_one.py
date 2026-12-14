"""Answer one DermCaseQA question with the DeepEvidence agent (reviewer 3 head-to-head pilot).

Code: original DeepEvidence implementation from github.com/RyanWangZf/BioDSA
(legacy/biodsa/agents/deepevidence, commit 1c7f7d1a), cloned to $DEEPEVIDENCE_DIR/src (default ~/deepevidence_pilot).
The newer agents/deepevidence "Harbor" port is not used: its authors say it is not
behaviour-equivalent to the published system.

Runs inside $DEEPEVIDENCE_DIR/.venv, one process per question, so the agent's
persistent Python namespace and evidence graph never carry over between questions. No Docker
sandbox is given, so all tool code and agent-written code runs in this process (Python only)
and the guards below cover it.

Settings follow the authors' own benchmark script (legacy/scripts/run_deepevidence_agent.py):
main search rounds 2, main action rounds 15, sub-agent action rounds 5, full (non-light) mode with
the evidence graph, knowledge bases pubmed_papers / clinical_trials / drug / disease (web_search
is never offered). Backbone = local Llama 4 Scout (port 9500), as for CORA and Biomni.

Leakage guards (DermCaseQA cases are 2025+ case reports that an agent could look up):
  1. All network connections are refused except to the local LLM server, NCBI (E-utilities,
     PubTator3, PMC BioC) and the structured databases behind the selected tools.
  2. PubMed cutoff by PMID: PMIDs are assigned in order of entry, and the last PMID entered on
     2024-12-31 is 39738314. Every PubTator3 search result above it (or equal to the source
     PMID) is dropped from the response; any request naming such a PMID is refused. Every
     E-utilities esearch is also date-limited (EDAT <= 2024-12-31), as for Biomni.
  3. The runner audits the logs for the source PMID/PMCID/DOI/title and for shell calls.

    python run_deepevidence_one.py --qid 17 --question-file q.json --out-dir results/dermatology/deepevidence_pilot
"""
import argparse
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

BASE_URL = "http://127.0.0.1:9500/v1"
MODEL = "meta-llama_Llama-4-Scout-17B-16E-Instruct-Q6_K_L-00001-of-00003.gguf"
LEGACY = str(Path(os.environ.get("DEEPEVIDENCE_DIR", "~/deepevidence_pilot")).expanduser() / "src/legacy")
KNOWLEDGE_BASES = ["pubmed_papers", "clinical_trials", "drug", "disease"]

os.environ["OPENAI_BASE_URL"] = BASE_URL
os.environ["OPENAI_API_KEY"] = "EMPTY"
for k in ("UMLS_API_KEY", "WEB_SEARCH_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY"):
    os.environ.pop(k, None)

PMID_CUTOFF = 39738314  # last PMID with EDAT 2024-12-31 (esearch, checked 2026-12-03)
SOURCE_PMID = None  # set in main()
BLOCKED: list[str] = []

ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "eutils.ncbi.nlm.nih.gov"}
# www.ncbi.nlm.nih.gov is allowed only for these paths (PubTator3 and the PMC BioC text service).
NCBI_PATHS = ("/research/pubtator3-api/", "/research/pubtator-api/", "/research/bionlp/RESTful/pmcoa.cgi/")
# Structured databases behind the drug / disease / clinical-trial tools. None serves case-report
# text; Europe PMC (on www.ebi.ac.uk) is full-text literature and stays blocked by path.
DATABASE_HOSTS = {
    "clinicaltrials.gov", "www.ebi.ac.uk", "api.platform.opentargets.org", "pubchem.ncbi.nlm.nih.gov",
    "mydisease.info", "mychem.info", "mygene.info", "myvariant.info", "api.fda.gov", "rest.kegg.jp",
    "www.kegg.jp", "reactome.org", "hpo.jax.org", "ontology.jax.org", "rest.ensembl.org",
    "rest.uniprot.org", "api.ncbi.nlm.nih.gov",
}
BLOCKED_PATH_PARTS = ("europepmc",)
PROXY_HOSTS = {"www-int2", "www-int2.inet.dkfz-heidelberg.de", socket.gethostname()}


def _host_ok(url) -> bool:
    from urllib.parse import urlparse
    u = urlparse(str(url))
    h = u.hostname or ""
    if h in ALLOWED_HOSTS:
        return True
    if h == "www.ncbi.nlm.nih.gov" and u.path.startswith(NCBI_PATHS):
        return True
    if h in DATABASE_HOSTS and not any(p in str(url).lower() for p in BLOCKED_PATH_PARTS):
        return True
    BLOCKED.append(h + u.path[:80])
    return False


_orig_getaddrinfo = socket.getaddrinfo


def _guarded_getaddrinfo(host, *args, **kwargs):
    h = host.decode() if isinstance(host, bytes) else str(host)
    if h not in ALLOWED_HOSTS | PROXY_HOSTS | DATABASE_HOSTS | {"www.ncbi.nlm.nih.gov"}:
        BLOCKED.append(h)
        raise socket.gaierror(f"network access to {h} is disabled in this evaluation")
    return _orig_getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = _guarded_getaddrinfo

EUTILS_DATE = "&datetype=edat&mindate=1800/01/01&maxdate=2024/12/31"


def _is_ncbi_lit(url: str) -> bool:
    return "eutils.ncbi.nlm.nih.gov" in url or "www.ncbi.nlm.nih.gov/research/" in url


def _check_pmids(text: str):
    """Refuse a literature request that names the source PMID or any PMID entered after 2024."""
    from urllib.parse import unquote
    t = unquote(text)
    if SOURCE_PMID and re.search(rf"(?<!\d){SOURCE_PMID}(?!\d)", t):
        BLOCKED.append(f"ncbi:source_pmid:{SOURCE_PMID}")
        raise PermissionError("request for the source article is disabled in this evaluation")
    # Only id-like fields: PMIDs in id=/pmids=/BioC paths, not numbers inside search text.
    for m in re.finditer(r"(?:[?&](?:id|pmids?)=|BioC_json/)([\d,;\s%C]+)", t):
        for n in re.findall(r"\d{7,9}", m.group(1)):
            if int(n) > PMID_CUTOFF:
                BLOCKED.append(f"ncbi:post2024_pmid:{n}")
                raise PermissionError(f"PMID {n} entered PubMed after 2024 and is unavailable in this evaluation")


def _fix_url(url: str) -> str:
    s = str(url)
    if "esearch.fcgi" in s and "maxdate=" not in s:
        s += ("&" if "?" in s else "?") + EUTILS_DATE.lstrip("&")
    return s


def _filter_pubtator_search(resp):
    """Drop post-2024 (and source) PMIDs from a PubTator3 /search/ response."""
    try:
        data = resp.json()
    except Exception:
        return resp
    res = data.get("results")
    if not isinstance(res, list):
        return resp
    keep = []
    for r in res:
        try:
            p = int(str(r.get("pmid", "0")))
        except ValueError:
            p = 0
        if p > PMID_CUTOFF or (SOURCE_PMID and str(p) == str(SOURCE_PMID)):
            BLOCKED.append(f"pubtator_search:dropped_pmid:{p}")
            continue
        keep.append(r)
    data["results"] = keep
    data["count"] = len(keep)
    resp._content = json.dumps(data).encode()
    return resp


def _install_url_guards():
    import urllib.request

    import httpx
    import requests

    _req = requests.Session.request

    def guarded_request(self, method, url, *a, **k):
        if not _host_ok(url):
            raise requests.ConnectionError(f"network access to {url} is disabled in this evaluation")
        if _is_ncbi_lit(str(url)):
            full = requests.Request(method, url, params=k.get("params"), data=k.get("data")).prepare()
            body = full.body.decode() if isinstance(full.body, bytes) else (full.body or "")
            _check_pmids(f"{full.url}&{body}")
            url = _fix_url(full.url)
            k.pop("params", None)
        resp = _req(self, method, url, *a, **k)
        if "/pubtator3-api/search" in str(url) or "/pubtator-api/search" in str(url):
            resp = _filter_pubtator_search(resp)
        return resp

    requests.Session.request = guarded_request

    _open = urllib.request.OpenerDirector.open

    def guarded_open(self, fullurl, *a, **k):
        url = fullurl.full_url if hasattr(fullurl, "full_url") else fullurl
        if not _host_ok(url):
            raise urllib.error.URLError(f"network access to {url} is disabled in this evaluation")
        if _is_ncbi_lit(str(url)):
            if "/pubtator" in str(url) and "/search" in str(url):
                raise urllib.error.URLError("PubTator search via urllib is disabled; use the search tool")
            data = k.get("data") if "data" in k else (a[0] if a else getattr(fullurl, "data", None))
            body = data.decode() if isinstance(data, bytes) else (data or "")
            if "esearch.fcgi" in str(url) and body and "maxdate=" not in body:
                body += EUTILS_DATE
                if hasattr(fullurl, "data"):
                    fullurl.data = body.encode()
                elif "data" in k:
                    k["data"] = body.encode()
                else:
                    a = (body.encode(),) + tuple(a[1:])
            _check_pmids(f"{url}&{body}")
            new = _fix_url(url)
            if hasattr(fullurl, "full_url"):
                fullurl.full_url = new
            else:
                fullurl = new
        return _open(self, fullurl, *a, **k)

    urllib.request.OpenerDirector.open = guarded_open

    for cls in (httpx.Client, httpx.AsyncClient):
        _send = cls.send

        def make(_send):
            def guarded_send(self, request, *a, **k):
                u = str(request.url)
                if not _host_ok(u):
                    raise httpx.ConnectError(f"network access to {u} is disabled in this evaluation")
                if _is_ncbi_lit(u):  # the agent's own code could use httpx for NCBI: no PMID filtering here
                    raise httpx.ConnectError("literature access via httpx is disabled; use the tools")
                return _send(self, request, *a, **k)
            return guarded_send

        cls.send = make(_send)

    # Agent-written code runs in this process: no shelling out.
    import subprocess

    _popen = subprocess.Popen

    def _no_shell(*a, **k):
        cmd = a[0] if a else k.get("args")
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "uname":  # platform.processor()
            return _popen(*a, **k)
        import traceback
        caller = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_stack(limit=6)[:-1]]
        BLOCKED.append(f"subprocess:{str(a[:1])[:60]}:{'<'.join(reversed(caller))}")
        raise PermissionError("running shell commands is disabled in this evaluation")

    os.system = _no_shell
    subprocess.Popen = _no_shell  # noqa: also covers run/call/check_output


_install_url_guards()

# --- llama.cpp tool calling for Llama 4 -------------------------------------------------------
# The Llama 4 chat template in this llama.cpp build does not end the turn after a tool call: the
# model writes {"name": ..., "parameters": ...} as plain text, then keeps going ("assistant\n\n"
# and the same call again), and the server returns no tool_calls. So the agent's model call is
# replaced: same tools bound, a stop string at the turn boundary, and the JSON text parsed back
# into proper tool calls. Prompts, tools, budgets and the agent graph are unchanged.
STOP = ["assistant\n\n", "<|eot|>", "<|eom|>", "<|header_start|>"]
PARSE_STATS = {"calls": 0, "tool_calls": 0, "parse_failures": 0}
TRACE: list[dict] = []  # every message the model saw or wrote, sub-agents included (for the leak audit)
_SEEN: set = set()


def _trace(messages, resp):
    for m in list(messages) + [resp]:
        key = (type(m).__name__, getattr(m, "tool_call_id", None), str(m.content)[:2000], str(getattr(m, "tool_calls", ""))[:500])
        if key in _SEEN:
            continue
        _SEEN.add(key)
        TRACE.append({"type": type(m).__name__, "content": m.content if isinstance(m.content, str) else str(m.content),
                      "tool_calls": getattr(m, "tool_calls", None) or None})


def _parse_tool_calls(text: str, tool_names: set) -> tuple[str, list]:
    """Pull {"name": ..., "parameters"/"arguments": {...}} objects (or a pythonic
    [fn(a=1), ...] list) out of the model's text. Returns (remaining text, tool calls)."""
    import ast
    import uuid
    calls, spans = [], []
    dec = json.JSONDecoder()
    i = 0
    while (j := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, j)
        except ValueError:
            i = j + 1
            continue
        if isinstance(obj, dict) and obj.get("name") in tool_names:
            args = obj.get("parameters", obj.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls.append({"name": obj["name"], "args": args if isinstance(args, dict) else {},
                          "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"})
            spans.append((j, end))
        i = end if end > j else j + 1
    if not calls:
        s = text.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                tree = ast.parse(s, mode="eval").body
                for c in getattr(tree, "elts", []):
                    if isinstance(c, ast.Call) and getattr(c.func, "id", None) in tool_names:
                        calls.append({"name": c.func.id,
                                      "args": {kw.arg: ast.literal_eval(kw.value) for kw in c.keywords},
                                      "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"})
                if calls:
                    return "", calls
            except (SyntaxError, ValueError):
                pass
        return text, []
    rest = text
    for a, b in reversed(spans):
        rest = rest[:a] + rest[b:]
    return rest.strip(), calls


def _patched_call_model(self, model_name, messages, tools=None, model_kwargs=None,
                        parallel_tool_calls=True, api_type=None, api_key=None, endpoint=None):
    from langchain_core.messages import AIMessage
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=MODEL, base_url=BASE_URL, api_key="EMPTY", temperature=0.0, max_tokens=5000,
                     stop=STOP, timeout=300, max_retries=2)
    tools = list(tools or [])
    # DeepEvidence states its budgets only in the prompt ("You have performed N rounds of actions.
    # You can perform at most M ...") and ends a (sub)agent only when the model stops calling tools.
    # GPT-5 obeys; Llama 4 keeps calling tools (e.g. print("No more rounds remaining")) until
    # LangGraph's recursion limit. Enforce the stated budgets: actions used up -> no tools (the agent
    # must write its findings); orchestrator search rounds used up -> no BFS/DFS tools.
    tail = "\n".join(str(m.content) for m in messages[-2:])
    act = re.search(r"performed (\d+) rounds of actions\.\s*You can perform at most (\d+)", tail)
    srch = re.search(r"performed (\d+) rounds of search\.\s*You can perform at most (\d+)", tail)
    if act and int(act.group(1)) >= int(act.group(2)):
        tools = []
        PARSE_STATS["budget_stops"] = PARSE_STATS.get("budget_stops", 0) + 1
    elif srch and int(srch.group(1)) >= int(srch.group(2)):
        tools = [t for t in tools if t.name not in ("go_breadth_first_search", "go_depth_first_search")]
    runnable = llm.bind_tools(tools, parallel_tool_calls=parallel_tool_calls) if tools else llm
    resp = runnable.invoke(messages)
    PARSE_STATS["calls"] += 1
    out = _fix_response(resp, tools, parallel_tool_calls)
    _trace(messages, out)
    # Orchestrator only (it alone has the BFS/DFS tools, or is on its last budgeted call): Llama 4
    # often announces a tool call in prose ("let's use find_entities ...") and stops, which ends
    # DeepEvidence with no answer. Re-ask up to twice, as Biomni's own loop does.
    from langchain_core.messages import HumanMessage
    is_orch = any(t.name == "go_breadth_first_search" for t in tools) or (
        srch is not None and act is not None)
    tries = 0
    while is_orch and not out.tool_calls and "<solution>" not in str(out.content) and tries < 2:
        tries += 1
        PARSE_STATS["reasks"] = PARSE_STATS.get("reasks", 0) + 1
        msgs = list(messages) + [out, HumanMessage(content=(
            "If you intend to use a tool, call it now. If you have finished, give your final "
            "response with the final answer inside <solution></solution>." if tools else
            "Give your final response now, with the final answer inside <solution></solution>."))]
        resp = runnable.invoke(msgs)
        PARSE_STATS["calls"] += 1
        out = _fix_response(resp, tools, parallel_tool_calls)
        _trace(msgs, out)
    return out


def _coerce_args(calls, tools):
    """Llama 4 often passes list/object/number arguments as JSON text (e.g. knowledge_bases='["disease"]'),
    which crashed the agent (question 576 in the pilot: KeyError('a')). Decode such strings when the
    tool's schema expects a non-string type. Added 2026-12-03, after the 50-question pilot."""
    schemas = {t.name: (getattr(t, "args", None) or {}) for t in tools}
    for c in calls:
        props = schemas.get(c.get("name"), {})
        args = c.get("args") or {}
        for k, v in list(args.items()):
            spec = props.get(k) or {}
            types = {spec.get("type")} | {a.get("type") for a in spec.get("anyOf", []) if isinstance(a, dict)}
            if isinstance(v, str) and types & {"array", "object", "integer", "number", "boolean"} and "string" not in types:
                try:
                    args[k] = json.loads(v)
                    PARSE_STATS["arg_coercions"] = PARSE_STATS.get("arg_coercions", 0) + 1
                except ValueError:
                    pass
    return calls


def _fix_response(resp, tools, parallel_tool_calls):
    from langchain_core.messages import AIMessage
    if resp.tool_calls:
        _coerce_args(resp.tool_calls, tools)
        return resp
    if not tools:
        return resp
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    text = re.sub(r"\s*(assistant|<\|eot\|>|<\|eom\|>)\s*$", "", text)
    names = {t.name for t in tools}
    rest, calls = _parse_tool_calls(text, names)
    if not calls:
        if re.search(r'"name"\s*:\s*"', text):
            PARSE_STATS["parse_failures"] += 1
        return AIMessage(content=text, usage_metadata=resp.usage_metadata,
                         response_metadata=resp.response_metadata)
    PARSE_STATS["tool_calls"] += len(calls)
    _coerce_args(calls, tools)
    if not parallel_tool_calls:
        calls = calls[:1]
    return AIMessage(content=rest, tool_calls=calls, usage_metadata=resp.usage_metadata,
                     response_metadata=resp.response_metadata)


TASK = (
    "Answer the following clinical question about a patient case.\n\n"
    "{question}\n\n"
    "Use the available knowledge bases to research the case as needed. "
    "At the very end of your final response, give ONLY the final answer inside "
    "<solution></solution> as a short phrase (for example the diagnosis), with no explanation."
)


def main():
    global SOURCE_PMID
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", required=True)
    ap.add_argument("--question-file", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    q = json.loads(Path(args.question_file).read_text())[args.qid]
    SOURCE_PMID = q.get("source_pmid")
    od = Path(args.out_dir).resolve()
    graph_dir = od / "evidence_graphs" / args.qid
    work = od / "work" / args.qid  # tools save files to ./workdir: keep each question's apart
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)

    sys.path.insert(0, LEGACY)
    from biodsa.agents import DeepEvidenceAgent
    from biodsa.agents.base_agent import BaseAgent
    BaseAgent._call_model = _patched_call_model

    agent = DeepEvidenceAgent(
        model_name=MODEL, api_type="openai", api_key="EMPTY",
        model_kwargs={"max_tokens": 5000, "temperature": 0.0},
        subagent_action_rounds_budget=5, main_search_rounds_budget=2, main_action_rounds_budget=15,
        light_mode=False, llm_timeout=300, evidence_graph_cache_dir=str(graph_dir),
    )

    t0 = time.time()
    err, final, history, tokens, graph = None, "", [], {}, {}
    try:
        res = agent.go(TASK.format(question=q["question"]), knowledge_bases=KNOWLEDGE_BASES, verbose=False)
        final = res.final_response if isinstance(res.final_response, str) else str(res.final_response)
        history = res.message_history
        tokens = {"input": res.total_input_tokens, "output": res.total_output_tokens}
        graph = res.evidence_graph_data or {}
    except Exception as e:  # keep going; record the failure
        err = repr(e)[:2000]
    elapsed = time.time() - t0

    m = re.findall(r"<solution>(.*?)</solution>", final or "", re.DOTALL)
    answer = m[-1].strip() if m else (final or "").strip()[-500:]

    out = {
        "question_id": args.qid,
        "answer": answer,
        "final_message": final,
        "error": err,
        "seconds": round(elapsed, 1),
        "n_steps": len(history),
        "tokens": tokens,
        "n_graph_entities": len(graph.get("entities", [])) if isinstance(graph, dict) else None,
        "blocked_hosts": sorted(set(BLOCKED)),
        "llm_calls": dict(PARSE_STATS),
    }
    (od / "answers").mkdir(parents=True, exist_ok=True)
    (od / "logs").mkdir(parents=True, exist_ok=True)
    (od / "answers" / f"{args.qid}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (od / "logs" / f"{args.qid}.txt").write_text(json.dumps({"orchestrator": history, "all_model_calls": TRACE},
                                                            indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("question_id", "answer", "seconds", "n_steps", "llm_calls", "blocked_hosts", "error")},
                     ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())

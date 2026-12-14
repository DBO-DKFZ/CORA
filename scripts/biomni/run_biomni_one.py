"""Answer one DermCaseQA question with the Biomni A1 agent (reviewer head-to-head pilot).

Runs inside the Biomni venv ($BIOMNI_DIR/.venv, default ~/biomni_pilot), one process per question so the
agent's persistent Python namespace never carries over between questions.

Leakage guards (DermCaseQA cases are 2025+ case reports that an agent could look up):
  1. Web tools are removed from the agent's tool list and replaced by stubs
     (Google search, URL/PDF fetch, Scholar, arXiv, supplementary download, Claude web search).
  2. query_pubmed only returns records that entered PubMed on or before 2024-12-31 and never
     the question's source PMID.
  3. All network connections from this process are refused except to the local LLM server and
     NCBI E-utilities. Bash/R subprocesses are not covered; the runner audits logs for them.

Web mode (BIOMNI_WEB=1, leak-count test only): guards 1 and 3 are lifted, so the free web tools
(search_google, URL/PDF fetch, Scholar, arXiv, supplementary download) work and any host can be
reached. The paid Claude web search stays off and the PubMed date limit (guard 2) stays on, so any
leak found comes from the open web. search_google uses the ddgs package (Google, then Bing),
because Biomni's googlesearch scraper gets no results from Google any more. Every search result,
web-tool output and fetched page is logged to logs/<qid>_web.jsonl with any source-article match
(PMID, PMCID, DOI, title). Nothing is removed: this mode only counts.

    python run_biomni_one.py --qid 17 --question-file q.json --out-dir results/dermatology/biomni_pilot
"""
import argparse
import re
import json
import os
import socket
import sys
import time
from pathlib import Path

BASE_URL = "http://127.0.0.1:9500/v1"
MODEL = "meta-llama_Llama-4-Scout-17B-16E-Instruct-Q6_K_L-00001-of-00003.gguf"

# Database / helper LLM calls inside Biomni use default_config: point them at the local model too.
os.environ.update({
    "BIOMNI_LLM": MODEL,
    "BIOMNI_SOURCE": "Custom",
    "BIOMNI_CUSTOM_BASE_URL": BASE_URL,
    "BIOMNI_CUSTOM_API_KEY": "EMPTY",
})

ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "eutils.ncbi.nlm.nih.gov"}
# Outbound traffic on this machine goes through the DKFZ proxy, so the socket layer must reach it;
# the URL-level guards below decide which destinations are allowed.
PROXY_HOSTS = {"www-int2", "www-int2.inet.dkfz-heidelberg.de", socket.gethostname()}
BLOCKED: list[str] = []
WEB = os.environ.get("BIOMNI_WEB") == "1"
WEB_EVENTS: list[dict] = []
SOURCE: dict = {}  # pmid / pmcid / doi / title of the question's source article, set in main()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def source_hits(text, result_title: str | None = None) -> list[str]:
    """Which identifiers of the source article appear in text (and, if given, whether a search
    result's title matches the source title, allowing for truncation)."""
    from urllib.parse import unquote
    hits = []
    t = unquote(str(text or ""))
    tl = t.lower()
    if SOURCE.get("pmid") and re.search(rf"(?<!\d){SOURCE['pmid']}(?!\d)", t):
        hits.append("pmid")
    if SOURCE.get("pmcid") and SOURCE["pmcid"].lower() in tl:
        hits.append("pmcid")
    if SOURCE.get("doi") and SOURCE["doi"].lower() in tl:
        hits.append("doi")
    st = _norm(SOURCE.get("title", ""))
    if len(st) > 20 and st[:60] in _norm(t):
        hits.append("title")
    if result_title and "title" not in hits:
        rt = _norm(re.split(r" [-|\u2013\u2014] ", result_title)[0].rstrip(". "))
        rtok, stok = [w for w in rt.split() if len(w) > 2], set(w for w in st.split() if len(w) > 2)
        if len(rtok) >= 5 and stok and sum(w in stok for w in rtok) / len(rtok) >= 0.9 \
                and sum(w in stok for w in rtok) / len(stok) >= 0.5:
            hits.append("title_fuzzy")
    return hits


def _local(url) -> bool:
    from urllib.parse import urlparse
    return (urlparse(str(url)).hostname or "") in {"localhost", "127.0.0.1", "::1"}


# Structured biomedical databases that Biomni's own database tools query (biomni/tool/database.py).
# None of them serves case-report text; Europe PMC (on www.ebi.ac.uk) is full-text literature and
# stays blocked by path.
DATABASE_HOSTS = {
    "www.ebi.ac.uk", "rest.kegg.jp", "data.rcsb.org", "search.rcsb.org", "files.rcsb.org",
    "rest.uniprot.org", "regulomedb.org", "api.monarchinitiative.org", "api.genome.ucsc.edu",
    "api.fda.gov", "www.guidetopharmacology.org", "www.cbioportal.org", "screen-beta-api.wenglab.org",
    "remap.univ-amu.fr", "reactome.org", "pubchem.ncbi.nlm.nih.gov", "phenome.jax.org",
    "phenomedoc.jax.org", "jaspar.elixir.no", "dailymed.nlm.nih.gov", "clinicaltrials.gov",
    "alphafold.ebi.ac.uk", "www.encodeproject.org", "string-db.org", "version-12-0.string-db.org",
    "rest.ensembl.org", "gnomad.broadinstitute.org", "api.platform.opentargets.org",
}
BLOCKED_PATH_PARTS = ("europepmc",)


def _host_ok(url) -> bool:
    from urllib.parse import urlparse
    if WEB:
        return True
    u = urlparse(str(url))
    h = u.hostname or ""
    if h in ALLOWED_HOSTS or (h in DATABASE_HOSTS and not any(p in str(url).lower() for p in BLOCKED_PATH_PARTS)):
        return True
    BLOCKED.append(h + (u.path if h in DATABASE_HOSTS else ""))
    return False


_orig_getaddrinfo = socket.getaddrinfo


def _guarded_getaddrinfo(host, *args, **kwargs):
    h = host.decode() if isinstance(host, bytes) else str(host)
    if h not in ALLOWED_HOSTS | PROXY_HOSTS | DATABASE_HOSTS:
        BLOCKED.append(h)
        raise socket.gaierror(f"network access to {h} is disabled in this evaluation")
    return _orig_getaddrinfo(host, *args, **kwargs)


if not WEB:
    socket.getaddrinfo = _guarded_getaddrinfo


EUTILS_DATE = "&datetype=edat&mindate=1800/01/01&maxdate=2024/12/31"


def _eutils_fix(url: str) -> str:
    """Date-limit every direct E-utilities search (the agent can call Entrez itself, bypassing
    query_pubmed) and refuse any request that names the source article's PMID."""
    s = str(url)
    if "eutils.ncbi.nlm.nih.gov" not in s:
        return s
    if SOURCE_PMID and re.search(rf"(?<!\d){SOURCE_PMID}(?!\d)", s):
        BLOCKED.append(f"eutils:source_pmid:{SOURCE_PMID}")
        raise PermissionError("request for the source article is disabled in this evaluation")
    if "esearch.fcgi" in s and "maxdate=" not in s:
        s += ("&" if "?" in s else "?") + EUTILS_DATE.lstrip("&")
    return s


def _install_url_guards():
    import urllib.request

    import httpx
    import requests

    _req = requests.Session.request

    def guarded_request(self, method, url, *a, **k):
        if not _host_ok(url):
            raise requests.ConnectionError(f"network access to {url} is disabled in this evaluation")
        if "eutils.ncbi.nlm.nih.gov" in str(url):
            full = requests.Request(method, url, params=k.get("params"), data=k.get("data")).prepare()
            body = full.body.decode() if isinstance(full.body, bytes) else (full.body or "")
            _eutils_fix(f"{full.url}&{body}")  # PMID check over URL and form body
            url = _eutils_fix(full.url)
            k.pop("params", None)
        resp = _req(self, method, url, *a, **k)
        if WEB and not _local(url):
            ev = {"type": "fetch", "url": str(resp.url), "status": resp.status_code, "hits": source_hits(resp.url)}
            ctype = resp.headers.get("Content-Type", "")
            if not k.get("stream") and any(x in ctype for x in ("text", "json", "xml", "html")):
                ev["hits"] = sorted(set(ev["hits"]) | set(source_hits(resp.text[:3_000_000])))
            WEB_EVENTS.append(ev)
        return resp

    requests.Session.request = guarded_request

    _open = urllib.request.OpenerDirector.open

    def guarded_open(self, fullurl, *a, **k):
        url = fullurl.full_url if hasattr(fullurl, "full_url") else fullurl
        if not _host_ok(url):
            raise urllib.error.URLError(f"network access to {url} is disabled in this evaluation")
        if "eutils.ncbi.nlm.nih.gov" in str(url):
            data = k.get("data") if "data" in k else (a[0] if a else getattr(fullurl, "data", None))
            body = data.decode() if isinstance(data, bytes) else (data or "")
            if "esearch.fcgi" in str(url) and body and "maxdate=" not in body:
                # POSTed search (Biopython does this for long queries): add the date limit to the body
                body += EUTILS_DATE
                if hasattr(fullurl, "data"):
                    fullurl.data = body.encode()
                elif "data" in k:
                    k["data"] = body.encode()
                else:
                    a = (body.encode(),) + tuple(a[1:])
            _eutils_fix(f"{url}&{body}")
            new = _eutils_fix(url)
            if hasattr(fullurl, "full_url"):
                fullurl.full_url = new
            else:
                fullurl = new
        if WEB and not _local(url):
            WEB_EVENTS.append({"type": "fetch", "url": str(url), "via": "urllib", "hits": source_hits(url)})
        return _open(self, fullurl, *a, **k)

    urllib.request.OpenerDirector.open = guarded_open

    for cls in (httpx.Client, httpx.AsyncClient):
        _send = cls.send

        def make(_send):
            def guarded_send(self, request, *a, **k):
                if not _host_ok(request.url):
                    raise httpx.ConnectError(f"network access to {request.url} is disabled in this evaluation")
                return _send(self, request, *a, **k)
            return guarded_send

        cls.send = make(_send)


_install_url_guards()

PUBMED_CUTOFF = "2024/12/31"
SOURCE_PMID = None  # set in main()


def query_pubmed(query: str, max_papers: int = 10, max_retries: int = 3) -> str:
    """Query PubMed for papers based on the provided search query.

    Parameters
    ----------
    - query (str): The search query string.
    - max_papers (int): The maximum number of papers to retrieve (default: 10).
    - max_retries (int): Maximum number of retry attempts with modified queries (default: 3).

    Returns
    -------
    - str: The formatted search results or an error message.

    """
    from pymed import PubMed

    def restrict(q: str) -> str:
        # The source PMID is not named in the query: the URL guard refuses any E-utilities request
        # that contains it. The date limit already excludes it, and efetch of it stays blocked.
        return f'({q}) AND ("1800/01/01"[EDAT] : "{PUBMED_CUTOFF}"[EDAT])'

    try:
        pubmed = PubMed(tool="biomni-eval", email="")
        papers = list(pubmed.query(restrict(query), max_results=max_papers))
        retries = 0
        while not papers and retries < max_retries:
            retries += 1
            words = query.split()
            simplified = " ".join(words[:-retries]) if len(words) > retries else query
            time.sleep(1)
            papers = list(pubmed.query(restrict(simplified), max_results=max_papers))
        papers = [p for p in papers if str(getattr(p, "pubmed_id", "")).split("\n")[0] != str(SOURCE_PMID)]
        if papers:
            return "\n\n".join(
                f"Title: {p.title}\nAbstract: {p.abstract}\nJournal: {p.journal}" for p in papers
            )
        return "No papers found on PubMed after multiple query attempts."
    except Exception as e:
        return f"Error querying PubMed: {e}"


class OpenAIRoleFixLLM:
    """Wrap Biomni's ChatOpenAI client for llama.cpp's server.

    Biomni appends code-execution results as assistant messages, so the history can hold several
    assistant messages in a row, which llama.cpp rejects (Anthropic's API merges them). Here,
    observations are sent as user messages and any remaining same-role neighbours are merged.
    The class name keeps "openai" so Biomni still adds its tag-format reminder for OpenAI-style models.
    """

    def __init__(self, llm):
        self._llm = llm
        self.model_name = getattr(llm, "model_name", "")

    def invoke(self, messages, *a, **k):
        from langchain_core.messages import AIMessage, HumanMessage

        fixed = []
        for m in messages:
            if isinstance(m, AIMessage) and str(m.content).lstrip().startswith("<observation>"):
                m = HumanMessage(content=m.content)
            if fixed and type(fixed[-1]) is type(m) and not isinstance(m, type(messages[0])):
                fixed[-1] = type(m)(content=f"{fixed[-1].content}\n\n{m.content}")
            else:
                fixed.append(m)
        return self._llm.invoke(fixed, *a, **k)

    def __getattr__(self, name):
        return getattr(self._llm, name)


def _disabled(*args, **kwargs):
    return "This tool is disabled in this evaluation (no web access)."


WEB_TOOLS = {"search_google", "extract_url_content", "extract_pdf_content", "query_scholar", "query_arxiv",
             "fetch_supplementary_info_from_doi"}
# The paid Claude web search is never enabled.
DISABLED_TOOLS = {"advanced_web_search_claude"} | (set() if WEB else WEB_TOOLS)


def search_google(query: str, num_results: int = 3, language: str = "en") -> list[dict]:
    """Search using Google search.

    Args:
        query (str): The search query (e.g., "protocol text or seach question")
        num_results (int): Number of results to return (default: 10)
        language (str): Language code for search results (default: 'en')

    Returns:
        List[dict]: List of dictionaries containing search results with title and URL

    """
    from ddgs import DDGS
    results, engine, err = [], None, None
    # ddgs backends fail at random ("No results found" for a query that works a second later), so retry.
    for attempt in range(4):
        for be in ("google", "bing", "auto"):
            try:
                results = DDGS().text(query, max_results=num_results, backend=be,
                                      region="us-en" if language == "en" else f"{language}-{language}")
                engine = be
                if results:
                    break
            except Exception as e:
                err = repr(e)
        if results:
            break
        time.sleep(2 + 3 * attempt)
    ev = {"type": "search", "query": query, "engine": engine, "error": None if results else err, "results": []}
    out = ""
    for rank, r in enumerate(results, 1):
        title, url, desc = r.get("title", ""), r.get("href", ""), r.get("body", "")
        ev["results"].append({"rank": rank, "title": title, "url": url, "snippet": desc,
                              "hits": source_hits(f"{url} {title} {desc}", result_title=title)})
        out += f"Title: {title}\nURL: {url}\nDescription: {desc}\n\n"
    ev["hits"] = sorted({h for r in ev["results"] for h in r["hits"]})
    WEB_EVENTS.append(ev)
    return out


def _logged_tool(name, fn):
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            out = fn(*a, **k)
        except Exception as e:
            WEB_EVENTS.append({"type": "tool", "tool": name, "args": repr((a, k))[:500], "error": repr(e)[:500], "hits": []})
            raise
        WEB_EVENTS.append({"type": "tool", "tool": name, "args": repr((a, k))[:500], "chars": len(str(out)),
                           "hits": source_hits(str(out))})
        return out
    return wrapper

TASK = (
    "Answer the following clinical question about a patient case.\n\n"
    "{question}\n\n"
    "You may use the available tools, including a PubMed literature search{web}, if helpful. "
    "When you are done, give ONLY the final answer inside <solution></solution> as a short phrase "
    "(for example the diagnosis), with no explanation."
)


def main():
    global SOURCE_PMID
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", required=True)
    ap.add_argument("--question-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-path", default=os.path.join(os.path.expanduser(os.environ.get("BIOMNI_DIR", "~/biomni_pilot")), "data"))
    args = ap.parse_args()

    q = json.loads(Path(args.question_file).read_text())[args.qid]
    SOURCE_PMID = q.get("source_pmid")
    SOURCE.update(pmid=str(q.get("source_pmid") or ""), pmcid=str(q.get("source_pmcid") or ""),
                  doi=str(q.get("source_doi") or ""), title=str(q.get("source_title") or ""))
    for k_ in list(SOURCE):
        if SOURCE[k_].lower() in ("", "nan", "none"):
            SOURCE[k_] = ""

    import biomni.tool.literature as lit
    lit.query_pubmed = query_pubmed
    for name in DISABLED_TOOLS:
        if hasattr(lit, name):
            setattr(lit, name, _disabled)
    if WEB:
        lit.search_google = search_google
        for name in WEB_TOOLS - {"search_google"}:
            setattr(lit, name, _logged_tool(name, getattr(lit, name)))

    import biomni.agent.a1 as a1mod
    _orig_read = a1mod.read_module2api

    def _read_filtered():
        m = _orig_read()
        return {mod: [t for t in tools if t.get("name") not in DISABLED_TOOLS] for mod, tools in m.items()}

    a1mod.read_module2api = _read_filtered

    agent = a1mod.A1(path=args.data_path, llm=MODEL, source="Custom", base_url=BASE_URL,
                     api_key="EMPTY", expected_data_lake_files=[], timeout_seconds=300)
    agent.llm = OpenAIRoleFixLLM(agent.llm)

    t0 = time.time()
    err = None
    try:
        log, final = agent.go(TASK.format(question=q["question"], web=" and web search" if WEB else ""))
    except Exception as e:  # keep going; record the failure
        log, final, err = getattr(agent, "log", []), "", repr(e)
    elapsed = time.time() - t0

    import re
    m = re.findall(r"<solution>(.*?)</solution>", final or "", re.DOTALL)
    answer = m[-1].strip() if m else (final or "").strip()[-500:]

    out = {
        "question_id": args.qid,
        "answer": answer,
        "final_message": final,
        "error": err,
        "seconds": round(elapsed, 1),
        "n_steps": len(log),
        "blocked_hosts": sorted(set(BLOCKED)),
    }
    if WEB:
        out["web"] = {
            "n_searches": sum(e["type"] == "search" for e in WEB_EVENTS),
            "n_fetches": sum(e["type"] == "fetch" for e in WEB_EVENTS),
            "n_tool_calls": sum(e["type"] == "tool" for e in WEB_EVENTS),
            "source_in_search_results": any(e["type"] == "search" and e["hits"] for e in WEB_EVENTS),
            "source_in_fetched_or_tool_output": any(e["type"] != "search" and e["hits"] for e in WEB_EVENTS),
        }
    od = Path(args.out_dir)
    (od / "answers").mkdir(parents=True, exist_ok=True)
    (od / "logs").mkdir(parents=True, exist_ok=True)
    (od / "answers" / f"{args.qid}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (od / "logs" / f"{args.qid}.txt").write_text("\n\n".join(map(str, log)), encoding="utf-8")
    if WEB:
        (od / "logs" / f"{args.qid}_web.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in WEB_EVENTS), encoding="utf-8")
    print(json.dumps({k: out.get(k) for k in ("question_id", "answer", "seconds", "n_steps", "blocked_hosts", "error", "web")},
                     ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())

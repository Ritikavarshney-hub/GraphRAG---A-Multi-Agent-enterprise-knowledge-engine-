"""
Evaluate the GraphRAG pipeline against a plain vector-RAG baseline.

Both systems use the same LLM (settings.llm_model via Groq) and the same answer
prompt (the pipeline's reasoner node), so the only difference is retrieval:

  vector_rag : top-4 chunks from Qdrant -> reasoner
  graphrag   : router -> retriever (vector + graph facts, or community
               summaries) -> reasoner  (-> verifier with --with-verifier)

Metrics per question:
  correctness     LLM judge vs the reference answer: 1, 0.5 or 0
  grounded        LLM judge: is the answer supported by the retrieved context? 1, 0.5 or 0
  keyword_recall  fraction of reference keyword groups found in the answer (deterministic)
  router_correct  graphrag only: did the router pick the question's labelled type?
  latency, LLM calls and tokens (judge calls excluded)

Results are cached per question in data/eval/results/cache/, so a run that
hits Groq's rate limits can be resumed by running the same command again.

Run (from the repository root):
    python -m src.evaluation.run_eval
    python -m src.evaluation.run_eval --limit 3            # quick smoke test
    python -m src.evaluation.run_eval --with-verifier      # also run the verifier agent
    python -m src.evaluation.run_eval --report-only       # rebuild the report from cache
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path
from statistics import mean

from groq import Groq, RateLimitError, APIStatusError, APIConnectionError

from src.config import settings

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = ROOT / "data" / "eval" / "questions.json"
RESULTS_DIR = ROOT / "data" / "eval" / "results"
CACHE_DIR = RESULTS_DIR / "cache"

SYSTEMS = ["vector_rag", "graphrag"]
MIN_SECONDS_BETWEEN_CALLS = 2.5   # stay under Groq's requests-per-minute limit
MAX_RETRIES = 12

_client = Groq(api_key=settings.groq_api_key)
_last_call = 0.0
_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


# --- Rate-limited LLM call with usage tracking ----------------------------

def _create(**kwargs):
    """Call Groq with throttling and retries on rate limits / transient errors."""
    global _last_call
    for attempt in range(MAX_RETRIES):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            return _client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError, APIStatusError) as e:
            status = getattr(e, "status_code", None)
            if isinstance(e, APIStatusError) and not isinstance(e, RateLimitError) and status not in (500, 502, 503):
                raise
            retry_after = None
            response = getattr(e, "response", None)
            if response is not None:
                try:
                    retry_after = float(response.headers.get("retry-after", ""))
                except ValueError:
                    pass
            delay = retry_after if retry_after else min(60, 5 * 2 ** attempt)
            message = str(e)
            if "per day" in message or "TPD" in message or "RPD" in message:
                raise SystemExit(
                    f"Groq daily limit reached ({message[:200]}...). "
                    "Results so far are cached; re-run the same command later to resume."
                )
            print(f"    [rate limit / transient error] waiting {delay:.0f}s (attempt {attempt + 1})")
            time.sleep(delay)
    raise RuntimeError("Groq request failed after retries")


def tracked_call_llm(prompt: str, max_tokens: int = 500) -> str:
    """Drop-in replacement for graph_rag_agent.call_llm that records usage."""
    from src.agents import graph_rag_agent

    response = _create(
        model=graph_rag_agent.MODEL_NAME,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    _usage["calls"] += 1
    if response.usage:
        _usage["prompt_tokens"] += response.usage.prompt_tokens
        _usage["completion_tokens"] += response.usage.completion_tokens
    return response.choices[0].message.content.strip()


# --- The two systems -------------------------------------------------------

def run_vector_rag(question: str) -> dict:
    from src.agents import graph_rag_agent as agent
    from src.agents.tools import vector_search

    chunks = vector_search(question, top_k=4)
    # Same chunk formatting as the pipeline's local retrieval path, without graph facts.
    context = "\n\n---\n\n".join(
        f"[Document excerpt, score={c['score']:.2f}]\n{c['text'][:500]}" for c in chunks
    )
    state = {"query": question, "search_type": "", "context": context, "answer": "", "verification": ""}
    state.update(agent.reasoning_node(state))
    return {"answer": state["answer"], "context": context, "search_type": None, "verification": None}


def run_graphrag(question: str, skip_verifier: bool) -> dict:
    from src.agents import graph_rag_agent as agent

    state = {"query": question, "search_type": "", "context": "", "answer": "", "verification": ""}
    state.update(agent.router_node(state))
    state.update(agent.retriever_node(state))
    state.update(agent.reasoning_node(state))
    if not skip_verifier:
        state.update(agent.verifier_node(state))
    return {
        "answer": state["answer"],
        "context": state["context"],
        "search_type": state["search_type"],
        "verification": state["verification"] or None,
    }


# --- Scoring ------------------------------------------------------------------

JUDGE_PROMPT = """You are grading an answer produced by a question-answering system.

QUESTION:
{question}

REFERENCE ANSWER (written by a human from the source documents):
{reference}

RETRIEVED CONTEXT THE SYSTEM WAS GIVEN:
{context}

SYSTEM ANSWER:
{answer}

Grade two things:
1. correctness: does the system answer agree with the reference answer?
   1 = correct and covers the main points; 0.5 = partly correct or covers only some key points;
   0 = wrong, missing, or says it cannot answer.
   Judge whether every part of the question is answered correctly; omitting minor details that
   the question did not ask for does not reduce the score.
   For questions whose reference lists "Key points", give 1 if most key points are covered.
2. grounded: are the claims in the system answer supported by the retrieved context?
   1 = all supported; 0.5 = some claims unsupported; 0 = mostly unsupported.
   An answer that only says the context is insufficient counts as grounded = 1.

Respond with ONLY JSON: {{"correctness": <1|0.5|0>, "grounded": <1|0.5|0>, "reason": "<one sentence>"}}"""


def judge(question: dict, answer: str, context: str, judge_model: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=question["question"],
        reference=question["reference"],
        context=context[:6000],
        answer=answer,
    )
    extra = {}
    if judge_model.startswith("openai/gpt-oss"):
        # Reasoning models spend completion tokens on hidden reasoning first.
        extra = {"reasoning_effort": "low", "include_reasoning": False}
    response = _create(
        model=judge_model,
        max_tokens=1500,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
        **extra,
    )
    raw = response.choices[0].message.content.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}

    def score(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return min((1.0, 0.5, 0.0), key=lambda s: abs(s - value))

    return {
        "correctness": score(data.get("correctness")),
        "grounded": score(data.get("grounded")),
        "judge_reason": data.get("reason", raw[:200]),
    }


def keyword_recall(answer: str, groups: list[list[str]]) -> float:
    text = answer.lower()
    hits = sum(1 for group in groups if any(k in text for k in group))
    return hits / len(groups) if groups else 0.0


# --- Running ------------------------------------------------------------------

def evaluate(system: str, question: dict, skip_verifier: bool, judge_model: str) -> dict:
    before = dict(_usage)
    start = time.time()
    if system == "vector_rag":
        out = run_vector_rag(question["question"])
    else:
        out = run_graphrag(question["question"], skip_verifier)
    latency = time.time() - start
    usage = {k: _usage[k] - before[k] for k in _usage}

    grades = judge(question, out["answer"], out["context"], judge_model)
    return {
        "system": system,
        "id": question["id"],
        "type": question["type"],
        "multi_hop": question["multi_hop"],
        "question": question["question"],
        "answer": out["answer"],
        "search_type": out["search_type"],
        "router_correct": (out["search_type"] == question["type"]) if out["search_type"] else None,
        "verification": out["verification"],
        "keyword_recall": round(keyword_recall(out["answer"], question["keywords"]), 3),
        **grades,
        "latency_s": round(latency, 2),
        "llm_calls": usage["calls"],
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "system_model": settings.llm_model,
        "judge_model": judge_model,
        "context": out["context"],
    }


def avg(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(mean(values), 3) if values else None


def build_report(questions: list[dict]) -> str:
    rows = []
    for system in SYSTEMS:
        for q in questions:
            path = CACHE_DIR / f"{system}__{q['id']}.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        return "No cached results yet."

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["system", "id", "type", "multi_hop", "question", "search_type", "router_correct",
              "correctness", "grounded", "keyword_recall", "latency_s", "llm_calls",
              "prompt_tokens", "completion_tokens", "judge_reason", "answer"]
    with (RESULTS_DIR / "per_question.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    subsets = [
        ("All", lambda r: True),
        ("Local (fact)", lambda r: r["type"] == "local"),
        ("  of which multi-hop", lambda r: r["multi_hop"]),
        ("Global (theme)", lambda r: r["type"] == "global"),
    ]
    summary = {}
    lines = [
        "# Evaluation results",
        "",
        f"Questions scored: {len({r['id'] for r in rows})} of {len(questions)}. "
        f"Benchmark: {sum(q['type'] == 'local' for q in questions)} local "
        f"({sum(q['multi_hop'] for q in questions)} of them multi-hop), "
        f"{sum(q['type'] == 'global' for q in questions)} global. "
        f"System model: {rows[0].get('system_model')}. Judge model: {rows[0]['judge_model']}.",
        "",
        "Latency includes the pauses the script adds between calls to stay within Groq's rate limits, "
        "so compare LLM calls and tokens for cost.",
        "",
        "| Subset | System | n | Correctness | Grounded | Keyword recall | Latency (s) | LLM calls | Tokens (in/out) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, keep in subsets:
        for system in SYSTEMS:
            sel = [r for r in rows if r["system"] == system and keep(r)]
            if not sel:
                continue
            stats = {
                "n": len(sel),
                "correctness": avg(sel, "correctness"),
                "grounded": avg(sel, "grounded"),
                "keyword_recall": avg(sel, "keyword_recall"),
                "latency_s": avg(sel, "latency_s"),
                "llm_calls": avg(sel, "llm_calls"),
                "prompt_tokens": avg(sel, "prompt_tokens"),
                "completion_tokens": avg(sel, "completion_tokens"),
            }
            summary.setdefault(name.strip(), {})[system] = stats
            lines.append(
                f"| {name.strip()} | {system} | {stats['n']} | {stats['correctness']} | {stats['grounded']} | "
                f"{stats['keyword_recall']} | {stats['latency_s']} | {stats['llm_calls']} | "
                f"{stats['prompt_tokens']:.0f} / {stats['completion_tokens']:.0f} |"
            )

    graph_rows = [r for r in rows if r["system"] == "graphrag"]
    if graph_rows:
        lines += ["", "## Router (graphrag)", "",
                  "| Labelled type | Routed local | Routed global |", "|---|---|---|"]
        for t in ("local", "global"):
            sel = [r for r in graph_rows if r["type"] == t]
            lines.append(f"| {t} | {sum(r['search_type'] == 'local' for r in sel)} | "
                         f"{sum(r['search_type'] == 'global' for r in sel)} |")
        summary["router_accuracy"] = avg(graph_rows, "router_correct")
        lines += ["", f"Router accuracy: {summary['router_accuracy']}"]

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = "\n".join(lines) + "\n"
    (RESULTS_DIR / "summary.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--with-verifier", action="store_true",
                        help="also run the verifier agent (it never changes the answer, so it is skipped by default to save requests)")
    parser.add_argument("--judge-model", default="openai/gpt-oss-120b",
                        help="a different model from the one being tested, to avoid self-grading")
    parser.add_argument("--force", action="store_true", help="ignore cached results")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    if args.limit:
        questions = questions[: args.limit]

    if not args.report_only:
        from src.agents import graph_rag_agent
        graph_rag_agent.call_llm = tracked_call_llm   # nodes look up call_llm at call time

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for q in questions:
            for system in args.systems:
                path = CACHE_DIR / f"{system}__{q['id']}.json"
                if path.exists() and not args.force:
                    continue
                print(f"[{q['id']}] {system}: {q['question']}")
                result = evaluate(system, q, not args.with_verifier, args.judge_model)
                path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"    correctness={result['correctness']} grounded={result['grounded']} "
                      f"keywords={result['keyword_recall']} route={result['search_type']}")

    print("\n" + build_report(questions))


if __name__ == "__main__":
    main()

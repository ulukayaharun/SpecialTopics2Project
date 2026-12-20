"""The Jobwise LangGraph pipeline and a single `analyze()` entry point for the UI, CLI and tests.

    parse -> beceri_cikarimi -> retrieval -> gap_analizi -> revizyon_onerisi -> sema_dogrulama
                                                              ^                   |  (hata)
                                                              +---- repair <------+  max 2 kez
                                                                     fallback <---+  sonra kural tabanli yedek

Run from the project root:  python -m app.graph data/demo/data_engineer/cv.txt data/demo/data_engineer/job.txt
"""
import argparse
import json
import time
from functools import lru_cache
from typing import Any, TypedDict

from .generators import make_generator
from .nodes import after_validation, extract, fallback, gap_analysis, make_generate, make_retrieval, parse, validate


class JobwiseState(TypedDict, total=False):
    cv_text: str
    job_text: str
    cv_sections: dict
    job: dict
    requirements: list
    requirements_order: list
    cv_skills: list
    retrieved: list
    context: list
    matched_skills: list
    raw_output: str
    report: Any
    errors: list
    attempts: int
    mode: str
    fallback_used: bool
    generator_error: str
    first_output: str
    trace: list


@lru_cache(maxsize=2)
def get_search(kind="hybrid"):
    """Hybrid (BM25 + FAISS + RRF + BGE rerank) search, or BM25 only when the ONNX models are unavailable."""
    if kind == "hybrid":
        try:
            from retrieval.hybrid import get_retriever

            retriever = get_retriever()
            return retriever.search, "hybrid_rerank"
        except Exception as failure:  # noqa: BLE001 - degrade gracefully for the demo
            print(f"Hybrid retrieval unavailable ({failure}); using BM25.")
    from retrieval.chunking import DEFAULT_PROFILE, chunk_documents, load_documents
    from retrieval.lexical import LexicalRetriever

    return LexicalRetriever(chunk_documents(load_documents()), DEFAULT_PROFILE).search, "bm25"


def steps(search, generator):
    return {
        "parse": parse, "beceri_cikarimi": extract, "retrieval": make_retrieval(search),
        "gap_analizi": gap_analysis, "revizyon_onerisi": make_generate(generator),
        "repair": make_generate(generator, "repair"), "sema_dogrulama": validate, "fallback": fallback,
    }


def build_graph(search, generator):
    from langgraph.graph import END, START, StateGraph

    nodes = steps(search, generator)
    graph = StateGraph(JobwiseState)
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, "parse")
    for source, target in (("parse", "beceri_cikarimi"), ("beceri_cikarimi", "retrieval"),
                           ("retrieval", "gap_analizi"), ("gap_analizi", "revizyon_onerisi"),
                           ("revizyon_onerisi", "sema_dogrulama"), ("repair", "sema_dogrulama"),
                           ("fallback", "sema_dogrulama")):
        graph.add_edge(source, target)
    graph.add_conditional_edges("sema_dogrulama", after_validation,
                                {"repair": "repair", "fallback": "fallback", "done": END})
    return graph.compile()


def run_without_langgraph(state, search, generator):
    """Same control flow as the graph, for environments without the langgraph package."""
    nodes = steps(search, generator)
    for name in ("parse", "beceri_cikarimi", "retrieval", "gap_analizi", "revizyon_onerisi", "sema_dogrulama"):
        state = {**state, **nodes[name](state)}
    while (route := after_validation(state)) != "done":
        state = {**state, **nodes[route](state)}
        state = {**state, **nodes["sema_dogrulama"](state)}
    return state


def analyze(cv_text, job_text, generator="rule", search=None, method="custom", use_langgraph=True):
    """Run the whole pipeline and return the final state (report, citations context, trace)."""
    generator = make_generator(generator) if isinstance(generator, (str, type(None))) else generator
    if search is None:
        search, method = get_search()
    started = time.perf_counter()
    initial = {"cv_text": cv_text, "job_text": job_text, "attempts": 0, "trace": []}
    try:
        if not use_langgraph:
            raise ImportError
        state = build_graph(search, generator).invoke(initial, {"recursion_limit": 25})
        engine = "langgraph"
    except ImportError:
        state = run_without_langgraph(initial, search, generator)
        engine = "sequential"
    state = dict(state)
    state.update(engine=engine, retrieval_method=method, seconds=round(time.perf_counter() - started, 2),
                 retries=max(0, state.get("attempts", 1) - 1))
    return state


def main():
    from .parsers import read_document

    parser = argparse.ArgumentParser(description="Jobwise CV analysis from the terminal")
    parser.add_argument("cv", help="CV file (PDF, DOCX or TXT)")
    parser.add_argument("job", help="Job posting text file")
    parser.add_argument("--generator", default="rule",
                        help="rule | ollama[:model] | hf-qlora | hf-base (default: rule)")
    parser.add_argument("--lexical", action="store_true", help="BM25 only (no ONNX models)")
    args = parser.parse_args()
    search, method = get_search("bm25" if args.lexical else "hybrid")
    state = analyze(read_document(args.cv), read_document(args.job), args.generator, search, method)
    print(json.dumps(state["report"], ensure_ascii=False, indent=2))
    print(f"\nmode={state['mode']} engine={state['engine']} retrieval={method} "
          f"retries={state['retries']} seconds={state['seconds']}")


if __name__ == "__main__":
    main()

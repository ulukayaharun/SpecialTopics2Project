"""Jobwise single-page Streamlit app.

    streamlit run app/ui.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / ".jobwise-deps"):
    if str(path) not in sys.path:
        sys.path.insert(0 if path == ROOT else len(sys.path), str(path))

import streamlit as st  # noqa: E402

from app.graph import analyze, get_search  # noqa: E402
from app.parsers import read_document  # noqa: E402

DEMO = ROOT / "data" / "demo"
SCENARIOS = {"Veri Mühendisi (Data Engineer)": "data_engineer",
             "Bilgi Güvenliği Analisti": "security_analyst",
             "BT Proje Yönetimi Uzmanı": "project_manager"}
IMPORTANCE = {"critical": "🔴 kritik", "important": "🟠 önemli", "nice_to_have": "🟢 artı"}
GENERATORS = {"Kural tabanlı (çevrimdışı, her zaman çalışır)": "rule",
              "Ollama · qwen2.5:7b (yerel LLM)": "ollama:qwen2.5:7b",
              "Hugging Face · Qwen2.5-7B + QLoRA adapter (GPU)": "hf-qlora",
              "Hugging Face · Qwen2.5-7B base (GPU)": "hf-base"}

st.set_page_config(page_title="Jobwise – CV Uyum Analizi", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Retrieval indeksleri yükleniyor (BM25 + FAISS + BGE)…")
def search_backend(kind):
    return get_search(kind)


def citation_badges(citations, context):
    chunks = {chunk["chunk_id"]: chunk for chunk in context}
    for citation in citations:
        chunk = chunks.get(citation["chunk_id"], {})
        label = "İlan" if citation["chunk_id"] == "user_posting" else chunk.get("doc_type", "kaynak")
        quote = citation.get("quote") or chunk.get("text", "")[:200]
        st.caption(f"📎 `{citation['chunk_id']}` · {label} · [{citation['source'][:60]}]({citation['source']})"
                   if citation["source"].startswith("http") else
                   f"📎 `{citation['chunk_id']}` · {citation['source']}")
        if quote:
            st.markdown(f"> {quote}")


st.title("📄 Jobwise")
st.markdown("**CV – İş İlanı Uyum Analizi ve Kaynak Gösterimli CV Revizyon Asistanı** · "
            "Hibrit retrieval (BM25 + FAISS → RRF → BGE re-ranker) · LangGraph akışı · Pydantic şema doğrulama")

with st.sidebar:
    st.header("Ayarlar")
    generator_label = st.selectbox("Rapor üreticisi", list(GENERATORS))
    if GENERATORS[generator_label].startswith("ollama"):
        from app.generators import OllamaGenerator

        ollama = OllamaGenerator(GENERATORS[generator_label].partition(":")[2])
        try:
            models = ollama.available_models()
            if ollama.model in models or f"{ollama.model}:latest" in models:
                st.success(f"Ollama hazır · {ollama.model}")
            else:
                st.warning(f"Ollama çalışıyor ama model yok: `ollama pull {ollama.model}` · mevcut: {', '.join(models) or '—'}")
        except OSError:
            st.error("Ollama sunucusuna ulaşılamıyor (http://localhost:11434). Analiz kural tabanlı yedeğe düşer.")
        st.caption("CPU'da 7B model bir rapor için birkaç dakika sürebilir.")
    elif GENERATORS[generator_label].startswith("hf"):
        import importlib.util

        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
            st.error("transformers/torch kurulu değil; bu seçenek Colab GPU'da çalışır. Analiz yedeğe düşer.")
        else:
            import torch

            (st.success if torch.cuda.is_available() else st.error)(
                "CUDA GPU bulundu" if torch.cuda.is_available() else "CUDA GPU yok; 4-bit Qwen yüklenemez, analiz yedeğe düşer.")
    retrieval_kind = st.radio("Retrieval", ["hybrid", "bm25"], horizontal=True,
                              help="hybrid: BM25 + FAISS + RRF + BGE re-rank · bm25: yalnız sözcüksel")
    st.divider()
    st.subheader("Demo senaryosu")
    scenario = st.selectbox("Hazır senaryo yükle", ["—"] + list(SCENARIOS))
    st.caption("Tüm CV'ler sentetiktir; gerçek kişisel veri yoktur.")
    st.divider()
    st.caption("LLM seçilip ulaşılamazsa veya çıktısı şemayı/kaynak kontrolünü 2 onarım denemesinde "
               "geçemezse akış kural tabanlı yedek rapora düşer.")

left, right = st.columns(2)
default_cv = default_job = ""
if scenario != "—":
    folder = DEMO / SCENARIOS[scenario]
    default_cv = (folder / "cv.txt").read_text(encoding="utf-8")
    default_job = (folder / "job.txt").read_text(encoding="utf-8")
with left:
    st.subheader("1 · CV")
    upload = st.file_uploader("CV yükle (PDF, DOCX veya TXT)", type=["pdf", "docx", "txt"])
    cv_text = default_cv
    if upload is not None:
        try:
            cv_text = read_document(upload.getvalue(), upload.name)
        except ValueError as failure:
            st.error(str(failure))
    cv_text = st.text_area("CV metni", cv_text, height=320, key=f"cv-{scenario}-{upload.name if upload else ''}")
with right:
    st.subheader("2 · İş ilanı")
    job_text = st.text_area("İlan metnini yapıştır", default_job, height=390, key=f"job-{scenario}")

if st.button("🔍 Analiz et", type="primary", use_container_width=True):
    if not cv_text.strip() or not job_text.strip():
        st.warning("CV ve ilan metni gerekli.")
        st.stop()
    search, method = search_backend(retrieval_kind)
    with st.spinner("LangGraph akışı çalışıyor… (LLM seçiliyse birkaç dakika sürebilir)"):
        st.session_state["result"] = analyze(cv_text, job_text, GENERATORS[generator_label], search, method)

state = st.session_state.get("result")
if state:
    report, context = state.get("report"), state.get("context", [])
    if report is None:
        st.error("Geçerli rapor üretilemedi: " + "; ".join(state.get("errors", [])))
        st.stop()
    st.divider()
    top = st.columns([1, 1, 1, 1])
    scored = bool(state.get("requirements"))
    top[0].metric("Uyum skoru", f"{report['match_score']}/100" if scored else "—")
    top[1].metric("Eşleşen beceri", len(report["matched_skills"]))
    top[2].metric("Eksik beceri", len(report["missing_skills"]))
    top[3].metric("Süre", f"{state['seconds']} sn", f"{state['retries']} onarım", delta_color="off")
    if scored:
        st.progress(report["match_score"] / 100)
    else:
        st.warning("İlanda tanınan bir beceri bulunamadı; uyum skoru hesaplanamadı. İlanın gereksinimler bölümünü de yapıştır.")
    st.markdown(f"### {report['job_title']}")
    st.info(report["overall_summary"])
    if state.get("generator_error"):
        st.warning(f"LLM çağrısı başarısız oldu, rapor kural tabanlı yedekten geldi: {state['generator_error'][:300]}")
    elif "fallback" in str(state.get("mode")):
        st.warning("LLM çıktısı şema/kaynak kontrolünü 2 onarımda geçemedi; rapor kural tabanlı yedekten geldi.")
    st.caption(f"Üretici: `{state.get('mode')}` · Akış: `{state.get('engine')}` · Retrieval: `{state.get('retrieval_method')}`")

    tab_gap, tab_rev, tab_src, tab_json, tab_trace = st.tabs(
        ["Beceri analizi", "Revizyon önerileri", "Kaynaklar", "JSON", "Akış izi"])
    with tab_gap:
        st.markdown("**✅ Eşleşen beceriler:** " + (", ".join(f"`{s}`" for s in report["matched_skills"]) or "—"))
        st.markdown("#### ❗ Eksik beceriler")
        for item in report["missing_skills"]:
            with st.expander(f"{IMPORTANCE[item['importance']]} · **{item['skill']}** · {item['category']}"):
                st.markdown(f"İlandaki kanıt: *{item['evidence_in_job']}*")
                citation_badges(item["citations"], context)
    with tab_rev:
        for number, item in enumerate(report["revision_suggestions"], start=1):
            with st.container(border=True):
                st.markdown(f"**{number}. Bölüm: `{item['cv_section']}`**")
                if item.get("original_text"):
                    st.markdown(f"~~{item['original_text']}~~")
                st.success(item["suggested_text"])
                st.caption(f"Gerekçe: {item['rationale']}")
                citation_badges(item["citations"], context)
    with tab_src:
        cited = {c["chunk_id"] for field in ("missing_skills", "revision_suggestions")
                 for item in report[field] for c in item["citations"]}
        st.caption(f"Modele verilen {len(context)} parça; raporda atıf yapılan: {len(cited)}")
        st.dataframe([{"atıf": "✔" if chunk["chunk_id"] in cited else "", "rank": chunk.get("rank"),
                       "chunk_id": chunk["chunk_id"], "tür": chunk.get("doc_type"),
                       "bölüm": chunk.get("section"), "rerank": chunk.get("rerank_score"),
                       "metin": chunk["text"][:160], "kaynak": chunk["source"]} for chunk in context],
                     use_container_width=True, hide_index=True)
    with tab_json:
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        st.download_button("JobwiseReport JSON indir", payload, "jobwise_report.json", "application/json")
        st.code(payload, language="json")
    with tab_trace:
        st.dataframe(state.get("trace", []), use_container_width=True, hide_index=True)
        if state.get("errors"):
            st.warning("Son doğrulama hataları: " + "; ".join(state["errors"]))

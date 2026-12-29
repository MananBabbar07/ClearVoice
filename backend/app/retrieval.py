import logging
import os
import threading
import time
from typing import Optional

import numpy as np
from Bio import Entrez
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

Entrez.email = os.getenv("NCBI_EMAIL", "your@email.com")
ncbi_api_key = os.getenv("NCBI_API_KEY")
if ncbi_api_key:
    Entrez.api_key = ncbi_api_key

model = None
_reranker = None
_reranker_model_name = None

_entrez_lock = threading.Lock()
_embed_lock = threading.Lock()
_reranker_lock = threading.Lock()
_last_entrez_call = 0.0
_entrez_min_interval = 0.11 if ncbi_api_key else 0.35

STUDY_TYPE_PRIORITY = [
    ("Meta-Analysis", ("meta-analysis",), ()),
    ("Systematic Review", ("systematic review",), ()),
    ("Guideline", ("practice guideline", "guideline"), ()),
    ("Randomized Controlled Trial", ("randomized controlled trial",), ()),
    ("Clinical Trial", ("clinical trial",), ("clinical trial",)),
    ("Observational Study", ("observational study",), ("observational study",)),
    ("Review", ("review",), ()),
    ("Case Reports", ("case reports",), ("case report",)),
    ("Commentary", ("editorial", "comment", "letter", "news"), ()),
]


def _flag_enabled(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


def _parse_int_env(name: str, default: int) -> int:
    try:
        val = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return val if val > 0 else default


def _get_embedder():
    global model
    with _embed_lock:
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("NeuML/pubmedbert-base-embeddings")
        return model


def _get_reranker(model_name: str):
    global _reranker, _reranker_model_name
    with _reranker_lock:
        if _reranker is None or _reranker_model_name != model_name:
            import torch
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(
                model_name,
                device="cpu",
                activation_fn=torch.nn.Identity(),
            )
            _reranker_model_name = model_name
        return _reranker


def preload_models() -> None:
    _get_embedder()
    if _flag_enabled("RERANK"):
        model_name = os.getenv("RERANK_MODEL", "ncbi/MedCPT-Cross-Encoder")
        _get_reranker(model_name)


def map_study_type(publication_types: list) -> str:
    if not publication_types:
        return "Other"
    lowered = [pt.strip().lower() for pt in publication_types if pt]
    if not lowered:
        return "Other"
    for canonical, exact_matches, substr_matches in STUDY_TYPE_PRIORITY:
        if any(pt in exact_matches for pt in lowered):
            return canonical
        if substr_matches and any(sub in pt for pt in lowered for sub in substr_matches):
            return canonical
    return "Other"


def _entrez_call(func, *args, retries: int = 2, **kwargs):
    global _last_entrez_call
    for attempt in range(retries + 1):
        with _entrez_lock:
            elapsed = time.monotonic() - _last_entrez_call
            if elapsed < _entrez_min_interval:
                time.sleep(_entrez_min_interval - elapsed)
            _last_entrez_call = time.monotonic()
        try:
            handle = func(*args, **kwargs)
            record = Entrez.read(handle)
            handle.close()
            return record
        except Exception as e:
            if attempt < retries:
                logger.warning("Entrez call failed (attempt %d/%d): %s", attempt + 1, retries + 1, e)
                time.sleep(0.5 * (attempt + 1))
            else:
                raise


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def search_pubmed_live(query: str, max_results: int = 20) -> list:
    try:
        record = _entrez_call(Entrez.esearch, db="pubmed", term=query, retmax=max_results, sort="relevance")
        return record["IdList"]
    except Exception as e:
        logger.warning("PubMed search error: %s", e)
        return []


def search_pubmed_queries(
    queries: list[str],
    max_results_per_query: int = 20,
    max_candidates: int = 30,
) -> list[str]:
    merged: list[str] = []
    seen = set()
    for query in queries:
        q = query.strip() if isinstance(query, str) else ""
        if not q:
            continue
        for pmid in search_pubmed_live(q, max_results=max_results_per_query):
            pmid_str = str(pmid)
            if pmid_str not in seen:
                seen.add(pmid_str)
                merged.append(pmid_str)
                if len(merged) >= max_candidates:
                    return merged
    return merged


def fetch_abstracts_live(pmids: list) -> list:
    if not pmids:
        return []
    try:
        ids = ",".join(pmids)
        records = _entrez_call(Entrez.efetch, db="pubmed", id=ids, rettype="xml", retmode="xml")

        papers = []
        for article in records["PubmedArticle"]:
            try:
                medline = article["MedlineCitation"]
                art = medline["Article"]

                pmid = str(medline["PMID"])
                title = str(art.get("ArticleTitle", ""))
                abstract_text = art.get("Abstract", {}).get("AbstractText", [""])
                abstract = " ".join([str(a) for a in abstract_text])
                journal = str(art["Journal"]["Title"])
                year = int(art["Journal"]["JournalIssue"]["PubDate"].get("Year", 0) or 0)
                authors = []
                for a in art.get("AuthorList", []):
                    name = f"{a.get('LastName', '')} {a.get('ForeName', '')}".strip()
                    if name:
                        authors.append(name)
                publication_types = [str(pt) for pt in art.get("PublicationTypeList", [])]

                if abstract and len(abstract) > 100:
                    papers.append({
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract,
                        "journal": journal,
                        "year": year,
                        "authors": authors,
                        "publication_types": publication_types,
                        "study_type": map_study_type(publication_types),
                    })
            except Exception:
                continue

        return papers
    except Exception as e:
        logger.warning("PubMed fetch error: %s", e)
        return []


def _rerank_papers(claim: str, candidates: list) -> list:
    model_name = os.getenv("RERANK_MODEL", "ncbi/MedCPT-Cross-Encoder")
    try:
        reranker = _get_reranker(model_name)
        pairs = [(claim, paper["abstract"]) for paper in candidates]
        scores = reranker.predict(pairs)
        if len(scores) != len(candidates):
            raise ValueError("Reranker returned mismatched score count")
        reranked = []
        for paper, score in zip(candidates, scores):
            entry = dict(paper)
            entry["rerank_score"] = round(float(score), 4)
            reranked.append(entry)
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked
    except Exception as e:
        logger.warning("[Rerank] Reranker failed (%s), falling back to cosine order: %s", model_name, e)
        return candidates


def get_similar_papers(
    claim: str,
    top_k: int = 5,
    queries: Optional[list[str]] = None,
    timings: Optional[dict] = None,
) -> list:
    try:
        sim_threshold = float(os.getenv("SIM_THRESHOLD", "0.30"))
    except ValueError:
        sim_threshold = 0.30

    if timings is not None:
        timings.setdefault("esearch", 0.0)
        timings.setdefault("efetch", 0.0)
        timings.setdefault("embed", 0.0)
        timings.setdefault("rerank", 0.0)

    t0 = time.perf_counter()
    embedder = _get_embedder()
    with _embed_lock:
        claim_embedding = embedder.encode(claim).tolist()
    if timings is not None:
        timings["embed"] = round(timings["embed"] + (time.perf_counter() - t0), 4)

    t0 = time.perf_counter()
    if queries:
        pmids = search_pubmed_queries(queries, max_results_per_query=20, max_candidates=30)
    else:
        pmids = search_pubmed_live(claim, max_results=20)
    if timings is not None:
        timings["esearch"] = round(timings["esearch"] + (time.perf_counter() - t0), 4)

    if not pmids:
        return []

    t0 = time.perf_counter()
    papers = fetch_abstracts_live(pmids)
    if timings is not None:
        timings["efetch"] = round(timings["efetch"] + (time.perf_counter() - t0), 4)

    if not papers:
        return []

    t0 = time.perf_counter()
    abstracts = [p["abstract"] for p in papers]
    with _embed_lock:
        embeddings = embedder.encode(abstracts, batch_size=16).tolist()
    if timings is not None:
        timings["embed"] = round(timings["embed"] + (time.perf_counter() - t0), 4)

    scored = []
    for paper, embedding in zip(papers, embeddings):
        similarity = cosine_similarity(claim_embedding, embedding)
        paper["similarity"] = round(float(similarity), 2)
        scored.append(paper)

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    filtered = [p for p in scored if p["similarity"] >= sim_threshold]
    top_sim = scored[0]["similarity"] if scored else 0.0
    logger.info(
        "[Retrieval] claim=%r top_similarity=%.2f kept=%d/%d threshold=%.2f",
        claim,
        top_sim,
        len(filtered),
        len(scored),
        sim_threshold,
    )
    if filtered and _flag_enabled("RERANK"):
        rerank_pool = _parse_int_env("RERANK_POOL", 15)
        pool = filtered[:rerank_pool]
        t0 = time.perf_counter()
        pool = _rerank_papers(claim, pool)
        if timings is not None:
            timings["rerank"] = round(timings["rerank"] + (time.perf_counter() - t0), 4)
        return pool[:top_k]
    return filtered[:top_k]


if __name__ == "__main__":
    claim = input("Enter a health claim: ")
    papers = get_similar_papers(claim)
    for p in papers:
        print(f"\n[{p['similarity']:.2f}] {p['title']} ({p['year']})")
        print(f"  Journal: {p['journal']}")
        print(f"  PMID: {p['pmid']}")

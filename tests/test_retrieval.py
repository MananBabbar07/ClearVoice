from unittest.mock import MagicMock

import numpy as np
import retrieval


def _pubmed_article(pmid: str, abstract: str, pub_types: list, year: str = "2023"):
    return {
        "MedlineCitation": {
            "PMID": pmid,
            "Article": {
                "ArticleTitle": f"Title {pmid}",
                "Abstract": {"AbstractText": [abstract]},
                "Journal": {"Title": "Medical Journal", "JournalIssue": {"PubDate": {"Year": year}}},
                "AuthorList": [{"LastName": "Doe", "ForeName": "Jane"}],
                "PublicationTypeList": pub_types,
            },
        }
    }


def test_map_study_type_all_mappings():
    assert retrieval.map_study_type([]) == "Other"
    assert retrieval.map_study_type(["Meta-Analysis"]) == "Meta-Analysis"
    assert retrieval.map_study_type(["Systematic Review"]) == "Systematic Review"
    assert retrieval.map_study_type(["Practice Guideline"]) == "Guideline"
    assert retrieval.map_study_type(["Guideline"]) == "Guideline"
    assert retrieval.map_study_type(["Randomized Controlled Trial"]) == "Randomized Controlled Trial"
    assert retrieval.map_study_type(["Clinical Trial"]) == "Clinical Trial"
    assert retrieval.map_study_type(["Clinical Trial, Phase III"]) == "Clinical Trial"
    assert retrieval.map_study_type(["Observational Study"]) == "Observational Study"
    assert retrieval.map_study_type(["Prospective Observational Study"]) == "Observational Study"
    assert retrieval.map_study_type(["Review"]) == "Review"
    assert retrieval.map_study_type(["Case Reports"]) == "Case Reports"
    assert retrieval.map_study_type(["Case Report"]) == "Case Reports"
    assert retrieval.map_study_type(["Editorial"]) == "Commentary"
    assert retrieval.map_study_type(["Comment"]) == "Commentary"
    assert retrieval.map_study_type(["Letter"]) == "Commentary"
    assert retrieval.map_study_type(["News"]) == "Commentary"
    assert retrieval.map_study_type(["Journal Article", "Randomized Controlled Trial", "Review"]) == (
        "Randomized Controlled Trial"
    )
    assert retrieval.map_study_type(["Editorial", "Guideline"]) == "Guideline"
    assert retrieval.map_study_type(["Journal Article"]) == "Other"


def test_cosine_similarity_edge_cases():
    assert retrieval.cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert abs(retrieval.cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6


def test_sim_threshold_filtering(monkeypatch, mock_entrez, mock_sentence_transformer):
    monkeypatch.setenv("SIM_THRESHOLD", "0.50")

    search_handle = MagicMock()
    fetch_handle = MagicMock()
    mock_entrez.esearch.return_value = search_handle
    mock_entrez.efetch.return_value = fetch_handle

    long_abs = "A" * 150
    mock_entrez.read.side_effect = [
        {"IdList": ["100", "200"]},
        {
            "PubmedArticle": [
                _pubmed_article("100", long_abs, ["Meta-Analysis"]),
                _pubmed_article("200", long_abs, ["Review"]),
            ]
        },
    ]

    def encode_side_effect(text_or_list, **kwargs):
        if isinstance(text_or_list, list):
            return np.array([[1.0, 0.0], [0.2, 0.98]])
        return np.array([1.0, 0.0])

    mock_sentence_transformer.encode.side_effect = encode_side_effect

    papers = retrieval.get_similar_papers("test claim", top_k=5)
    assert len(papers) == 1
    assert papers[0]["pmid"] == "100"
    assert papers[0]["similarity"] == 1.0
    assert papers[0]["study_type"] == "Meta-Analysis"


def test_sim_threshold_invalid_falls_back_to_default(monkeypatch, mock_entrez, mock_sentence_transformer):
    monkeypatch.setenv("SIM_THRESHOLD", "not-a-float")
    mock_entrez.esearch.return_value = MagicMock()
    mock_entrez.read.return_value = {"IdList": []}

    assert retrieval.get_similar_papers("empty claim") == []


def test_entrez_call_retries_and_errors(mock_entrez):
    handle = MagicMock()
    mock_entrez.esearch.return_value = handle
    mock_entrez.read.side_effect = [RuntimeError("transient"), {"IdList": ["1"]}]

    assert retrieval.search_pubmed_live("claim") == ["1"]
    assert handle.close.called

    mock_entrez.read.side_effect = RuntimeError("permanent")
    assert retrieval.search_pubmed_live("claim") == []


def test_fetch_abstracts_live_empty_and_error(mock_entrez):
    assert retrieval.fetch_abstracts_live([]) == []
    mock_entrez.efetch.side_effect = RuntimeError("fetch failure")
    assert retrieval.fetch_abstracts_live(["123"]) == []


def test_search_pubmed_queries_dedupe_order_and_cap(monkeypatch):
    responses = {
        "q1": [str(i) for i in range(1, 21)],
        "q2": ["5", "10"] + [str(i) for i in range(21, 36)],
        "q3": ["100", "101"],
    }
    monkeypatch.setattr(retrieval, "search_pubmed_live", lambda q, max_results=20: responses[q])

    pmids = retrieval.search_pubmed_queries(["q1", " ", "q2", "q3"], max_results_per_query=20, max_candidates=30)
    assert len(pmids) == 30
    assert pmids[:5] == ["1", "2", "3", "4", "5"]
    assert pmids[20:] == [str(i) for i in range(21, 31)]
    assert len(set(pmids)) == 30


def test_reranker_ordering_override_and_flag_off(
    monkeypatch, mock_entrez, mock_sentence_transformer, mock_cross_encoder
):
    mock_cls, mock_model = mock_cross_encoder
    monkeypatch.setenv("SIM_THRESHOLD", "0.10")
    monkeypatch.setenv("RERANK", "1")
    monkeypatch.setenv("RERANK_MODEL", "custom/reranker")

    long_abs = "Clinical evidence text " * 10
    mock_entrez.esearch.return_value = MagicMock()
    mock_entrez.efetch.return_value = MagicMock()
    mock_entrez.read.side_effect = [
        {"IdList": ["1", "2", "3"]},
        {
            "PubmedArticle": [
                _pubmed_article("1", long_abs + " A", ["Review"]),
                _pubmed_article("2", long_abs + " B", ["Meta-Analysis"]),
                _pubmed_article("3", long_abs + " C", ["Clinical Trial"]),
            ]
        },
    ]

    def encode_side_effect(text_or_list, **kwargs):
        if isinstance(text_or_list, list):
            return np.array([[1.0, 0.0], [0.9, 0.43], [0.8, 0.6]])
        return np.array([1.0, 0.0])

    mock_sentence_transformer.encode.side_effect = encode_side_effect
    mock_model.predict.side_effect = lambda pairs: [0.1, 2.5, -0.4]

    reranked = retrieval.get_similar_papers("test claim", top_k=5)
    assert mock_cls.call_count == 1
    assert mock_cls.call_args.args[0] == "custom/reranker"
    assert "activation_fn" in mock_cls.call_args.kwargs
    assert "default_activation_function" not in mock_cls.call_args.kwargs
    assert [p["pmid"] for p in reranked] == ["2", "1", "3"]
    assert reranked[0]["rerank_score"] == 2.5
    assert "similarity" in reranked[0]

    monkeypatch.setenv("RERANK", "0")
    mock_entrez.read.side_effect = [
        {"IdList": ["1", "2"]},
        {
            "PubmedArticle": [
                _pubmed_article("1", long_abs + " A", ["Review"]),
                _pubmed_article("2", long_abs + " B", ["Meta-Analysis"]),
            ]
        },
    ]
    mock_sentence_transformer.encode.side_effect = lambda text_or_list, **kwargs: (
        np.array([[1.0, 0.0], [0.7, 0.71]]) if isinstance(text_or_list, list) else np.array([1.0, 0.0])
    )
    no_rerank = retrieval.get_similar_papers("test claim", top_k=5)
    assert [p["pmid"] for p in no_rerank] == ["1", "2"]
    assert "rerank_score" not in no_rerank[0]
    assert mock_cls.call_count == 1


def test_reranker_load_failure_falls_back_to_cosine_order(monkeypatch, mock_entrez, mock_sentence_transformer):
    monkeypatch.setenv("SIM_THRESHOLD", "0.10")
    monkeypatch.setenv("RERANK", "1")
    monkeypatch.setattr("sentence_transformers.CrossEncoder", MagicMock(side_effect=RuntimeError("load failed")))

    long_abs = "Abstract content " * 10
    mock_entrez.esearch.return_value = MagicMock()
    mock_entrez.efetch.return_value = MagicMock()
    mock_entrez.read.side_effect = [
        {"IdList": ["10", "20"]},
        {
            "PubmedArticle": [
                _pubmed_article("10", long_abs, ["Review"]),
                _pubmed_article("20", long_abs, ["Meta-Analysis"]),
            ]
        },
    ]
    mock_sentence_transformer.encode.side_effect = lambda text_or_list, **kwargs: (
        np.array([[0.6, 0.8], [1.0, 0.0]]) if isinstance(text_or_list, list) else np.array([1.0, 0.0])
    )

    papers = retrieval.get_similar_papers("claim", top_k=5)
    assert [p["pmid"] for p in papers] == ["20", "10"]
    assert "rerank_score" not in papers[0]


def test_rerank_pool_caps_candidates_sent_to_cross_encoder(
    monkeypatch, mock_entrez, mock_sentence_transformer, mock_cross_encoder
):
    _, mock_model = mock_cross_encoder
    monkeypatch.setenv("SIM_THRESHOLD", "0.10")
    monkeypatch.setenv("RERANK", "1")
    monkeypatch.setenv("RERANK_POOL", "4")

    long_abs = "Abstract text for pooling " * 8
    pmids = [str(i) for i in range(1, 8)]
    mock_entrez.esearch.return_value = MagicMock()
    mock_entrez.efetch.return_value = MagicMock()
    mock_entrez.read.side_effect = [
        {"IdList": pmids},
        {"PubmedArticle": [_pubmed_article(p, long_abs + p, ["Review"]) for p in pmids]},
    ]
    mock_sentence_transformer.encode.side_effect = lambda text_or_list, **kwargs: (
        np.array([[1.0 - i * 0.05, i * 0.05] for i in range(len(pmids))])
        if isinstance(text_or_list, list)
        else np.array([1.0, 0.0])
    )
    seen_counts = []

    def predict_side_effect(pairs):
        seen_counts.append(len(pairs))
        return [float(i) for i in range(len(pairs))]

    mock_model.predict.side_effect = predict_side_effect
    timings = {}
    top = retrieval.get_similar_papers("pool test", top_k=2, timings=timings)
    assert seen_counts == [4]
    assert len(top) == 2
    assert set(["esearch", "efetch", "embed", "rerank"]).issubset(timings.keys())

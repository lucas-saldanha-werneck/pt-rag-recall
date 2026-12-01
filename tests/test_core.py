import json
import pytest

from rag_eval_lite.core import (
    BM25, CharNgram, evaluate, fold, load_jsonl, rank, recall_at_k,
    reciprocal_rank, rrf, stem, tokens_norm, tokens_raw,
)
from rag_eval_lite.cli import main, ROOT

DOCS = {"a": "senha da VPN expira", "b": "férias de verão", "c": "reembolso de viagem"}


def test_fold_removes_accents():
    assert fold("Férias Ação") == "ferias acao"


def test_tokens_raw_keeps_accents_norm_does_not():
    assert "férias" in tokens_raw("As férias")
    assert tokens_norm("As férias") == ["feria"]  # stopword gone, plural stripped


def test_stem_guards_short_words():
    assert stem("dias") == "dias"  # stem would be 3 letters: kept
    assert stem("ferias") == "feria"
    assert stem("as") == "as"
    assert stem("mes") == "mes"


def test_bm25_ranks_matching_doc_first():
    bm = BM25(DOCS, tokens_norm)
    assert rank(bm.scores("reembolso viagem"))[0] == "c"


def test_bm25_accent_folding_matches_unaccented_query():
    raw = BM25(DOCS, tokens_raw).scores("ferias")
    norm = BM25(DOCS, tokens_norm).scores("ferias")
    assert raw["b"] == 0 and norm["b"] > 0


def test_rank_drops_zero_scores_by_default_and_breaks_ties_by_id():
    assert rank({"z": 1.0, "a": 1.0, "m": 0.0}) == ["a", "z"]
    assert rank({"z": 0.0, "a": 0.0}, keep_zero=True) == ["a", "z"]


def test_char_ngram_matches_inflected_word():
    cn = CharNgram(DOCS)
    assert rank(cn.scores("reembolsar viagens"))[0] == "c"


def test_rrf_prefers_docs_ranked_well_in_both_lists():
    assert rrf([["a", "b", "c"], ["c", "a", "b"]])[0] == "a"


def test_rrf_single_list_keeps_order():
    assert rrf([["x", "y", "z"]]) == ["x", "y", "z"]


def test_metrics():
    assert recall_at_k(["a", "b", "c"], ["c"], 2) == 0.0
    assert recall_at_k(["a", "b", "c"], ["c", "a"], 3) == 1.0
    assert recall_at_k(["a", "b", "c"], ["c", "a"], 1) == 0.5
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5
    assert reciprocal_rank(["a"], ["zzz"]) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 1)


def test_evaluate_rejects_unknown_expected_id():
    with pytest.raises(ValueError, match="unknown ids"):
        evaluate(DOCS, [{"q": "x", "expected": ["nope"]}])


def test_load_jsonl_reports_line_number(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id":"a"}\n{oops\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2"):
        load_jsonl(p)


def test_evaluate_on_tiny_set_perfect_scores():
    res = evaluate(DOCS, [{"q": "reembolso de viagem", "expected": ["c"]}])
    assert res["bm25-norm"]["recall@1"] == 1.0
    assert res["hybrid-rrf"]["mrr"] == 1.0


def test_shipped_sample_numbers_are_stable():
    docs = {d["id"]: d["text"] for d in load_jsonl(ROOT / "data" / "corpus.jsonl")}
    golden = load_jsonl(ROOT / "data" / "golden.jsonl")
    res = evaluate(docs, golden)
    assert len(docs) == 24 and len(golden) == 24
    assert round(res["bm25-raw"]["recall@3"], 2) == 0.62
    assert round(res["bm25-norm"]["recall@3"], 2) == 0.79
    assert round(res["hybrid-rrf"]["recall@3"], 2) == 0.88
    assert round(res["hybrid-rrf-keep-zeros"]["recall@3"], 2) == 0.79
    # normalization must help plain BM25 on this sample
    assert res["bm25-norm"]["recall@3"] > res["bm25-raw"]["recall@3"]


def test_cli_writes_json_and_returns_zero(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["--json", str(out), "--no-misses"]) == 0
    assert "hybrid-rrf" in capsys.readouterr().out
    assert "bm25-norm" in json.loads(out.read_text(encoding="utf-8"))


def test_cli_missing_file_returns_error(capsys):
    assert main(["--corpus", "/nonexistent/x.jsonl"]) == 2
    assert "error" in capsys.readouterr().err

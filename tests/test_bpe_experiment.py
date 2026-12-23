"""Tests for the two BPE trainers' agreement, the on_merge hook, and the bpe_train experiment script."""

import csv
import pickle

import pytest

from language_model.experiments import bpe_train
from language_model.tokenizer import build_pretoken_counts, train_fast, train_slow

from .common import FIXTURES_PATH

CORPUS = FIXTURES_PATH / "corpus.en"
SPECIAL_TOKENS = ["<|endoftext|>"]
TRAINERS = {"slow": train_slow, "fast": train_fast}


@pytest.fixture(scope="module")
def pretoken_counts():
    """Pre-token counts for the small English corpus, shared by the trainer tests."""
    return build_pretoken_counts(str(CORPUS), SPECIAL_TOKENS, num_processes=2)


def test_slow_and_fast_learn_the_same_tokenizer(pretoken_counts):
    """Both trainers produce identical vocab and merges from the same pre-token counts."""
    slow_vocab, slow_merges = train_slow(dict(pretoken_counts), 500, SPECIAL_TOKENS)
    fast_vocab, fast_merges = train_fast(dict(pretoken_counts), 500, SPECIAL_TOKENS)
    assert slow_merges == fast_merges
    assert slow_vocab == fast_vocab


@pytest.mark.parametrize("impl", sorted(TRAINERS))
def test_on_merge_is_called_once_per_merge(pretoken_counts, impl):
    """on_merge receives 1, 2, ..., N, one call per merge."""
    calls = []
    _, merges = TRAINERS[impl](dict(pretoken_counts), 300, SPECIAL_TOKENS, on_merge=calls.append)
    assert calls == list(range(1, len(merges) + 1))


def test_slow_stops_when_nothing_is_left_to_merge():
    """train_slow stops cleanly, like train_fast, when every pre-token is a single symbol."""
    counts = {(104, 105): 3}  # one pre-token, "hi": only one merge is possible
    vocab, merges = train_slow(counts, 1000, SPECIAL_TOKENS)
    assert merges == [(b"h", b"i")]
    assert len(vocab) == 256 + len(SPECIAL_TOKENS) + 1


def read_csv(path):
    """Read a CSV file into a list of dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Run the experiment script once per trainer on the small corpus."""
    results = {}
    for impl in sorted(TRAINERS):
        out = tmp_path_factory.mktemp(impl)
        bpe_train.main([
            "--impl", impl, "--data", str(CORPUS), "--vocab-size", "300", "--out", str(out),
            "--processes", "2", "--curve-every", "10", "--progress-every", "0",
        ])
        results[impl] = out
    return results


def test_script_writes_summary_curve_and_tokenizer(runs):
    """Each run writes a one-row summary, a merge-time curve and the pickled tokenizer."""
    out = runs["fast"]
    (summary,) = read_csv(out / "summary.csv")
    assert summary["impl"] == "fast"
    assert summary["dataset"] == "corpus"
    assert int(summary["merges"]) == 300 - 256 - len(SPECIAL_TOKENS)
    assert float(summary["pretokenize_s"]) > 0 and float(summary["train_s"]) > 0
    assert float(summary["peak_pretokenize_mb"]) > 0 and float(summary["peak_train_mb"]) > 0
    assert int(summary["unique_pretokens"]) > 0

    curve = read_csv(out / "merge_times_fast.csv")
    assert [int(row["merges"]) for row in curve] == [10, 20, 30, 40, 43]  # every 10, plus the last merge
    elapsed = [float(row["elapsed_s"]) for row in curve]
    assert elapsed == sorted(elapsed)

    with open(out / "merges.pkl", "rb") as f:
        merges = pickle.load(f)
    assert len(merges) == int(summary["merges"])
    assert bpe_train.merges_digest(merges) == summary["merges_sha256"]


def test_script_hash_matches_between_trainers(runs):
    """The merges hash in the summaries is equal for the slow and fast trainers."""
    hashes = {impl: read_csv(out / "summary.csv")[0]["merges_sha256"] for impl, out in runs.items()}
    assert hashes["slow"] == hashes["fast"]


def test_script_rejects_a_vocab_too_small_to_merge(tmp_path):
    """A vocab size with no room for merges is a usage error, not a silent no-op."""
    with pytest.raises(SystemExit):
        bpe_train.main(["--impl", "fast", "--data", str(CORPUS), "--vocab-size", "257", "--out", str(tmp_path)])


def test_longest_learned_token_skips_special_tokens(runs):
    """The longest token in the summary is a learned one, not <|endoftext|>."""
    (summary,) = read_csv(runs["fast"] / "summary.csv")
    assert "endoftext" not in summary["longest_token"]


def test_longest_learned_token_is_reported_as_a_bytes_literal():
    """Odd bytes survive the round trip through the summary CSV."""
    merges = [(b"a", b"b"), (b"\xff\xfe", b" long"), (b"ab", b"c")]
    assert bpe_train.longest_learned_token(merges) == ("b'\\xff\\xfe long'", 7)

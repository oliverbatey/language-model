"""Tests for the two BPE trainers' agreement, the on_merge hook, and the bpe_train experiment script."""

import csv
import pickle

import pytest

from language_model.experiments import bpe_train
from language_model.tokenizer import (
    BaseTokenNode,
    HeapStats,
    SlottedTokenNode,
    TokenNode,
    build_pretoken_counts,
    train_fast,
    train_slow,
)

from .common import FIXTURES_PATH

CORPUS = FIXTURES_PATH / "corpus.en"
TINYSTORIES_SAMPLE = FIXTURES_PATH / "tinystories_sample_5M.txt"
SPECIAL_TOKENS = ["<|endoftext|>"]
TRAINERS = {"slow": train_slow, "fast": train_fast}
FAST_OPTIONS = [
    {"slotted_nodes": slots, "dedupe_heap_pushes": dedupe} for slots in (False, True) for dedupe in (False, True)
]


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


@pytest.mark.parametrize("options", FAST_OPTIONS, ids=lambda o: f"slots={o['slotted_nodes']},dedupe={o['dedupe_heap_pushes']}")
def test_fast_memory_options_learn_the_same_tokenizer_as_slow(pretoken_counts, options):
    """Every combination of the memory options gives exactly train_slow's merges."""
    _, slow_merges = train_slow(dict(pretoken_counts), 500, SPECIAL_TOKENS)
    _, fast_merges = train_fast(dict(pretoken_counts), 500, SPECIAL_TOKENS, **options)
    assert fast_merges == slow_merges


def test_fast_memory_options_agree_on_a_larger_corpus():
    """On 5 MB of TinyStories, all four fast variants learn the same 743 merges."""
    counts = build_pretoken_counts(str(TINYSTORIES_SAMPLE), SPECIAL_TOKENS, num_processes=2)
    results = [train_fast(dict(counts), 1000, SPECIAL_TOKENS, **options)[1] for options in FAST_OPTIONS]
    assert len(results[0]) == 1000 - 256 - len(SPECIAL_TOKENS)
    assert all(merges == results[0] for merges in results[1:])


def test_slotted_nodes_have_no_instance_dict():
    """SlottedTokenNode stores attributes in slots; TokenNode keeps the per-instance __dict__."""
    slotted, plain = SlottedTokenNode(symbol_id=1, seq_id=2), TokenNode(symbol_id=1, seq_id=2)
    assert isinstance(slotted, BaseTokenNode) and isinstance(plain, BaseTokenNode)
    assert not hasattr(slotted, "__dict__") and hasattr(plain, "__dict__")
    assert (slotted.symbol_id, slotted.seq_id, slotted.next, slotted.prev, slotted.alive) == (1, 2, None, None, True)
    with pytest.raises(AttributeError):
        slotted.colour = "red"


def train_with_heap_stats(pretoken_counts, dedupe):
    """Train the fast trainer to a 500 vocab while recording heap stats."""
    stats = HeapStats()
    _, merges = train_fast(dict(pretoken_counts), 500, SPECIAL_TOKENS, dedupe_heap_pushes=dedupe, heap_stats=stats)
    return stats, merges


def test_heap_stats_record_every_merge_without_changing_the_merges(pretoken_counts):
    """Counting is passive: the merges are unchanged, with one row per merge."""
    _, baseline = train_fast(dict(pretoken_counts), 500, SPECIAL_TOKENS)
    stats, merges = train_with_heap_stats(pretoken_counts, dedupe=False)
    assert merges == baseline
    assert [row["merges"] for row in stats.rows] == list(range(1, len(merges) + 1))


def test_heap_stats_counts_are_consistent(pretoken_counts):
    """Dedupe only defers pushes: the same changes happen, but fewer entries reach the heap."""
    plain, _ = train_with_heap_stats(pretoken_counts, dedupe=False)
    deduped, _ = train_with_heap_stats(pretoken_counts, dedupe=True)
    for p, d in zip(plain.rows, deduped.rows, strict=True):
        assert (p["changes"], p["unique_pairs"]) == (d["changes"], d["unique_pairs"])
        assert d["unique_pairs"] <= d["changes"]
        assert p["pushes"] <= p["changes"] and d["pushes"] <= d["unique_pairs"]
        assert p["pops"] >= 1 and d["pops"] >= 1  # at least the pair that gets merged
    assert plain.totals()["heap_pushes"] > deduped.totals()["heap_pushes"]
    assert plain.totals()["heap_pops"] > deduped.totals()["heap_pops"]


def test_heap_stats_totals_add_up_and_need_merges():
    """totals() sums the rows and takes the largest heap; with no merges it refuses."""
    stats = HeapStats()
    with pytest.raises(ValueError):
        stats.totals()
    stats.end_merge(pops=2, pushes=5, heap_size=10)
    stats.end_merge(pops=1, pushes=3, heap_size=8)
    assert stats.totals() == {"heap_changes": 0, "heap_unique_pairs": 0, "heap_pushes": 8,
                              "heap_pops": 3, "heap_peak_size": 10}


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
    """Run the experiment script on the small corpus: slow, fast, and fast with both memory options."""
    variants = {"slow": ["--impl", "slow"], "fast": ["--impl", "fast"],
                "fast-slots-dedupe": ["--impl", "fast", "--slots", "--dedupe-heap"]}
    results = {}
    for variant, flags in variants.items():
        out = tmp_path_factory.mktemp(variant)
        bpe_train.main([
            *flags, "--data", str(CORPUS), "--vocab-size", "300", "--out", str(out),
            "--processes", "2", "--curve-every", "10", "--progress-every", "0",
        ])
        results[variant] = out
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
    """The merges hash in the summaries is equal for every variant."""
    hashes = {variant: read_csv(out / "summary.csv")[0]["merges_sha256"] for variant, out in runs.items()}
    assert len(set(hashes.values())) == 1, hashes


def test_script_names_variants_in_summary_and_curve_file(runs):
    """The memory options show up in the summary columns and the curve's file name."""
    out = runs["fast-slots-dedupe"]
    (summary,) = read_csv(out / "summary.csv")
    assert (summary["variant"], summary["slots"], summary["dedupe_heap"]) == ("fast-slots-dedupe", "1", "1")
    assert (out / "merge_times_fast-slots-dedupe.csv").is_file()
    (baseline,) = read_csv(runs["fast"] / "summary.csv")
    assert (baseline["variant"], baseline["slots"], baseline["dedupe_heap"]) == ("fast", "0", "0")


@pytest.mark.parametrize("flag", ["--slots", "--dedupe-heap", "--heap-stats"])
def test_script_rejects_memory_options_for_the_slow_trainer(tmp_path, flag):
    """The memory options belong to the fast trainer; asking for them with slow is a usage error."""
    with pytest.raises(SystemExit):
        bpe_train.main(["--impl", "slow", flag, "--data", str(CORPUS), "--vocab-size", "300", "--out", str(tmp_path)])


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


def test_script_writes_heap_stats(tmp_path):
    """--heap-stats adds totals to the summary and writes one row per merge, with n/u."""
    bpe_train.main([
        "--impl", "fast", "--heap-stats", "--data", str(CORPUS), "--vocab-size", "300", "--out", str(tmp_path),
        "--processes", "2", "--progress-every", "0",
    ])
    (summary,) = read_csv(tmp_path / "summary.csv")
    assert summary["heap_stats"] == "1"
    assert int(summary["heap_changes"]) >= int(summary["heap_unique_pairs"]) > 0
    rows = read_csv(tmp_path / "heap_stats_fast.csv")
    assert len(rows) == int(summary["merges"])
    assert all(float(row["changes_per_pair"]) >= 1 for row in rows if row["changes_per_pair"])

"""Time and measure one BPE training run for the tokenizer experiments.

One run is one trainer (slow or fast), one corpus and one vocab size, in this process,
so that peak-memory numbers never carry over from another run. It writes into --out:

    summary.csv              one row: what ran, corpus stats, stage timings, peak memory,
                             longest token and a hash of the merges
    merge_times_<variant>.csv  (merges, elapsed_s, rss_mb) every --curve-every merges
    heap_stats_<variant>.csv   with --heap-stats: the heap work in every merge (see below)
    vocab.pkl, merges.pkl    the trained tokenizer

Example, recorded into the lab notebook:

    caffeinate -i lablog run bpe-tinystories --label fast \\
        --csv runs/ts-fast/summary.csv --file runs/ts-fast/merge_times_fast.csv \\
        -- uv run python -m language_model.experiments.bpe_train --impl fast \\
           --vocab-size 10000 --data data/TinyStoriesV2-GPT4-train.txt --out runs/ts-fast

The fast trainer has two memory options for ablations, --slots and --dedupe-heap. The
variant name (fast, fast-slots, fast-dedupe, fast-slots-dedupe) is in the summary and in
the curve's file name, so use it as the lablog label too.

--heap-stats (fast trainer only) counts, for every merge, the pair-count changes (n), the
unique pairs changed (u), heap pushes and pops, and the heap's size, and adds the totals to
the summary. Counting slows training down, so record these runs under their own lablog
label (e.g. fast-heapstats) and keep them out of timing comparisons.

BPE merges are greedy and deterministic, so the first N merges are the same at any vocab
size: to time only the start of a long run, use --vocab-size 256 + specials + N.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import psutil

from language_model.tokenizer import HeapStats, build_pretoken_counts, train_fast, train_slow

TRAINERS: dict[str, Callable] = {"slow": train_slow, "fast": train_fast}
MB = 2**20


class PeakMemory:
    """Samples the RSS of this process plus all its child processes on a background thread.

    ru_maxrss only reports the largest single process, which undercounts a pool of
    pre-tokenization workers running at once; this sums them. Use as a context manager
    and call stage_peak_mb() at each stage boundary.
    """

    def __init__(self, interval_s: float = 0.1):
        """Set up the sampler; sampling starts when the context manager is entered."""
        self.interval_s = interval_s
        self.process = psutil.Process()
        self._peak = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="peak-memory", daemon=True)

    def __enter__(self) -> PeakMemory:
        """Start sampling."""
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        """Stop sampling and wait for the thread to finish."""
        self._stop.set()
        self._thread.join()

    def total_rss(self) -> int:
        """Return the summed RSS of this process and its live children, in bytes."""
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue  # a worker exited between listing and reading it
        return total

    def _run(self) -> None:
        """Sample until stopped, keeping the largest total seen."""
        while not self._stop.is_set():
            self._record(self.total_rss())
            self._stop.wait(self.interval_s)

    def _record(self, rss: int) -> None:
        """Update the running peak with one sample."""
        with self._lock:
            self._peak = max(self._peak, rss)

    def stage_peak_mb(self) -> float:
        """Return the peak (in MB) since the last call, then start a new stage from the current RSS."""
        current = self.total_rss()
        with self._lock:
            peak = max(self._peak, current)
            self._peak = current
        return round(peak / MB, 1)


class MergeClock:
    """An on_merge callback that records elapsed time and RSS every `every` merges."""

    def __init__(self, every: int, progress_every: int, total_merges: int):
        """Start the clock now; rows are (merges, elapsed_s, rss_mb)."""
        self.every = every
        self.progress_every = progress_every
        self.total_merges = total_merges
        self.process = psutil.Process()
        self.start = time.perf_counter()
        self.rows: list[dict] = []

    def __call__(self, merges: int) -> None:
        """Record a row on every `every`th merge and print progress now and then."""
        if merges % self.every == 0:
            self._record(merges)
        if self.progress_every and merges % self.progress_every == 0:
            elapsed = time.perf_counter() - self.start
            print(f"  {merges:,} / {self.total_merges:,} merges, {elapsed:,.1f}s", flush=True)

    def finish(self, merges: int) -> None:
        """Record the final point if the last merge wasn't on a checkpoint."""
        if not self.rows or self.rows[-1]["merges"] != merges:
            self._record(merges)

    def _record(self, merges: int) -> None:
        """Append one (merges, elapsed_s, rss_mb) row."""
        self.rows.append({
            "merges": merges,
            "elapsed_s": round(time.perf_counter() - self.start, 4),
            "rss_mb": round(self.process.memory_info().rss / MB, 1),
        })


def corpus_stats(pretoken_counts: dict[tuple[int, ...], int]) -> dict:
    """Size of the pre-token table, which is what the merge loop's cost depends on."""
    return {
        "unique_pretokens": len(pretoken_counts),
        "total_pretokens": sum(pretoken_counts.values()),
        "symbols_in_unique": sum(len(pretoken) for pretoken in pretoken_counts),
    }


def longest_learned_token(merges: list[tuple[bytes, bytes]]) -> tuple[str, int]:
    """Return the longest token created by a merge, and its length in bytes.

    Special tokens are added by hand, not learned, so they are left out. The token is
    returned as a Python bytes literal, so odd bytes survive the trip through a CSV.
    """
    if not merges:
        raise ValueError("No merges, so no learned tokens")
    token = max((left + right for left, right in merges), key=len)
    return repr(token), len(token)


def merges_digest(merges: list[tuple[bytes, bytes]]) -> str:
    """A short hash of the merge list; equal hashes mean two runs learned the same tokenizer."""
    digest = hashlib.sha256()
    for left, right in merges:
        digest.update(len(left).to_bytes(4, "big") + left + len(right).to_bytes(4, "big") + right)
    return digest.hexdigest()[:16]


def variant_name(args: argparse.Namespace) -> str:
    """The trainer plus its options, e.g. "fast-slots-dedupe"; used as the run's label and file suffix."""
    parts = [args.impl]
    if args.slots:
        parts.append("slots")
    if args.dedupe_heap:
        parts.append("dedupe")
    return "-".join(parts)


def trainer_options(args: argparse.Namespace, heap_stats: HeapStats | None = None) -> dict:
    """Keyword arguments for the chosen trainer: the memory options and heap stats are fast-only."""
    if args.impl == "fast":
        return {"slotted_nodes": args.slots, "dedupe_heap_pushes": args.dedupe_heap, "heap_stats": heap_stats}
    return {}


def heap_stats_rows(heap_stats: HeapStats) -> list[dict]:
    """The per-merge heap counts, plus changes per unique changed pair (n/u) for plotting."""
    return [
        {**row, "changes_per_pair": round(row["changes"] / row["unique_pairs"], 3) if row["unique_pairs"] else ""}
        for row in heap_stats.rows
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows (dicts with the same keys) to a CSV file with a header."""
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_tokenizer(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], out_dir: Path) -> None:
    """Pickle the vocab and merges for later experiments (e.g. encoding in part 3)."""
    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out_dir / "merges.pkl", "wb") as f:
        pickle.dump(merges, f, protocol=pickle.HIGHEST_PROTOCOL)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line."""
    parser = argparse.ArgumentParser(description="Time and measure one BPE training run.")
    parser.add_argument("--impl", required=True, choices=sorted(TRAINERS), help="which trainer to run")
    parser.add_argument("--data", required=True, type=Path, help="training text file")
    parser.add_argument("--vocab-size", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path, help="folder for summary.csv, the curve and pickles")
    parser.add_argument("--name", help="dataset name for the summary (default: the file name without suffix)")
    parser.add_argument("--processes", type=int, default=os.cpu_count(), help="pre-tokenization workers (default: all cores)")
    parser.add_argument("--special-token", action="append", dest="special_tokens", metavar="TOKEN",
                        help="special token; repeatable (default: <|endoftext|>)")
    parser.add_argument("--slots", action="store_true", help="fast trainer: build nodes with __slots__")
    parser.add_argument("--dedupe-heap", action="store_true",
                        help="fast trainer: push each changed pair onto the heap once per merge")
    parser.add_argument("--heap-stats", action="store_true",
                        help="fast trainer: count heap work per merge (slower; don't time these runs)")
    parser.add_argument("--curve-every", type=int, default=100, help="record time and memory every N merges")
    parser.add_argument("--progress-every", type=int, default=1000, help="print progress every N merges (0: never)")
    args = parser.parse_args(argv)

    args.special_tokens = args.special_tokens or ["<|endoftext|>"]
    if not args.data.is_file():
        parser.error(f"--data {args.data} doesn't exist")
    minimum = 256 + len(args.special_tokens) + 1
    if args.vocab_size < minimum:
        parser.error(f"--vocab-size must be at least {minimum} (256 bytes + special tokens + one merge)")
    if args.impl != "fast" and (args.slots or args.dedupe_heap or args.heap_stats):
        parser.error("--slots, --dedupe-heap and --heap-stats only apply to --impl fast")
    if args.processes < 1 or args.curve_every < 1 or args.progress_every < 0:
        parser.error("--processes and --curve-every must be at least 1, --progress-every at least 0")
    return args


def run(args: argparse.Namespace) -> dict:
    """Pre-tokenize, train, measure and save; return the summary row."""
    args.out.mkdir(parents=True, exist_ok=True)
    trainer = TRAINERS[args.impl]
    variant = variant_name(args)
    target_merges = args.vocab_size - 256 - len(args.special_tokens)
    heap_stats = HeapStats() if args.heap_stats else None

    with PeakMemory() as memory:
        rss_start_mb = round(memory.total_rss() / MB, 1)

        print(f"Pre-tokenizing {args.data.name} with {args.processes} processes", flush=True)
        start = time.perf_counter()
        pretoken_counts = build_pretoken_counts(str(args.data), args.special_tokens, num_processes=args.processes)
        pretokenize_s = time.perf_counter() - start
        peak_pretokenize_mb = memory.stage_peak_mb()
        stats = corpus_stats(pretoken_counts)
        print(f"  {pretokenize_s:,.1f}s, {stats['unique_pretokens']:,} unique pre-tokens", flush=True)

        print(f"Training {variant} to vocab size {args.vocab_size:,} ({target_merges:,} merges)", flush=True)
        clock = MergeClock(args.curve_every, args.progress_every, target_merges)
        start = time.perf_counter()
        vocab, merges = trainer(
            pretoken_counts, args.vocab_size, args.special_tokens, on_merge=clock, **trainer_options(args, heap_stats)
        )
        train_s = time.perf_counter() - start
        clock.finish(len(merges))
        peak_train_mb = memory.stage_peak_mb()
        print(f"  {train_s:,.1f}s, {len(merges):,} merges", flush=True)

    token, token_bytes = longest_learned_token(merges)
    summary = {
        "variant": variant,
        "impl": args.impl,
        "slots": int(args.slots),
        "dedupe_heap": int(args.dedupe_heap),
        "heap_stats": int(args.heap_stats),
        "dataset": args.name or args.data.stem,
        "data_bytes": args.data.stat().st_size,
        "vocab_size": args.vocab_size,
        "merges": len(merges),
        "processes": args.processes,
        **stats,
        "pretokenize_s": round(pretokenize_s, 3),
        "train_s": round(train_s, 3),
        "rss_start_mb": rss_start_mb,
        "peak_pretokenize_mb": peak_pretokenize_mb,
        "peak_train_mb": peak_train_mb,
        "longest_token": token,
        "longest_token_bytes": token_bytes,
        "merges_sha256": merges_digest(merges),
    }
    written = ["summary.csv", f"merge_times_{variant}.csv"]
    if heap_stats is not None:
        totals = heap_stats.totals()
        summary.update(totals)
        write_csv(args.out / f"heap_stats_{variant}.csv", heap_stats_rows(heap_stats))
        written.append(f"heap_stats_{variant}.csv")
        ratio = totals["heap_changes"] / totals["heap_unique_pairs"]
        print(f"Heap: {totals['heap_changes']:,} changes over {totals['heap_unique_pairs']:,} unique pairs "
              f"(n/u {ratio:.1f}), {totals['heap_pushes']:,} pushes, {totals['heap_pops']:,} pops", flush=True)
    write_csv(args.out / "summary.csv", [summary])
    write_csv(args.out / f"merge_times_{variant}.csv", clock.rows)
    save_tokenizer(vocab, merges, args.out)
    print(f"Longest token ({token_bytes} bytes): {token}", flush=True)
    print(f"Wrote {args.out}/{', '.join(written)}, vocab.pkl, merges.pkl", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])

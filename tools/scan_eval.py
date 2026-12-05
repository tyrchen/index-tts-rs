# /// script
# requires-python = ">=3.12"
# dependencies = ["rapidfuzz"]
# ///
"""Evaluation of `itts scan` on a long recording (clade:RFC-51 P1).

  cer   SCAN BASELINE REFERENCE   character error rate of the scan and of a segmented baseline
                                  (`asr_bench --segments SCAN`: the same segments, another
                                  recognizer) against the reference, per chapter, and their
                                  disagreement with each other
  time  AUDIO --runs N            wall-clock seconds of N `itts scan` runs, each with the Apple GPU
                                  utilization seen just before it (other work on the GPU slows a scan)

REFERENCE is a JSONL of chapters {title, durationSecs, intro?, text, outro?} in recording order;
segments are assigned to the chapter holding their midpoint. Text is compared after NFKC, lower
case, and dropping everything but letters and digits.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import unicodedata

from rapidfuzz.distance import Levenshtein

# Variant characters of the reference text that the recognizers write in their common form.
VARIANTS = str.maketrans({"偸": "偷", "儍": "傻"})


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(VARIANTS).lower()
    return "".join(c for c in text if c.isalnum())


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_chapter(segments: list[dict], chapters: list[dict]) -> list[str]:
    bounds, at = [], 0.0
    for chapter in chapters:
        bounds.append((at, at + chapter["durationSecs"]))
        at += chapter["durationSecs"]
    out = [""] * len(chapters)
    for seg in segments:
        mid = (seg["start"] + seg["end"]) / 2
        for i, (a, b) in enumerate(bounds):
            if a <= mid < b:
                out[i] += seg["text"]
    return out


def cmd_cer(args: argparse.Namespace) -> None:
    scan = [e for e in read_jsonl(args.scan) if e.get("type") == "segment"]
    baseline = read_jsonl(args.baseline)
    chapters = read_jsonl(args.reference)
    runs = {"scan": by_chapter(scan, chapters), "baseline": by_chapter(baseline, chapters)}
    rows, totals = [], {name: [0, 0] for name in runs}
    for i, chapter in enumerate(chapters):
        ref = norm(chapter.get("intro", "") + chapter["text"] + chapter.get("outro", ""))
        row = {"chapter": chapter.get("title", str(i)), "refChars": len(ref)}
        for name, texts in runs.items():
            dist = Levenshtein.distance(norm(texts[i]), ref)
            row[name] = round(dist / max(1, len(ref)), 4)
            totals[name][0] += dist
            totals[name][1] += len(ref)
        rows.append(row)
    scan_all, base_all = norm("".join(runs["scan"])), norm("".join(runs["baseline"]))
    report = {
        "chapters": rows,
        "cer": {name: round(d / max(1, n), 4) for name, (d, n) in totals.items()},
        "scanVsBaseline": round(Levenshtein.distance(scan_all, base_all) / max(1, len(base_all)), 4),
        "segments": len(scan),
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))


def gpu_utilization() -> int | None:
    out = subprocess.run(
        ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True
    ).stdout
    found = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(found.group(1)) if found else None


def cmd_time(args: argparse.Namespace) -> None:
    runs = []
    for _ in range(args.runs):
        busy = gpu_utilization()
        started = time.monotonic()
        out = subprocess.run(
            [args.bin, "scan", args.audio, "--lang", args.lang, "--output", "jsonl"],
            capture_output=True, text=True, check=True,
        ).stdout
        wall = time.monotonic() - started
        done = [json.loads(line) for line in out.splitlines() if line.startswith("{")][-1]
        runs.append({"gpuBusyBefore": busy, "wallSecs": round(wall, 2), "timings": done["timings"]})
    walls = sorted(r["wallSecs"] for r in runs)
    # gpu-slot (when the Makefile found it) says whether these scans had the GPU to themselves.
    lease = os.environ.get("GPU_SLOT_LEASE")
    print(json.dumps({"gpuLease": lease, "runs": runs, "minSecs": walls[0], "medianSecs": walls[len(walls) // 2]}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cer")
    p.add_argument("scan")
    p.add_argument("baseline")
    p.add_argument("reference")
    p.set_defaults(func=cmd_cer)
    p = sub.add_parser("time")
    p.add_argument("audio")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--lang", default="zh")
    p.add_argument("--bin", default="itts")
    p.set_defaults(func=cmd_time)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

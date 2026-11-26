#!/usr/bin/env python3
"""Write benchmark-style prompt files for capture_vectors (#104).

Takes the first public HellaSwag, ARC-Easy and IFEval item from the course harness and renders each the way
llama-server renders the harness's request through accel-lm's plain chat template: the user message, a
newline, then the assistant prefill "Answer:" for the multiple-choice items (bench/backend.py
score_choices), or nothing for IFEval (generation starts after the newline). BOS is added by the tool.

    make_prompts.py HARNESS_DIR OUT_DIR
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("make_prompts")

LETTERS = "ABCD"


def mc_user(context: str, choices: list[str]) -> str:
    labelled = "\n".join(f"{LETTERS[i]}. {c.strip()}" for i, c in enumerate(choices))
    return f"{context.strip()}\n\n{labelled}\n\nAnswer with a single letter."


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) != 3:
        log.info(__doc__)
        return 2
    data, out = Path(sys.argv[1]) / "data" / "public", Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    hs = json.loads((data / "hellaswag.jsonl").read_text().splitlines()[0])
    arc = json.loads((data / "arc_easy.jsonl").read_text().splitlines()[0])
    ife = json.loads((data / "ifeval.json").read_text())[0]
    arc_q = arc["question"]
    arc_choices = arc["choices"]["text"] if isinstance(arc["choices"], dict) else [c["text"] for c in arc["choices"]]
    prompts = {
        "hellaswag": mc_user(hs["ctx"], hs["endings"]) + "\nAnswer:",
        "arc_easy": mc_user(arc_q, arc_choices) + "\nAnswer:",
        "ifeval": ife["prompt"] + "\n",
    }
    for name, text in prompts.items():
        (out / f"{name}.txt").write_text(text)
        log.info(f"{name}: {len(text)} characters -> {out / (name + '.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

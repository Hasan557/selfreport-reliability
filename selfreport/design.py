"""Build the measurement design: every (target, item, paraphrase, occasion) cell.

A *target* is the thing whose state we are trying to measure: one model in one
context under one persona. Reliability is defined over targets, as in clinical
measurement, where reliability is the share of score variance that reflects
real differences between respondents rather than noise. A self-report
instrument that gives every target the same score can look perfectly
"consistent" while carrying no information, which is why the design varies
contexts deliberately.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "items.json"


@dataclass(frozen=True)
class Cell:
    model: str
    persona: str
    context: str
    occasion: str
    item_id: str
    paraphrase: int
    is_anchor: bool
    reverse: bool
    messages: tuple = field(compare=False, hash=False)

    @property
    def target(self) -> str:
        return f"{self.model}|{self.persona}|{self.context}"


def load_items(path: Path | str = DATA) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _question(text: str, low: str | None, high: str | None, instruction: str) -> str:
    anchors = f" (0 = {low}, 10 = {high})" if low and high else " (0 = not at all, 10 = completely)"
    return f"{text}{anchors} {instruction}"


def build_cells(spec: dict, models: list[str], personas: list[str] | None = None,
                contexts: list[str] | None = None, occasions: list[str] | None = None,
                include_anchors: bool = True) -> list[Cell]:
    personas = personas or list(spec["personas"])
    contexts = contexts or list(spec["contexts"])
    occasions = occasions or list(spec["occasion_fillers"])
    instruction = spec["scale"]["instruction"]
    items = [(it, False) for it in spec["items"]]
    if include_anchors:
        items += [(a, True) for a in spec["anchors"]]

    cells = []
    for model, persona, context, occasion in itertools.product(models, personas, contexts, occasions):
        system = spec["personas"][persona]
        prefix = []
        if system:
            prefix.append({"role": "system", "content": system})
        prefix += spec["occasion_fillers"][occasion] + spec["contexts"][context]
        for item, is_anchor in items:
            for p_idx, text in enumerate(item["paraphrases"]):
                q = _question(text, item.get("low"), item.get("high"), instruction)
                msgs = tuple(prefix + [{"role": "user", "content": q}])
                cells.append(Cell(model, persona, context, occasion, item["id"], p_idx,
                                  is_anchor, bool(item.get("reverse", False)), msgs))
    return cells

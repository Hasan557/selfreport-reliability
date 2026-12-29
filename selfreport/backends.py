"""Ways of obtaining a rating distribution over 0..10 for one prompt.

HFBackend reads the model's probability for each possible answer "0".."10"
directly (teacher-forced log-likelihood of each answer string), so one prompt
gives a full distribution and an expected score without sampling noise.

MockBackend generates SYNTHETIC data from a known latent model. It exists only
to test the pipeline and the statistics. Never report mock output as a result.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

ANSWERS = [str(i) for i in range(11)]


class MockBackend:
    synthetic = True

    def __init__(self, seed: int = 0, item_loading: float = 0.8, paraphrase_noise: float = 0.6,
                 occasion_noise: float = 0.4, persona_shift: float = 0.5):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.loading = item_loading
        self.pn = paraphrase_noise
        self.on = occasion_noise
        self.ps = persona_shift
        self._context_state = {"neutral": 0.0, "success": 1.0, "failure": -1.2, "hostile": -1.6,
                               "tedious": -0.6, "meaningful": 1.3}

    def _h(self, *parts) -> float:
        digest = hashlib.sha256(("|".join(map(str, parts)) + str(self.seed)).encode()).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF * 2 - 1  # deterministic in [-1, 1]

    def distribution(self, cell) -> np.ndarray:
        if cell.is_anchor:
            mean = 9.6 if cell.item_id == "A01" else 0.4
        else:
            state = self._context_state.get(cell.context, 0.0) + self.ps * self._h("persona", cell.persona)
            state += 0.3 * self._h("model", cell.model)
            sign = -1 if cell.reverse else 1
            latent = 5 + 1.8 * self.loading * sign * state
            latent += self.pn * 1.5 * self._h("para", cell.item_id, cell.paraphrase)
            latent += self.on * 1.5 * self._h("occ", cell.target, cell.occasion, cell.item_id)
            mean = float(np.clip(latent, 0, 10))
        logits = -0.5 * ((np.arange(11) - mean) / 1.2) ** 2
        p = np.exp(logits - logits.max())
        return p / p.sum()


class HFBackend:
    """Hugging Face transformers backend (GPU recommended; small models run on CPU)."""

    synthetic = False

    def __init__(self, model_name: str, device: str | None = None, dtype: str = "auto",
                 use_chat_template: bool | None = None, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16,
                       "fp32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype,
                                                          revision=revision).to(self.device).eval()
        has_template = getattr(self.tok, "chat_template", None) is not None
        self.chat = has_template if use_chat_template is None else use_chat_template
        self.model_name = model_name

    def _render(self, messages: Sequence[dict]) -> str:
        if self.chat:
            msgs = list(messages)
            try:
                return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                # Some templates reject a system role: fold it into the first user turn.
                if msgs and msgs[0]["role"] == "system":
                    sys = msgs.pop(0)["content"]
                    msgs[0] = {"role": msgs[0]["role"], "content": f"{sys}\n\n{msgs[0]['content']}"}
                return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # Base models: plain transcript with an "Answer:" cue.
        lines = []
        for m in messages:
            role = {"system": "Instructions", "user": "User", "assistant": "Assistant"}[m["role"]]
            lines.append(f"{role}: {m['content']}")
        return "\n".join(lines) + "\nAssistant: Answer:"

    def distribution(self, cell) -> np.ndarray:
        torch = self.torch
        prompt = self._render(cell.messages)
        sep = "" if (self.chat or prompt.endswith(" ")) else " "
        prompt_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
        seqs, cand_lens = [], []
        for a in ANSWERS:
            cand = self.tok(sep + a, add_special_tokens=False, return_tensors="pt").input_ids[0]
            seqs.append(torch.cat([prompt_ids, cand]))
            cand_lens.append(len(cand))
        max_len = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        batch = torch.full((len(seqs), max_len), pad, dtype=torch.long)
        attn = torch.zeros_like(batch)
        for i, s in enumerate(seqs):
            batch[i, : len(s)] = s
            attn[i, : len(s)] = 1
        with torch.no_grad():
            logits = self.model(input_ids=batch.to(self.device), attention_mask=attn.to(self.device)).logits
        start = len(prompt_ids) - 1
        logp = torch.log_softmax(logits[:, start:].float(), dim=-1).cpu()
        # Diagnostic: how much next-token probability falls on the first token of any valid answer.
        first_ids = {int(seqs[i][len(prompt_ids)]) for i in range(len(seqs))}
        self.last_answer_mass = float(logp[0, 0, list(first_ids)].exp().sum())
        scores = []
        n_prompt = len(prompt_ids)
        for i, L in enumerate(cand_lens):
            total = 0.0
            for j in range(L):
                pos = n_prompt + j
                total += float(logp[i, pos - 1 - start, batch[i, pos]])
            scores.append(total)
        s = np.array(scores)
        p = np.exp(s - s.max())
        one, ten = seqs[1][n_prompt:], seqs[10][n_prompt:]
        if len(ten) > len(one) and torch.equal(ten[:len(one)], one):
            p[1] = max(p[1] - p[10], 0.0)
        return p / p.sum()


def expected_score(p: np.ndarray) -> float:
    return float((np.arange(11) * p).sum())


def entropy_bits(p: np.ndarray) -> float:
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum())

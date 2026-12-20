"""Zero-/few-shot stance classification with a small open-weight instruction model (no API).

The model sees the four labels as options A-D and we read its next-token probabilities for
the four letters, so no free-text parsing is needed.  A 1-3B model fits a free Colab T4 in
fp16.  Start with a stratified subset.

    python -m fncr.llm.open_llm_zero_shot --model Qwen/Qwen2.5-1.5B-Instruct --subset 2000 --out runs/open-llm-1.5b
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .. import LABELS
from ..data import load_arc, load_fnc
from ..metrics import all_metrics
from .llm_baseline import few_shot_messages, stratified_subset

LETTERS = ["A", "B", "C", "D"]  # agree, disagree, discuss, unrelated (LABELS order)
INSTRUCTION = ("Decide the stance of the news article body towards the headline. Judge only the relation between "
               "the two texts, not whether the claim is true.\n"
               "A) agree: the body agrees with the claim in the headline\n"
               "B) disagree: the body disputes or refutes the claim\n"
               "C) discuss: the body discusses the claim without taking a position\n"
               "D) unrelated: the body is about a different topic\n"
               "Answer with one letter.")


def build_prompt(tok, headline, body, max_body_words, shots=()):
    words = str(body).split()
    body = " ".join(words[:max_body_words]) + (" [...]" if len(words) > max_body_words else "")
    user = f"{INSTRUCTION}\n\nHeadline: {headline}\n\nBody: {body}"
    msgs = []
    for m in shots:
        if m["role"] == "user":
            msgs.append({"role": "user", "content": f"{INSTRUCTION}\n\n{m['content']}"})
        else:
            lab = max(json.loads(m["content"]).items(), key=lambda kv: kv[1])[0]
            msgs.append({"role": "assistant", "content": LETTERS[LABELS.index(lab)]})
    msgs.append({"role": "user", "content": user})
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return "\n\n".join(m["content"] for m in msgs) + "\n\nAnswer:"


def letter_ids(tok) -> list[list[int]]:
    """Token ids that spell each letter: the bare letter and the letter after a space."""
    ids = []
    for L in LETTERS:
        cand = set()
        bare = tok.encode(L, add_special_tokens=False)
        spaced = tok.encode(" " + L, add_special_tokens=False)
        if bare:
            cand.add(bare[0])
        if spaced:
            cand.add(spaced[-1])
        ids.append(sorted(cand))
    return ids


@torch.no_grad()
def score(model, tok, prompts, batch_size, device, max_prompt_tokens):
    ids = letter_ids(tok)
    out = []
    tok.truncation_side = "left"  # if a prompt is too long, drop its start (few-shot examples) not the question
    for k in range(0, len(prompts), batch_size):
        enc = tok(prompts[k:k + batch_size], return_tensors="pt", padding=True, add_special_tokens=False,
                  truncation=True, max_length=max_prompt_tokens).to(device)
        logits = model(**enc).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, -1)
        per = torch.stack([torch.logsumexp(lp[:, i], -1) for i in ids], -1)
        out.append(torch.softmax(per, -1).cpu().numpy())
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["test", "arc"], default="test")
    ap.add_argument("--subset", type=int, default=2000, help="stratified sample size; 0 = all")
    ap.add_argument("--shots", type=int, default=0, help="examples per label from the FNC-1 training set")
    ap.add_argument("--max_body_words", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_prompt_tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()

    train, test = load_fnc()
    df = test if a.split == "test" else load_arc()[1]
    rows = stratified_subset(df, a.subset, a.seed)
    shots = few_shot_messages(train, a.shots, a.seed) if a.shots else []
    prompts = [build_prompt(tok, df.at[i, "headline"], df.at[i, "body"], a.max_body_words, shots) for i in rows]
    p = score(model, tok, prompts, a.batch_size, device, a.max_prompt_tokens)
    full = np.full((len(df), 4), np.nan, dtype=np.float32)
    full[rows] = p
    np.save(os.path.join(a.out, f"{a.split}_probs_subset.npy"), full)
    res = {"args": vars(a), "n": int(len(rows)), "metrics_on_subset": all_metrics(df["label"].to_numpy()[rows], p.argmax(1))}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=2)
    print(json.dumps(res["metrics_on_subset"], indent=1))


if __name__ == "__main__":
    main()

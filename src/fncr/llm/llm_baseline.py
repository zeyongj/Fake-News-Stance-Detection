"""Zero- / few-shot LLM baseline for FNC-1 with the Claude Message Batches API.

Not run by the authors yet: it calls a paid API.  Estimate the cost first with
``--dry_run`` and start with ``--subset 1000`` (stratified).

    pip install anthropic
    ant auth login            # or set ANTHROPIC_API_KEY
    python -m fncr.llm.llm_baseline --model MODEL_ID --split test --subset 1000 --shots 0 --out runs/llm-zs-1k --dry_run
    python -m fncr.llm.llm_baseline --model MODEL_ID --split test --subset 1000 --shots 0 --out runs/llm-zs-1k

The model returns a probability for each of the four labels (structured output), which
are saved as ``<split>_probs.npy`` so the same metrics, decision rules and the
distillation flag of ``fncr.neural.train_encoder`` (``--teacher_dir``) can use them.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from .. import LABELS
from ..data import grouped_split, load_fnc
from ..metrics import all_metrics

SYSTEM = """You label the stance of a news article body towards a news headline (Fake News Challenge, FNC-1).
Labels:
- agree: the body agrees with the claim in the headline.
- disagree: the body disputes or refutes the claim in the headline.
- discuss: the body discusses the same claim but takes no position (for example it only reports it).
- unrelated: the body is about a different topic or claim.
Judge only the relation between the two texts, not whether the claim is true.
Return a probability for every label; the four numbers should sum to 1."""

SCHEMA = {
    "type": "object",
    "properties": {l: {"type": "number"} for l in LABELS},
    "required": LABELS,
    "additionalProperties": False,
}


def user_prompt(headline, body, max_body_words=600):
    words = str(body).split()
    body = " ".join(words[:max_body_words]) + (" [...]" if len(words) > max_body_words else "")
    return f"Headline: {headline}\n\nBody:\n{body}"


def few_shot_messages(train, shots, seed):
    if shots == 0:
        return []
    rng = np.random.default_rng(seed)
    msgs = []
    for l in LABELS:
        pool = train[train["stance"] == l]
        for i in rng.choice(len(pool), shots, replace=False):
            r = pool.iloc[i]
            msgs += [{"role": "user", "content": user_prompt(r["headline"], r["body"], 250)},
                     {"role": "assistant", "content": json.dumps({k: float(k == l) for k in LABELS})}]
    return msgs


def stratified_subset(df, n, seed):
    if not n or n >= len(df):
        return df.index.to_numpy()
    frac = n / len(df)
    idx = df.groupby("stance", group_keys=False).apply(lambda g: g.sample(max(1, round(len(g) * frac)), random_state=seed))
    return np.sort(idx.index.to_numpy())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train"], default="test",
                    help="'train' labels the grouped-train split of --seed, for use as a distillation teacher")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--shots", type=int, default=0, help="examples per label taken from the training split")
    ap.add_argument("--model", required=True, help="a current Claude model ID (see the Models API)")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry_run", action="store_true", help="only estimate input tokens; no API call")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    train, test = load_fnc()
    sp = grouped_split(train, seed=a.seed)
    tr = train.iloc[sp.train_idx].reset_index(drop=True)
    df = test if a.split == "test" else tr
    rows = stratified_subset(df, a.subset, a.seed)
    shots = few_shot_messages(tr, a.shots, a.seed)

    prompts = {int(i): user_prompt(df.at[i, "headline"], df.at[i, "body"]) for i in rows}
    approx_in = sum(len((SYSTEM + p).split()) * 1.35 for p in prompts.values())
    approx_in += len(rows) * sum(len(str(m["content"]).split()) * 1.35 for m in shots)
    print(f"{len(rows)} requests, roughly {approx_in / 1e6:.2f}M input tokens before thinking and output "
          f"(word count x 1.35; check with the token counting endpoint for an exact figure)")
    if a.dry_run:
        return

    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    reqs = [Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(
        model=a.model, max_tokens=4000, system=SYSTEM,
        output_config={"effort": a.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=shots + [{"role": "user", "content": p}])) for i, p in prompts.items()]
    batch_ids = []
    for k in range(0, len(reqs), 10000):
        batch_ids.append(client.messages.batches.create(requests=reqs[k:k + 10000]).id)
    json.dump({"batch_ids": batch_ids, "args": vars(a)}, open(os.path.join(a.out, "batches.json"), "w"), indent=2)
    print("submitted", batch_ids)

    for bid in batch_ids:
        while client.messages.batches.retrieve(bid).processing_status != "ended":
            time.sleep(60)

    probs = np.full((len(df), 4), np.nan, dtype=np.float32)
    status = {}
    for bid in batch_ids:
        for res in client.messages.batches.results(bid):
            i = int(res.custom_id[1:])
            kind = res.result.type
            if kind == "succeeded" and res.result.message.stop_reason != "refusal":
                text = next((b.text for b in res.result.message.content if b.type == "text"), "")
                try:
                    d = json.loads(text)
                    p = np.array([max(0.0, float(d[l])) for l in LABELS])
                    probs[i] = p / p.sum() if p.sum() > 0 else np.full(4, 0.25)
                    kind = "ok"
                except (json.JSONDecodeError, KeyError, ValueError):
                    kind = "bad_json"
            elif kind == "succeeded":
                kind = "refusal"
            status[kind] = status.get(kind, 0) + 1
    np.save(os.path.join(a.out, f"{a.split}_probs_raw.npy"), probs)
    got = ~np.isnan(probs).any(1)
    out = {"status": status, "n_requested": len(rows), "n_answered": int(got.sum())}
    if a.split == "test":
        sub = test.iloc[np.flatnonzero(got)]
        out["test_metrics_on_answered_subset"] = all_metrics(sub["label"].to_numpy(), probs[got].argmax(1))
    else:
        filled = np.where(got[:, None], probs, np.nan)
        np.save(os.path.join(a.out, "train_probs.npy"), filled)
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

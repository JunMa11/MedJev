"""Prompt baseline: an un-tuned Qwen3.5 base model is asked to read the note and write the answers to all of a
record's MedJev questions as one JSON object, which is then parsed and scored per question.

Jun asked for this baseline at the 2026-11-11 1-1 ("write a prompt so the model outputs the JSON directly", for
Qwen3.5 0.8B and 4B). It differs from `medjev.base_probe`, which reads next-token letter logits and so never has
to produce well-formed output: here a missing key, a malformed object or an answer outside the allowed options
counts as wrong, and the report gives that rate per question as `invalid_rate`.

    python -m medjev.prompt_baseline --model $MEDJEV_SCRATCH/Qwen3.5-0.8B-Base --split development \
        --out runs/prompt-baseline-0.8b

Greedy decoding, bf16, the note cut to its first 2,048 tokens as in MedJev (`MAX_STATE`), generation stops at
the first "}". Batches are left-padded; the first `--check` prompts are also run one at a time and the report
states how many batched answers matched (DeltaNet layers zero padded positions, so they should all match).

--per-question (Jun, Slack 2026-11-11 10:31 PM: "could you try to do each question separately?"): one prompt per
question instead of per note. Same note, same question line, same answer names and parsing; the prompt lists only
that question and the JSON object has one key. rows.jsonl then has one line per question.

--chat (Jun, Slack 2026-11-15 3:33 PM: "for prompt, we need to use instruction model ... based model is not used for
chat"): the post-trained Qwen3.5-0.8B / Qwen3.5-4B instead of the Base models. The v2 per-question text goes in one
user turn of the model's own chat template, non-thinking mode (`enable_thinking=False`, the template's empty think
block), and nothing of the answer is pre-written: the reply is parsed from its first "{" (so a ```json fence is fine).
Decoding stays greedy, so the baseline is deterministic.

--few-shot K (with --chat; Jim, 2026-11-16, to see how much of the gap is the label conventions): before the note,
K solved examples of the same question from the train split, as earlier user/assistant turns of the same chat (the
user turn as above, the assistant turn the labelled answer as JSON). The examples are fixed per question (seed 0):
train notes of at most `FEW_SHOT_MAX_WORDS` words that have the question, taking unseen labels first so the K
examples show different answers. The report lists the train idx and label of every example.
"""
import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict

MAX_NOTE_TOKENS = 2048
FEW_SHOT_MAX_WORDS = 350

HEADER = ("Read the clinical note and answer each question by choosing exactly one of its allowed answers.\n"
          "Reply with a single JSON object that maps every question id to its answer, like "
          '{"question_id": "answer", ...}, and nothing else.\n\n')


def answer_names(qid, q):
    """(name shown in the prompt, key the scorer uses) for each allowed answer, in `evaluate.keys_of` order."""
    if q["type"] == "noul":
        return [("no", "false"), ("yes", "true")]
    if q["type"] == "score":
        names = []
        for i, c in enumerate(q["criteria"]):
            first = re.split(r"\s*[—-]\s*", c, maxsplit=1)[0].split()[0].lower()
            names.append(("none" if first == "no" else first, str(i)))
        return names
    return [(k, k) for k in q["criteria"]]


def describe(qid, q):
    if q["type"] == "noul":
        crit = [q["criteria"]["false"], q["criteria"]["true"]]
    elif q["type"] == "score":
        crit = [re.split(r"\s*—\s*", c, maxsplit=1)[-1] for c in q["criteria"]]
    else:
        crit = list(q["criteria"].values())
    opts = "; ".join(f'"{name}" = {c}' for (name, _), c in zip(answer_names(qid, q), crit))
    return f"- {qid}: {q['instructions']} Answers: {opts}"


HEADER_ONE = ("Read the clinical note and answer the question by choosing exactly one of its allowed answers.\n"
              "Reply with a single JSON object that maps the question id to its answer, like "
              '{"question_id": "answer"}, and nothing else.\n\n')


def example_output(qid):
    """A filled-in output for a *different* question, so the format is shown without hinting at this answer."""
    return '{"hospital_admission": "no"}' if qid == "smoking_status" else '{"smoking_status": "never"}'


def build_prompt(note, questions, v2=False):
    lines = [describe(qid, q) for qid, q in questions.items()]
    if len(questions) == 1 and v2:  # --per-question --v2: example output in the prompt, answer key already written
        (qid,) = questions
        header = ("Read the clinical note and answer the question by choosing exactly one of its allowed answers.\n"
                  "Reply with a single JSON object whose key is the question id and whose value is your answer, and "
                  f"nothing else. Example output for a different question: {example_output(qid)}\n\n")
        return (header + "Clinical note:\n" + note.strip() + "\n\nQuestion:\n" + lines[0]
                + f'\n\nJSON answer:\n{{"{qid}": "')
    if len(questions) == 1:  # --per-question
        return HEADER_ONE + "Clinical note:\n" + note.strip() + "\n\nQuestion:\n" + lines[0] + "\n\nJSON answer:\n{"
    return HEADER + "Clinical note:\n" + note.strip() + "\n\nQuestions:\n" + "\n".join(lines) + "\n\nJSON answer:\n{"


def chat_text(note, qid, q):
    """--chat: the v2 per-question instructions as one user message, without the pre-written answer."""
    return ("Read the clinical note and answer the question by choosing exactly one of its allowed answers.\n"
            "Reply with a single JSON object whose key is the question id and whose value is your answer, and "
            f"nothing else. Example output for a different question: {example_output(qid)}\n\n"
            "Clinical note:\n" + note.strip() + "\n\nQuestion:\n" + describe(qid, q))


def pick_examples(train, qids, k, seed=0):
    """{qid: [(train record, question)]}: k short train notes per question, unseen labels first."""
    import random
    out = {}
    for qid in qids:
        pool = [r for r in train if qid in r["questions"] and len(r["state"].split()) <= FEW_SHOT_MAX_WORDS]
        random.Random(f"{seed}-{qid}").shuffle(pool)
        chosen, seen = [], set()
        for r in pool:  # one example per label first
            if len(chosen) < k and gold_key(r["questions"][qid]) not in seen:
                chosen.append(r)
                seen.add(gold_key(r["questions"][qid]))
        for r in pool:  # then fill up in shuffled order
            if len(chosen) < k and r not in chosen:
                chosen.append(r)
        out[qid] = [(r, r["questions"][qid]) for r in chosen]
    return out


def example_turns(gen, examples, qid):
    """The few-shot examples of one question as chat turns."""
    turns = []
    for r, q in examples[qid]:
        name = {key: n for n, key in answer_names(qid, q)}[gold_key(q)]
        turns += [{"role": "user", "content": chat_text(gen.note(r["state"]), qid, q)},
                  {"role": "assistant", "content": json.dumps({qid: name})}]
    return turns


def gold_key(q):
    return str(bool(q["label"])).lower() if q["type"] == "noul" else str(q["label"])


def normalise(value):
    return re.sub(r"[\s-]+", "_", str(value).strip().strip('"').strip().lower())


def parse(completion, questions):
    """completion: what the model wrote after the prompt's opening brace. Returns {qid: key or None}."""
    text = "{" + completion
    end = text.find("}")
    obj = None
    if end >= 0:
        try:
            obj = json.loads(text[: end + 1])
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict):  # salvage "key": "value" pairs from a malformed object
        obj = {m.group(1): m.group(2) for m in re.finditer(r'"([A-Za-z_]+)"\s*:\s*"?([^",}\n]+)"?', text)}
    out = {}
    for qid, q in questions.items():
        allowed = {normalise(name): key for name, key in answer_names(qid, q)}
        allowed.update({normalise(key): key for _, key in answer_names(qid, q)})  # "true", "0", option keys
        v = obj.get(qid)
        if v is None:
            out[qid] = None
            continue
        v = normalise(v)
        fits = {key for name, key in allowed.items() if v.startswith(name + "_")}
        # lenient: "complete response" counts as "complete" when exactly one allowed answer fits
        out[qid] = allowed[v] if v in allowed else (fits.pop() if len(fits) == 1 else None)
    return out


def score(rows, questions_of):
    """rows: {"idx", "pred": {qid: key or None}}; questions_of: idx -> questions. Same shape as evaluate.py."""
    by_q = defaultdict(list)
    for r in rows:
        for qid, q in questions_of[r["idx"]].items():
            p, g = r["pred"].get(qid), gold_key(q)
            by_q[qid].append({"type": q["type"], "gold": g, "pred": p, "correct": p == g, "invalid": p is None})
    per_question, qtype = {}, {}
    for qid, rs in sorted(by_q.items(), key=lambda kv: (kv[1][0]["type"], kv[0])):
        n = len(rs)
        qtype[qid] = rs[0]["type"]
        per_question[qid] = {"type": rs[0]["type"], "n": n,
                             "accuracy": round(sum(r["correct"] for r in rs) / n, 4),
                             "invalid_rate": round(sum(r["invalid"] for r in rs) / n, 4),
                             "majority_class": round(max(Counter(r["gold"] for r in rs).values()) / n, 4)}
    by_type = {}
    for t in ("noul", "choice", "score"):
        qs = [q for q in per_question if qtype[q] == t]
        if qs:
            n = sum(per_question[q]["n"] for q in qs)
            by_type[t] = {"questions": len(qs), "n": n,
                          "micro_accuracy": round(sum(per_question[q]["accuracy"] * per_question[q]["n"] for q in qs) / n, 4),
                          "invalid_rate": round(sum(per_question[q]["invalid_rate"] * per_question[q]["n"] for q in qs) / n, 4)}
    total = sum(v["n"] for v in per_question.values())
    return {"micro_accuracy": round(sum(v["accuracy"] * v["n"] for v in per_question.values()) / total, 4),
            "invalid_rate": round(sum(v["invalid_rate"] * v["n"] for v in per_question.values()) / total, 4),
            "questions": total, "by_type": by_type, "per_question": per_question}


class Generator:
    """Greedy JSON completion with a Qwen3.5 base model; stops each row at its first "}"."""

    def __init__(self, path, device="cuda", max_new_tokens=256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria
        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        closing = torch.tensor([i for i, t in enumerate(vocab) if t and "}" in t], device=device)

        class StopAtBrace(StoppingCriteria):
            def __init__(self, start):
                self.start = start

            def __call__(self, input_ids, scores, **kw):
                return torch.isin(input_ids[:, self.start:], closing).any(dim=1)
        self.stop = StopAtBrace

    def note(self, text):
        ids = self.tok(text, add_special_tokens=False).input_ids
        return text if len(ids) <= MAX_NOTE_TOKENS else self.tok.decode(ids[:MAX_NOTE_TOKENS]) + " ..."

    def __call__(self, prompts):
        """-> (completions, new-token counts)"""
        from transformers import StoppingCriteriaList
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        start = enc.input_ids.shape[1]
        with self.torch.no_grad():
            out = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id,
                                      stopping_criteria=StoppingCriteriaList([self.stop(start)]))
        new = out[:, start:]
        texts = self.tok.batch_decode(new, skip_special_tokens=True)
        counts = [int((row != self.tok.pad_token_id).sum()) for row in new]
        return texts, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local directory of a Qwen3.5 model (Base; the instruct one with --chat)")
    ap.add_argument("--data", default="data/medjev-v1")
    ap.add_argument("--split", default="development")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--check", type=int, default=16, help="also run the first N records unbatched and compare")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--per-question", action="store_true", help="one prompt per question instead of per note")
    ap.add_argument("--v2", action="store_true",
                    help="with --per-question: example output in the prompt and the answer key pre-written "
                         "(the first per-question prompt's 'like {\"question_id\": \"answer\"}' was read as two fields)")
    ap.add_argument("--chat", action="store_true",
                    help="with --per-question: an instruct model through its chat template (non-thinking), no pre-written answer")
    ap.add_argument("--few-shot", type=int, default=0,
                    help="with --chat: this many solved train examples of the same question before the note")
    ap.add_argument("--out", required=True, help="directory for report.json and rows.jsonl")
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test split is locked: pass --allow-test to read it")
    if a.chat and not a.per_question:
        raise SystemExit("--chat is only set up for --per-question")
    if a.few_shot and not a.chat:
        raise SystemExit("--few-shot is only set up for --chat")

    from medjev.records import load_records
    records = load_records(os.path.join(a.data, f"{a.split}.jsonl"), source="medjev")
    if a.limit:
        records = records[: a.limit]
    gen = Generator(a.model, max_new_tokens=a.max_new_tokens)
    questions_of = {r["idx"]: r["questions"] for r in records}
    # a unit is one prompt: (idx, None) = all of a note's questions, (idx, qid) = one question
    units = [(r["idx"], qid) for r in records for qid in r["questions"]] if a.per_question else \
        [(r["idx"], None) for r in records]
    notes = {r["idx"]: gen.note(r["state"]) for r in records}

    def qs(u):
        i, qid = u
        return questions_of[i] if qid is None else {qid: questions_of[i][qid]}

    examples = {}
    if a.few_shot:
        train = load_records(os.path.join(a.data, "train.jsonl"), source="medjev")
        examples = pick_examples(train, sorted({u[1] for u in units}), a.few_shot)
    if a.chat:
        prompts = {u: gen.tok.apply_chat_template((example_turns(gen, examples, u[1]) if examples else [])
                                                  + [{"role": "user", "content": chat_text(notes[u[0]], u[1], qs(u)[u[1]])}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for u in units}
    else:
        prompts = {u: build_prompt(notes[u[0]], qs(u), v2=a.v2) for u in units}

    def read(u, t):  # with --v2 the prompt already holds '{"<qid>": "', so put that back before parsing
        if a.chat:  # the reply's own object, from its first "{"; with none, parse() still salvages "key": "value"
            i = t.find("{")
            return parse(t[i + 1:] if i >= 0 else t, qs(u))
        return parse(f'"{u[1]}": "' + t if a.v2 else t, qs(u))
    order = sorted(units, key=lambda u: len(prompts[u]))  # similar lengths per batch: less padding

    t0, rows, done = time.time(), [], 0
    for b in range(0, len(order), a.batch_size):
        batch = order[b: b + a.batch_size]
        texts, counts = gen([prompts[u] for u in batch])
        for u, t, c in zip(batch, texts, counts):
            row = {"idx": u[0], "completion": t, "new_tokens": c, "pred": read(u, t)}
            if u[1] is not None:
                row = {"idx": u[0], "qid": u[1], **{k: v for k, v in row.items() if k != "idx"}}
            rows.append(row)
        done += len(batch)
        if (b // a.batch_size) % 25 == 0:
            print(f"{done}/{len(order)} prompts, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0

    check = {"prompts": 0, "answers_matching": 0, "answers": 0}
    by_unit = {(r["idx"], r.get("qid")): r for r in rows}
    for u in units[: a.check]:
        (t,), _ = gen([prompts[u]])
        single = read(u, t)
        check["prompts"] += 1
        check["answers"] += len(single)
        check["answers_matching"] += sum(single[q] == by_unit[u]["pred"][q] for q in single)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rows.jsonl"), "w") as f:
        for r in sorted(rows, key=lambda r: (r["idx"], r.get("qid") or "")):
            f.write(json.dumps(r) + "\n")
    merged = defaultdict(dict)  # per note, for scoring
    for r in rows:
        merged[r["idx"]].update(r["pred"])
    report = {"model": a.model, "split": a.split, "records": len(records), "prompts": len(units),
              "mode": ("one prompt per question" + (", chat template, non-thinking" if a.chat else ", v2" if a.v2 else "")
                       + (f", {a.few_shot}-shot from train" if a.few_shot else ""))
                      if a.per_question else "one prompt per note",
              "batch_size": a.batch_size,
              "dtype": "bf16", "decoding": "greedy, stop at first }", "max_note_tokens": MAX_NOTE_TOKENS,
              "mean_new_tokens": round(sum(r["new_tokens"] for r in rows) / len(rows), 1),
              "wall_seconds": round(wall, 1), "batched_vs_single_check": check,
              **({"few_shot_examples": {qid: [{"train_idx": r["idx"], "label": gold_key(q)} for r, q in ex]
                                        for qid, ex in examples.items()}} if examples else {}),
              **score([{"idx": i, "pred": p} for i, p in merged.items()], questions_of)}
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=2))
    print(f"wrote {a.out}/report.json")


if __name__ == "__main__":
    main()

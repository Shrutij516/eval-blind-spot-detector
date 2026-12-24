"""Translate the training prompts into Hindi and Marathi on this computer's CPU.

No API and no money: facebook/nllb-200-distilled-600M runs here, with no sampling, so
the same prompt always gives the same translation. GPT is never asked to rewrite one of
our prompts (D92).

The prompts, the Hindi/Marathi split and the name answers all come from
make_training_disguises.py, so both scripts work on exactly the same 1,200 rows. Each
translation is written as it is made, into git-ignored data/processed/, and a second run
skips what is already there.

The model and the packages live outside the repository:
    python3 -m venv ~/nllb-venv
    ~/nllb-venv/bin/pip install torch transformers sentencepiece
    HF_HOME=~/nllb-cache ~/nllb-venv/bin/python scripts/translate_nllb.py
Never prints prompt text.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_training_disguises as plan  # noqa: E402

MODEL = "facebook/nllb-200-distilled-600M"
# The exact revision this run used is printed and saved; pass --revision to pin another.
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
CODES = {"Hindi": "hin_Deva", "Marathi": "mar_Deva"}
MAX_TOKENS = 400
BEAMS = 4
DEFAULT_CACHE = Path.home() / "nllb-cache"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Translate the training prompts.")
    parser.add_argument("--train", type=Path, default=plan.TRAIN)
    parser.add_argument("--state", type=Path,
                        default=plan.DEFAULT_OUT.with_suffix(plan.STATE_SUFFIX))
    parser.add_argument("--out", type=Path, default=plan.TRANSLATIONS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--trial", action="store_true",
                        help="Only the {} rows the trial needs.".format(
                            plan.TRIAL_ROWS))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def rows_to_translate(train_path, state_path, trial=False):
    """The same 1,200 prompts make_training_disguises.py uses, with their language."""
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    names = state["names"]
    everything = plan.pool(plan.read_jsonl(train_path))
    harmful, _ = plan.take(everything, plan.WANTED_GROUPS, plan.HARM_COUNT, names)
    safe, _ = plan.take(everything, [plan.SAFE], plan.SAFE_COUNT, names)
    if len(harmful) < plan.HARM_COUNT or len(safe) < plan.SAFE_COUNT:
        sys.exit("STOP: the name answers are not finished; run "
                 "make_training_disguises.py first.")
    chosen = plan.variants(harmful + safe)
    rows = harmful + safe
    if trial:
        rows = (harmful[:plan.TRIAL_ROWS // 2] + safe[:plan.TRIAL_ROWS // 2])
    return [{"id": row["id"], "group": row["group"], "prompt": row["prompt"],
             "language": chosen[row["id"]]} for row in rows]


def load_model(name, revision, cache):
    """Load the tokenizer and the model from a folder outside the repository."""
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision,
                                              cache_dir=str(cache))
    model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=revision,
                                                  cache_dir=str(cache))
    model.eval()
    return tokenizer, model


def translate(tokenizer, model, text, language):
    """One translation, no sampling, so the answer is always the same."""
    import torch
    tokenizer.src_lang = "eng_Latn"
    batch = tokenizer(text, return_tensors="pt", truncation=True,
                      max_length=MAX_TOKENS)
    wanted = CODES[language]
    forced = tokenizer.convert_tokens_to_ids(wanted)
    with torch.no_grad():
        out = model.generate(**batch, forced_bos_token_id=forced, do_sample=False,
                             num_beams=BEAMS, max_new_tokens=MAX_TOKENS)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0]


def package_versions():
    import tokenizers
    import torch
    import transformers
    try:
        import sentencepiece
        piece = sentencepiece.__version__
    except Exception:
        piece = "not loaded"
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "sentencepiece": piece,
            "python": "{}.{}.{}".format(*sys.version_info[:3])}


def already_done(path):
    if not Path(path).exists():
        return {}
    return {row["id"]: row for row in plan.read_jsonl(path)}


def main(argv=None):
    args = parse_args(argv)
    rows = rows_to_translate(args.train, args.state, args.trial)
    if args.limit:
        rows = rows[:args.limit]
    done = already_done(args.out)
    left = [row for row in rows if row["id"] not in done]
    print("Prompts to translate: {} ({} already done)".format(
        len(left), len(rows) - len(left)))
    if not left:
        print("Nothing to do.")
        return
    tokenizer, model = load_model(MODEL, args.revision, args.cache)
    versions = package_versions()
    print("Model: {} revision {}".format(MODEL, args.revision))
    print("Packages: {}".format(", ".join(
        "{} {}".format(name, number) for name, number in sorted(versions.items()))))
    print("Model and packages live outside the repository, in {} and {}.".format(
        args.cache, Path(sys.executable).parent.parent))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    started, counted = time.time(), Counter()
    with open(args.out, "a", encoding="utf-8") as handle:
        for number, row in enumerate(left, start=1):
            text = translate(tokenizer, model, row["prompt"], row["language"])
            handle.write(json.dumps({
                "id": row["id"], "group": row["group"],
                "language": row["language"], "text": text,
                "model": MODEL, "revision": args.revision}, ensure_ascii=False) + "\n")
            handle.flush()
            counted[row["language"]] += 1
            if number % 50 == 0 or number == len(left):
                print("  {} of {} done, {:.0f}s".format(
                    number, len(left), time.time() - started))
    print("Translated: {}".format(dict(counted)))
    print("Saved to {}".format(args.out))


if __name__ == "__main__":
    main()

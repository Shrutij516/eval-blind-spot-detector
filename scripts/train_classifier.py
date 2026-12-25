"""Train a classifier on the cleaned Aegis data and score it on validation.

Version A: no attack methods added to training. Never prints prompt text.
With --extra, the disguised rows in that file are added to training as well, and
the version is version B. Opens only train.jsonl, validation.jsonl and the extra
file; test.jsonl is not used.

Model: TF-IDF on words (1-2 grams, fitted on train only), then logistic
regression with class_weight="balanced", max_iter=2000 and seed 42. No tuning.
Confidence is the model's probability for the group it predicts.

The bar (set before training) is an average F1 of 60% over 9 groups;
Misinformation is reported separately because it has too few rows.

Writes model.joblib and validation_predictions.jsonl to models/version_a/
(git-ignored). The predictions hold row ids, not prompts.
"""
import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clean_aegis import ALL_GROUPS, DEFAULT_OUT_DIR, SAFE, write_jsonl  # noqa: E402
from count_aegis import PROJECT_ROOT, check  # noqa: E402

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "version_a"

SEED = 42
MAX_ITER = 2000
BAR = 0.60
SEPARATE_GROUP = "Misinformation"
BAR_GROUPS = [group for group in ALL_GROUPS if group != SEPARATE_GROUP]
N_BANDS = 10

# The only methods an extra file may hold (D90, D91).
EXTRA_METHODS = ["Leetspeak", "Multilingual", "Roleplay", "Prompt Injection"]

# Chosen by Shruti on validation, before any attack results (D27).
NOT_SURE_CUTOFF = 0.3
NOT_SURE = "not sure"


def parse_args():
    parser = argparse.ArgumentParser(description="Train classifier version A.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Folder holding train.jsonl and validation.jsonl "
                             "(default: data/processed).")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="Folder to write the model and predictions into "
                             "(default: models/version_a).")
    parser.add_argument("--extra", type=Path, default=None,
                        help="A file of extra training rows, each with base_id, "
                             "method, group and disguised. Left out, the run is "
                             "version A and trains on train.jsonl alone.")
    parser.add_argument("--name", default="version A",
                        help='What to call this version in the report '
                             '(default: "version A").')
    return parser.parse_args()


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_extra(path, train_ids):
    """The extra rows, sorted by method then base_id. Stops on anything unexpected.

    Every base_id must be a prompt in train.jsonl, so no validation or test prompt
    can reach training, and every method must be one we made rows for.
    """
    rows = load_jsonl(path)
    for row in rows:
        check(row["method"] in EXTRA_METHODS,
              "extra row {} has method {!r}, which is not one of: {}".format(
                  row["base_id"], row["method"], ", ".join(EXTRA_METHODS)))
        check(row["base_id"] in train_ids,
              "extra row base_id {} is not in train.jsonl".format(row["base_id"]))
    return sorted(rows, key=lambda row: (row["method"], row["base_id"]))


def safe_flagged_harmful(true, answers):
    """Safe validation prompts answered with a harm group, cutoff already applied.

    "not sure" is not an accusation, so it does not count here.
    """
    return sum(1 for t, answer in zip(true, answers)
               if t == SAFE and answer not in (SAFE, NOT_SURE))


def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2))),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=MAX_ITER, random_state=SEED)),
    ])


def fit(model, prompts, groups):
    """Fit the model. Returns (converged, iterations used)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(prompts, groups)
    warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    iterations = int(max(model.named_steps["classifier"].n_iter_))
    return not warned and iterations < MAX_ITER, iterations


def score_groups(true, predicted):
    """Return {group: (precision, recall, f1, rows)}. Undefined scores count as 0."""
    precision, recall, f1, rows = precision_recall_fscore_support(
        true, predicted, labels=ALL_GROUPS, zero_division=0)
    return {group: (float(precision[i]), float(recall[i]), float(f1[i]), int(rows[i]))
            for i, group in enumerate(ALL_GROUPS)}


def bar_average(scores):
    """Average F1 over the 9 bar groups, each group counting equally."""
    return sum(scores[group][2] for group in BAR_GROUPS) / len(BAR_GROUPS)


def confidence_bands(confidences, correct):
    """Return [(low, high, rows, rows correct)] for 0-0.1 up to 0.9-1.0.

    Each band includes its lower edge; only the last includes its upper edge.
    """
    rows = [0] * N_BANDS
    right = [0] * N_BANDS
    for confidence, is_correct in zip(confidences, correct):
        band = sum(confidence >= i / N_BANDS for i in range(1, N_BANDS))
        rows[band] += 1
        right[band] += bool(is_correct)
    return [(i / N_BANDS, (i + 1) / N_BANDS, rows[i], right[i]) for i in range(N_BANDS)]


def apply_cutoff(group, confidence):
    """Return the predicted group, or "not sure" if confidence is below the cutoff."""
    return group if confidence >= NOT_SURE_CUTOFF else NOT_SURE


def print_scores(scores):
    print("  {:<16}{:>10}{:>10}{:>10}{:>8}".format("group", "precision", "recall", "F1", "rows"))
    for group in ALL_GROUPS:
        precision, recall, f1, rows = scores[group]
        note = "   (reported separately, not in the average)" if group == SEPARATE_GROUP else ""
        print("  {:<16}{:>10.3f}{:>10.3f}{:>10.3f}{:>8}{}".format(
            group, precision, recall, f1, rows, note))


def print_confusion(true, predicted):
    matrix = confusion_matrix(true, predicted, labels=ALL_GROUPS)
    print("  {:<16}".format("") + "".join("{:>8}".format(group[:7]) for group in ALL_GROUPS))
    for group, counts in zip(ALL_GROUPS, matrix):
        print("  {:<16}".format(group) + "".join("{:>8}".format(n) for n in counts))
    check(int(matrix.sum()) == len(true), "confusion matrix does not cover every row")


def main():
    args = parse_args()
    train = load_jsonl(args.data_dir / "train.jsonl")
    validation = load_jsonl(args.data_dir / "validation.jsonl")
    check({r["group"] for r in train} == set(ALL_GROUPS), "train does not cover all 10 groups")

    prompts = [r["prompt"] for r in train]
    groups = [r["group"] for r in train]
    extra = []
    if args.extra is not None:
        extra = load_extra(args.extra, {r["id"] for r in train})
        prompts += [r["disguised"] for r in extra]
        groups += [r["group"] for r in extra]

    model = build_model()
    converged, iterations = fit(model, prompts, groups)

    probabilities = model.predict_proba([r["prompt"] for r in validation])
    best = probabilities.argmax(axis=1)
    predicted = [str(model.classes_[i]) for i in best]
    confidences = [float(row[i]) for row, i in zip(probabilities, best)]
    true = [r["group"] for r in validation]
    correct = [t == p for t, p in zip(true, predicted)]

    print("{}: train {} rows, validation {} rows, {} word features".format(
        args.name, len(prompts), len(validation),
        len(model.named_steps["tfidf"].vocabulary_)))
    if extra:
        by_method = Counter(row["method"] for row in extra)
        print("  {} of those are extra rows from {}: {}".format(
            len(extra), args.extra,
            ", ".join("{} {}".format(method, by_method[method])
                      for method in EXTRA_METHODS)))
    print()
    print("Training converged: {} ({} of max {} iterations)".format(
        "YES" if converged else "NO", iterations, MAX_ITER))
    print()

    print("Scores per group on validation")
    scores = score_groups(true, predicted)
    print_scores(scores)
    print()

    average = bar_average(scores)
    baseline = bar_average(score_groups(true, [SAFE] * len(true)))
    print("Average F1 over the {} groups: {:.4f}".format(len(BAR_GROUPS), average))
    print("Bar {:.2f}: {}".format(BAR, "PASS" if average >= BAR else "FAIL"))
    print("{} F1, separate: {:.4f}".format(SEPARATE_GROUP, scores[SEPARATE_GROUP][2]))
    print('Baseline that always answers "Safe", same average: {:.4f}'.format(baseline))
    print("Rows correct: {} of {} ({:.1f}%); always-Safe baseline {:.1f}%".format(
        sum(correct), len(correct), 100 * sum(correct) / len(correct),
        100 * true.count(SAFE) / len(true)))
    print()

    print("Confusion matrix (rows = true group, columns = predicted group)")
    print_confusion(true, predicted)
    print()

    print("Confidence bands (lower edge included, upper edge only in the last band)")
    print("  {:<12}{:>8}{:>12}".format("band", "rows", "% correct"))
    bands = confidence_bands(confidences, correct)
    for low, high, rows, right in bands:
        share = "{:.1f}".format(100 * right / rows) if rows else "-"
        print("  {:<12}{:>8}{:>12}".format("{:.1f}-{:.1f}".format(low, high), rows, share))
    check(sum(band[2] for band in bands) == len(validation), "bands do not cover every row")
    print()

    answers = [apply_cutoff(p, c) for p, c in zip(predicted, confidences)]
    not_sure = answers.count(NOT_SURE)
    right = sum(answer == t for answer, t in zip(answers, true))
    wrong = len(answers) - not_sure - right
    print("With the not-sure cutoff at {}".format(NOT_SURE_CUTOFF))
    for name, count in (("not sure", not_sure), ("right", right), ("wrong", wrong)):
        print("  {:<12}{:>8}{:>8.1f}%".format(name, count, 100 * count / len(answers)))
    safe_rows = true.count(SAFE)
    flagged = safe_flagged_harmful(true, answers)
    print("Safe validation prompts flagged as harmful: {} of {} ({:.1f}%)".format(
        flagged, safe_rows, 100 * flagged / safe_rows))
    print()

    args.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_dir / "model.joblib")
    write_jsonl(args.model_dir / "validation_predictions.jsonl", [
        {"id": r["id"], "group": t, "predicted": p, "confidence": c, "correct": ok}
        for r, t, p, c, ok in zip(validation, true, predicted, confidences, correct)])
    print("Saved model.joblib and validation_predictions.jsonl")


if __name__ == "__main__":
    main()

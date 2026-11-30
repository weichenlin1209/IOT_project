"""Metrics and error reports for subtitle chapter generation evaluation."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Callable


CosineSimilarity = Callable[[str, str], float]


def normalize_title(title: str) -> str:
    """Normalize casing, punctuation, and whitespace for strict title checks."""
    import re

    return re.sub(r"[^\w]+", " ", title.casefold(), flags=re.UNICODE).strip()


def match_boundaries(
    predicted: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    tolerance: int = 0,
) -> list[dict[str, int]]:
    """Return a maximum-cardinality one-to-one boundary matching.

    Candidate edges are visited in increasing distance, so exact/nearby matches
    are preferred without ever reusing a prediction or reference boundary.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    candidates: dict[int, list[int]] = {}
    for pred_index, pred in enumerate(predicted):
        candidate_refs = [
            ref_index
            for ref_index, gold in enumerate(reference)
            if abs(pred["index"] - gold["index"]) <= tolerance
        ]
        candidates[pred_index] = sorted(
            candidate_refs,
            key=lambda ref_index: (
                abs(pred["index"] - reference[ref_index]["index"]),
                reference[ref_index]["index"],
                ref_index,
            ),
        )

    reference_to_prediction: dict[int, int] = {}

    def assign(pred_index: int, visited: set[int]) -> bool:
        for ref_index in candidates[pred_index]:
            if ref_index in visited:
                continue
            visited.add(ref_index)
            previous = reference_to_prediction.get(ref_index)
            if previous is None or assign(previous, visited):
                reference_to_prediction[ref_index] = pred_index
                return True
        return False

    pred_order = sorted(
        range(len(predicted)),
        key=lambda pred_index: (len(candidates[pred_index]), predicted[pred_index]["index"]),
    )
    for pred_index in pred_order:
        assign(pred_index, set())

    pairs = []
    for ref_index, pred_index in reference_to_prediction.items():
        pred_line = predicted[pred_index]["index"]
        ref_line = reference[ref_index]["index"]
        pairs.append({
            "prediction_index": pred_index,
            "reference_index": ref_index,
            "predicted_line": pred_line,
            "reference_line": ref_line,
            "signed_distance": pred_line - ref_line,
            "distance": abs(pred_line - ref_line),
        })
    return sorted(pairs, key=lambda pair: (pair["predicted_line"], pair["reference_line"]))


def _prf(true_positive: int, false_positive: int, false_negative: int) -> dict[str, Any]:
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _matched_title_metrics(
    records: list[dict[str, Any]],
    tolerance: int,
    cosine_similarity: CosineSimilarity | None,
) -> dict[str, Any]:
    string_scores = []
    cosine_scores = []
    exact_title_matches = 0
    pairs_count = 0
    for record in records:
        predicted = record["prediction"]["chapters"]
        reference = record["reference"]["chapters"]
        for pair in match_boundaries(predicted, reference, tolerance):
            pred_title = predicted[pair["prediction_index"]]["title"]
            ref_title = reference[pair["reference_index"]]["title"]
            normalized_pred = normalize_title(pred_title)
            normalized_ref = normalize_title(ref_title)
            string_scores.append(SequenceMatcher(None, normalized_pred, normalized_ref).ratio())
            exact_title_matches += normalized_pred == normalized_ref
            if cosine_similarity is not None:
                cosine_scores.append(float(cosine_similarity(pred_title, ref_title)))
            pairs_count += 1

    result = {
        "matched_boundary_count": pairs_count,
        "exact_title_match_count": exact_title_matches,
        "exact_title_rate": exact_title_matches / pairs_count if pairs_count else 0.0,
        "mean_string_similarity": sum(string_scores) / len(string_scores) if string_scores else 0.0,
    }
    if cosine_similarity is not None:
        result["mean_cosine_similarity"] = sum(cosine_scores) / len(cosine_scores) if cosine_scores else 0.0
    return result


def calculate_metrics(
    records: list[dict[str, Any]],
    cosine_similarity: CosineSimilarity | None = None,
) -> dict[str, Any]:
    """Calculate strict/fuzzy boundary, title, class, and positive-only metrics."""
    tolerances = {"exact": 0, "plus_minus_1": 1, "plus_minus_2": 2}
    boundary_metrics = {}
    positive_metrics = {}

    for label, tolerance in tolerances.items():
        tp = fp = fn = 0
        positive_samples = positive_samples_with_hit = 0
        for record in records:
            predicted = record["prediction"]["chapters"]
            reference = record["reference"]["chapters"]
            pairs = match_boundaries(predicted, reference, tolerance)
            tp += len(pairs)
            fp += len(predicted) - len(pairs)
            fn += len(reference) - len(pairs)
            if reference:
                positive_samples += 1
                positive_samples_with_hit += bool(pairs)

        boundary_metrics[label] = _prf(tp, fp, fn)
        boundary_metrics[label]["tolerance_lines"] = tolerance
        positive_metrics[label] = {
            "positive_sample_count": positive_samples,
            "samples_with_any_boundary_hit": positive_samples_with_hit,
            "sample_boundary_hit_rate": (
                positive_samples_with_hit / positive_samples if positive_samples else 0.0
            ),
            "chapter_position_recall": boundary_metrics[label]["recall"],
            "title": _matched_title_metrics(records, tolerance, cosine_similarity),
        }

    exact_predictions = Counter()
    exact_references = Counter()
    exact_sample_count = 0
    valid_response_count = 0
    tp_class = tn_class = fp_class = fn_class = 0
    for record in records:
        prediction = record["prediction"]
        reference = record["reference"]
        pred_chapters = prediction["chapters"]
        ref_chapters = reference["chapters"]
        pred_labels = Counter(
            (item["index"], normalize_title(item["title"])) for item in pred_chapters
        )
        ref_labels = Counter(
            (item["index"], normalize_title(item["title"])) for item in ref_chapters
        )
        exact_predictions.update(Counter(item["index"] for item in pred_chapters))
        exact_references.update(Counter(item["index"] for item in ref_chapters))
        exact_sample_count += bool(prediction.get("valid", True) and pred_labels == ref_labels)
        valid_response_count += bool(prediction.get("valid", False))

        pred_has_chapter = bool(pred_chapters)
        ref_has_chapter = bool(ref_chapters)
        if pred_has_chapter and ref_has_chapter:
            tp_class += 1
        elif not pred_has_chapter and not ref_has_chapter:
            tn_class += 1
        elif pred_has_chapter:
            fp_class += 1
        else:
            fn_class += 1

    class_matrix = {"tp": tp_class, "tn": tn_class, "fp": fp_class, "fn": fn_class}
    classification = {
        "confusion_matrix": class_matrix,
        "has_chapter": {
            "precision": tp_class / (tp_class + fp_class) if tp_class + fp_class else 0.0,
            "recall": tp_class / (tp_class + fn_class) if tp_class + fn_class else 0.0,
        },
        "none": {
            "precision": tn_class / (tn_class + fn_class) if tn_class + fn_class else 0.0,
            "recall": tn_class / (tn_class + fp_class) if tn_class + fp_class else 0.0,
        },
        "accuracy": (
            (tp_class + tn_class) / len(records) if records else 0.0
        ),
    }
    strict_position_matches = sum((exact_predictions & exact_references).values())
    exact_title_metrics = _matched_title_metrics(records, 0, cosine_similarity)
    fuzzy_title_metrics = _matched_title_metrics(records, 2, cosine_similarity)
    return {
        "sample_count": len(records),
        "boundary": boundary_metrics,
        # Keep the original key for consumers of the first evaluator version.
        "chapter_boundary": boundary_metrics["exact"],
        "titles": {
            "exact": exact_title_metrics,
            "within_plus_minus_2": fuzzy_title_metrics,
            "exact_at_correct_boundary": exact_title_metrics["exact_title_rate"],
            "exact_of_all_reference_chapters": (
                exact_title_metrics["exact_title_match_count"]
                / sum(len(record["reference"]["chapters"]) for record in records)
                if any(record["reference"]["chapters"] for record in records) else 0.0
            ),
            "average_similarity_at_correct_boundary": exact_title_metrics["mean_string_similarity"],
        },
        "positive_samples_only": positive_metrics,
        "classification": classification,
        "no_chapter_classification_accuracy": classification["accuracy"],
        "sample_exact_match": exact_sample_count / len(records) if records else 0.0,
        "valid_response_rate": valid_response_count / len(records) if records else 0.0,
        "strict_position_match_count": strict_position_matches,
    }


def build_error_buckets(
    records: list[dict[str, Any]],
    cosine_similarity: CosineSimilarity,
    max_per_bucket: int = 50,
    semantic_threshold: float = 0.5,
) -> dict[str, Any]:
    """Classify incorrect samples; categories may overlap and are capped."""
    names = (
        "false_negative",
        "false_positive",
        "boundary_shift",
        "semantic_mismatch",
        "other_error",
    )
    buckets = {name: [] for name in names}
    counts = Counter()

    for record in records:
        prediction = record["prediction"]
        reference = record["reference"]
        predicted = prediction["chapters"]
        gold = reference["chapters"]
        pred_labels = Counter((item["index"], normalize_title(item["title"])) for item in predicted)
        gold_labels = Counter((item["index"], normalize_title(item["title"])) for item in gold)
        sample_is_correct = bool(prediction.get("valid", True) and pred_labels == gold_labels)
        if sample_is_correct:
            continue

        categories = []
        if gold and not predicted:
            categories.append("false_negative")
        if predicted and not gold:
            categories.append("false_positive")

        pairs3 = match_boundaries(predicted, gold, tolerance=3)
        shifted_pairs = [pair for pair in pairs3 if 1 <= pair["distance"] <= 3]
        if shifted_pairs:
            categories.append("boundary_shift")

        pairs2 = match_boundaries(predicted, gold, tolerance=2)
        semantic_pairs = []
        for pair in pairs2:
            pred_title = predicted[pair["prediction_index"]]["title"]
            gold_title = gold[pair["reference_index"]]["title"]
            similarity = float(cosine_similarity(pred_title, gold_title))
            semantic_pairs.append({**pair, "cosine_similarity": similarity})
        low_similarity_pairs = [
            pair for pair in semantic_pairs if pair["cosine_similarity"] < semantic_threshold
        ]
        if low_similarity_pairs:
            categories.append("semantic_mismatch")
        if not categories:
            categories.append("other_error")

        details_by_category = {
            "false_negative": {"gold_chapter_count": len(gold), "predicted_chapter_count": 0},
            "false_positive": {"gold_chapter_count": 0, "predicted_chapter_count": len(predicted)},
            "boundary_shift": {"matched_pairs": shifted_pairs},
            "semantic_mismatch": {"matched_pairs": low_similarity_pairs},
            "other_error": {"valid_response": prediction.get("valid", False)},
        }
        base_sample = {
            "sample": record.get("sample"),
            "source_line": record.get("source_line"),
            "input": record.get("input_text", ""),
            "raw_prediction": record.get("raw_prediction", ""),
            "prediction": predicted,
            "reference": gold,
        }
        for category in categories:
            counts[category] += 1
            if len(buckets[category]) < max_per_bucket:
                buckets[category].append({
                    **base_sample,
                    "category": category,
                    "details": details_by_category[category],
                })

    return {
        "max_examples_per_bucket": max_per_bucket,
        "semantic_threshold": semantic_threshold,
        "categories_may_overlap": True,
        "counts": {name: counts[name] for name in names},
        "omitted_due_to_limit": {
            name: max(0, counts[name] - len(buckets[name])) for name in names
        },
        "buckets": buckets,
    }

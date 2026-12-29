"""Entity-level scores.

Token accuracy flatters a tagger because most tokens are O. Here an entity only
counts as correct when its type and both boundaries match.
"""


def extract_entities(tags):
    """Return {(type, start, end)} from IOB1 or IOB2 tags; `end` is exclusive."""
    entities, start, kind = set(), None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        prefix, _, tag_kind = tag.partition("-")
        continues = prefix == "I" and tag_kind == kind
        if kind is not None and not continues:
            entities.add((kind, start, i))
            kind = None
        if prefix in ("B", "I") and kind is None:
            kind, start = tag_kind, i
    return entities


def score(gold_sentences, predicted_sentences):
    correct = n_gold = n_predicted = tokens = tokens_correct = 0
    for gold, predicted in zip(gold_sentences, predicted_sentences, strict=True):
        gold_entities, predicted_entities = extract_entities(gold), extract_entities(predicted)
        correct += len(gold_entities & predicted_entities)
        n_gold += len(gold_entities)
        n_predicted += len(predicted_entities)
        tokens += len(gold)
        tokens_correct += sum(g == p for g, p in zip(gold, predicted, strict=True))
    precision = correct / n_predicted if n_predicted else 0.0
    recall = correct / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": tokens_correct / tokens, "precision": precision, "recall": recall, "f1": f1}

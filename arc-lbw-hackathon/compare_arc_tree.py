"""Compare a fixed depth-two tree against the original grouped logistic predictions."""
from sklearn.tree import DecisionTreeClassifier

from audit import ROOT, write_csv
from compare_arc_contact_features import categorize
from compare_arc_reduced_input import evaluate_development
from live_arc import contact_features
from train_arc_contact import development_folds, load_training_rows


def main():
    deliveries = load_training_rows()
    records = {(r["protocol"], r["fold"], r["delivery"]): r
               for r in evaluate_development(deliveries)}
    for protocol, fold, training, validation in development_folds(deliveries):
        pairs = [(v, r["actual"] == "BAT_FIRST") for r in training
                 if (v := contact_features(r["record"])) is not None]
        tree = None
        if len({label for _, label in pairs}) == 2:
            x, y = zip(*pairs)
            tree = DecisionTreeClassifier(max_depth=2, class_weight="balanced",
                                          random_state=0).fit(x, y)
        for r in validation:
            row = records[protocol, fold, r["delivery"]]
            vector = contact_features(r["record"])
            score = None
            prediction = ""
            if tree is not None:
                prediction = "UNCERTAIN"
                if vector is not None:
                    score = float(tree.predict_proba([vector])[0, 1])
                    prediction = categorize(score)
            row.update(tree_prediction=prediction, tree_bat_first_score=score)
    tables = ROOT / "outputs/tables"
    write_csv(tables, "arc_tree_comparison", list(records.values()))
    summary = []
    for protocol in sorted({r["protocol"] for r in records.values()}):
        rows = [r for r in records.values() if r["protocol"] == protocol]
        for key in ("prediction", "reduced_prediction", "tree_prediction"):
            calls = [r for r in rows if r[key] in {"PAD_FIRST", "BAT_FIRST"}]
            correct = sum(r[key] == r["actual"] for r in calls)
            summary.append(dict(protocol=protocol, model=key, correct=correct,
                                wrong=len(calls)-correct,
                                abstained=sum(r[key] == "UNCERTAIN" for r in rows),
                                unscorable=sum(r[key] == "" for r in rows),
                                bat_called_pad=sum(r[key] == "PAD_FIRST" and r["actual"] == "BAT_FIRST"
                                                   for r in calls)))
    write_csv(tables, "arc_tree_summary", summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()

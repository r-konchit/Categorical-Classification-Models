from ucimlrepo import fetch_ucirepo
from collections import defaultdict, Counter
import random
from sklearn.model_selection import train_test_split

import Decision_Tree
from Naive_Bayes import Naive_Bayes


def evaluate(tree, dataset):
    correct = 0
    for ex in dataset:
        pred = tree.decide(ex)
        if pred == ex["label"]:
            correct += 1
    return correct / len(dataset)
def load_voting_dataset():
    voting = fetch_ucirepo(id=105)
    X = voting.data.features.copy()
    y = voting.data.targets.copy()

    y = y.iloc[:, 0] if getattr(y, "ndim", 1) == 2 else y.squeeze()
    y = y.astype(str)

    for col in X.columns:
        X[col] = X[col].astype(str)

    data = []
    for i in range(len(X)):
        row = X.iloc[i].to_dict()
        row["label"] = y.iloc[i]
        data.append(row)
    return data, list(X.columns)

def to_tokens(row, feature_names):
    return [f"{f}={row[f]}" for f in feature_names]


def confusion_binary(y_true, y_pred, pos_label):
    tp = sum(1 for t,p in zip(y_true,y_pred) if t==pos_label and p==pos_label)

    tn = sum(1 for t,p in zip(y_true,y_pred) if t!=pos_label and p!=pos_label)

    fp = sum(1 for t,p in zip(y_true,y_pred) if t!=pos_label and p==pos_label)

    fn = sum(1 for t,p in zip(y_true,y_pred) if t==pos_label and p!=pos_label)

    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}

def main():
    print("Voting NB results:")
    dataset, feature_names = load_voting_dataset()

    train_dev, test = train_test_split(dataset, test_size=0.10, random_state=42)

    drl = 0.10 / (1.0 - 0.10)
    train, dev = train_test_split(train_dev, test_size=drl, random_state=42)

    best_depth, best_acc = None, -1.0
    for d in [1, 2, 3, 4, 6, None]:
        tree_try = Decision_Tree.learn_tree(train, max_depth=d, min_gain=0.0)
        acc_dev = evaluate(tree_try, dev)
        print(f"Dev accuracy (max_depth={d}): {acc_dev:.4f}")
        if acc_dev > best_acc:
            best_acc, best_depth = acc_dev, d
    print(f"Best max_depth from dev: {best_depth}")

    final_tree = Decision_Tree.learn_tree(train + dev, max_depth=best_depth, min_gain=0.0)

    test_acc = evaluate(final_tree, test)
    print(f"Decision Tree TEST accuracy (Voting Records): {test_acc:.4f}")

    y_true = [ex["label"] for ex in test]
    y_pred = [final_tree.decide(ex) for ex in test]

    cm = confusion_binary(y_true, y_pred, pos_label="republican")

    print("Decision Tree TEST confusion (pos='republican'):", cm)

main()
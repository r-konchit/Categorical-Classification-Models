import random

from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
import Decision_Tree

# fetch dataset
mushroom = fetch_ucirepo(id=73)

# data (as pandas dataframes)
X = mushroom.data.features
y = mushroom.data.targets

print(X)
print(y)
# metadata
print(mushroom.metadata)

# variable information
print(mushroom.variables)


def load_entries():
    dataset = []
    for i in range(len(X)):
        entry = X.iloc[i].to_dict()
        entry['label'] = y.iloc[i, 0]
        dataset.append(entry)
    return dataset


def evaluate_tree(tree, dataset):
    correct = 0
    for ex in dataset:
        pred = tree.decide(ex)
        if pred == ex["label"]:
            correct += 1
    return correct / len(dataset)


def main():
    print("Mushroom DT results:")

    dataset = load_entries()

    train_dev, test = train_test_split(dataset, test_size=0.10, random_state=42)

    dev_rel = 0.10 / (1.0 - 0.10)
    train, dev = train_test_split(train_dev, test_size=dev_rel, random_state=42)


    depth = -1.0
    best_acc = float("-inf")
    for d in [1, 2, 3, 4, 6, None]:
        tree_try = Decision_Tree.learn_tree(train, max_depth=d, min_gain=0.0)
        acc_dev = evaluate_tree(tree_try, dev)
        print(f"Dev accuracy (max_depth={d}): {acc_dev:.4f}")
        if acc_dev > best_acc:
            best_acc, depth = acc_dev, d
    print(f"Best max_depth from dev: {depth}")

    final_tree = Decision_Tree.learn_tree(train + dev, max_depth=depth, min_gain=0.0)

    test_acc = evaluate_tree(final_tree, test)
    print(f"Decision Tree TEST accuracy (Mushroom): {test_acc:.4f}")


main()
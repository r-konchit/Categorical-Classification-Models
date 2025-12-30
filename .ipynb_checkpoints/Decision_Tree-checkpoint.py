import math
from collections import Counter


class decision_tree:
    def __init__(self, leaf, feature=None, label=None):
        self.leaf = leaf
        self.feature = feature
        self.label = label
        self.children = {}

    def add_child(self, feature_value, child):
        self.children[feature_value] = child

    def decide(self, instance):
        if self.leaf:
            return self.label

        feature_value = instance[self.feature]
        child = self.children.get(feature_value)
        if child:
            return child.decide(instance)
        else:
            return None


# TODO

def entropy(labels):
    n = len(labels)
    if n == 0: return 0.0
    counts = Counter(labels)
    return -sum((c/n) * math.log2(c/n) for c in counts.values())

def information_gain(dataset, feature):
    # H(Y) - H(Y|X=feature)
    N = len(dataset)
    if N == 0: return 0.0
    H_before = entropy([row["label"] for row in dataset])

    # partition by feature value
    parts = {}
    for row in dataset:
        v = row[feature]
        parts.setdefault(v, []).append(row)

    H_after = 0.0
    for rows in parts.values():
        w = len(rows) / N
        H_after += w * entropy([r["label"] for r in rows])

    return H_before - H_after


def majority_label(dataset):
    return Counter([e["label"] for e in dataset]).most_common(1)[0][0]

def learn_tree(dataset, max_depth=None, min_gain=0.0, depth=0):
    # pure node
    labels = [r["label"] for r in dataset]
    if len(set(labels)) == 1:
        return decision_tree(leaf=True, label=labels[0])

    # stop on depth or no features
    features = [f for f in dataset[0].keys() if f != "label"]
    if not features or (max_depth is not None and depth >= max_depth):
        return decision_tree(leaf=True, label=majority_label(dataset))

    # choose best feature by info gain
    bestF, bestG = None, float("-inf")
    for f in features:
        g = information_gain(dataset, f)
        if g > bestG:
            bestG, bestF = g, f

    if bestF is None or bestG <= min_gain:
        return decision_tree(leaf=True, label=majority_label(dataset))

    # create internal node; store majority label as fallback
    node = decision_tree(leaf=False, feature=bestF)
    # fall back:
    node.label = majority_label(dataset)

    # recurse per observed value
    values = sorted(set(r[bestF] for r in dataset))
    for v in values:
        subset = [r for r in dataset if r[bestF] == v]
        # subset is non-empty by construction, but keep the guard
        child = learn_tree(subset, max_depth=max_depth, min_gain=min_gain, depth=depth+1) \
                if subset else decision_tree(leaf=True, label=majority_label(dataset))

        node.add_child(v, child)

    return node
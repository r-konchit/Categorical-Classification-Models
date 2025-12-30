import random
from collections import defaultdict, Counter

from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
from math import log

from Naive_Bayes import Naive_Bayes  # <- import your class as you do today


def _fixed_classify(self, priors, cl_word_count, words):
    best_class, best_score = None, float("inf")
    for c in priors.keys():
        score = -log(priors[c])
        for w in words:
            score += -log(self.word_likelihood(self.class_word_count, c, w))
        if score < best_score:
            best_score, best_class = score, c
    return best_class


Naive_Bayes.classify = _fixed_classify

m = fetch_ucirepo(id=73)
X = m.data.features.copy()
y = m.data.targets.copy()

X['odor'] = X['odor'].astype(str)
y.iloc[:, 0] = y.iloc[:, 0].astype(str)

dataset = [{'odor': X.iloc[i]['odor'], 'label': y.iloc[i, 0]} for i in range(len(X))]
random.shuffle(dataset)
split = int(0.7 * len(dataset))
train, test = dataset[:split], dataset[split:]

class_priors = {}
class_counts = defaultdict(int)
class_word_count = defaultdict(Counter)


def to_tokens(row):
    return [f"odor={row['odor']}"]


def build_counts(data):
    class_priors, class_counts = {}, defaultdict(int)
    class_word_count = defaultdict(Counter)

    for ex in data:
        c = ex['label']
        class_counts[c] += 1
        for w in to_tokens(ex):
            class_word_count[c][w] += 1
    total = sum(class_counts.values())

    for c in class_counts:
        class_priors[c] = class_counts[c] / total if class_counts[c] > 0 else 1e-12
    return class_priors, class_counts, class_word_count


def evaluate(nb, data):
    correct, y_true, y_pred = 0, [], []
    for ex in data:
        pred = nb.classify(nb.class_priors, nb.class_word_count, to_tokens(ex))

        y_true.append(ex['label'])
        y_pred.append(pred)

        if pred == ex['label']:
            correct += 1
    return correct / len(data), y_true, y_pred


def confusion_bin(y_true, y_pred, pos_label):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p == pos_label)

    tn = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p != pos_label)

    fp = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p == pos_label)

    fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p != pos_label)

    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


train_dev, test = train_test_split(dataset, test_size=0.10, random_state=42)

y_td = [ex['label'] for ex in train_dev]
dr = 0.10 / (1.0 - 0.10)

train, dev = train_test_split(train_dev, test_size=dr, random_state=42)

cp, cc, cwc = build_counts(train)
best_alpha, best_acc = None, -1.0

print("Mushroom NB results:")

for alpha in [0.5, 1.0]:
    trynb = Naive_Bayes(cp, cc, cwc, {}, alpha=alpha)
    actual, idc, idcc= evaluate(trynb, dev)
    print(f"Dev accuracy (alpha={alpha}): {actual:.4f}")
    if actual > best_acc:
        best_acc, best_alpha = actual, alpha
print(f"Best alpha from dev: {best_alpha}")

cpf, cf, cwc = build_counts(train + dev)
final = Naive_Bayes(cpf, cf, cwc, {}, alpha=best_alpha)

test_acc, y_true, y_pred = evaluate(final, test)
print(f"Naive Bayes TEST accuracy (odor only): {test_acc:.4f}")
print("Naive Bayes TEST confusion (pos='p'):\n", confusion_bin(y_true, y_pred, pos_label='p'))

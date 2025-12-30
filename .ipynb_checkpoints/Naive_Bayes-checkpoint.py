# find prior prob of a class
import math

from sklearn.model_selection import train_test_split


# how many times a class happens and how to represent it
# class_priors = [] # set each to 0

# class_counts = []

# conditional probability of word happening given a document (class)
# class_word_count = [] # ['name of class' : counter]


# prob of the next word given the class : P(word is next word  | class)
# conditional_word_prob = []


# FIND THE PROBABILITY ON DEMAND: do laplace smoothing by imagning that it occured once such that u dont have zero prob

class Naive_Bayes:

    def __init__(self, class_priors, class_counts, class_word_count, conditional_word_prob, alpha = 1.0):
        self.class_priors = class_priors
        self.class_counts = class_counts
        self.class_word_count = class_word_count
        self.conditional_word_prob = conditional_word_prob
        self.alpha = alpha

    def load_data(self, infile):
        for line in infile:
            cls, text = line.strip().split("\t")
            words = text.split()

            for word in words:
                self.class_word_count[cls][word] += 1

        for clas in self.class_counts:
            self.class_priors[clas] = self.class_counts[clas] / sum(self.class_counts.values())

    # conditional probability of word happening given a document (class)

    # returns prob of work given class
    def word_likelihood(self, class_word_count, clas, word):
        # Laplace with GLOBAL vocabulary
        vocab = set()
        for cc in class_word_count:
            vocab.update(class_word_count[cc].keys())
        V = len(vocab) if vocab else 1
        count_w = class_word_count[clas][word]
        total = sum(class_word_count[clas].values())
        return (count_w + self.alpha) / (total + self.alpha * V)
        # likelihood of a word given a class

    def classify(self, priors, words):
        best_class, best_score = None, float("inf")
        for c in priors.keys():
            s = -math.log(priors[c])  # use same log base everywhere
            for w in words:
                s += -math.log(self.word_likelihood(self.class_word_count, c, w))
            if s < best_score:
                best_score, best_class = s, c
        return best_class

# Decision Tree and Naive Bayes Documentation

## Overview

This repository implements Decision Trees and Naive Bayes classifiers from scratch
and applies them to two categorical datasets:
- Congressional Voting Records
- Mushroom Classification

The goal is to demonstrate an understanding of probabilistic and tree based
classification.

## Decision_Tree.py 
A tree node

### add_child(self, feature_value, child):
Adds to a dictionary of features the value of the child if the node's feature is == feature_value

### decide(self, instance):
Recursively returns the child of the instance until there is no longer a child

### entropy(labels):
Returns 

### information_gain(dataset, feature):
    H(Y) - H(Y | X= feature)
Performs information gain of splitting on some feature

### learn_tree(dataset, max_depth=None, min_gain=0.0, depth=0):
This function recursively builds a DT. It finds the ideal feature to split on using
information_gain(). Its base case is if its labels are identical, when depth >= max_depth, and when it has reached min gain

## Naive_Bayes.py:

### load_data(file):
Just prepares the file data for a dictionary of the class and its frequencies

### word_likelihood(class_word_count, clas, word):
P(word∣class):
Implements Lapalce smoothing and returns the likelihood of a word appears in a class

### classify(priors, words):
Returns the class with the highest score

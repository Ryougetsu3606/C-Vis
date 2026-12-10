"""Avg@K diagnosis and curriculum allocation (paper Eqs. 1–4)."""

from collections import defaultdict
from math import exp

from .answers import matches
from .inference import solver_request

CATEGORIES = ("tabular", "statistical chart", "function plot", "perception and puzzles")
DIFFICULTIES = ("easy", "medium", "hard")


def probe(solver, cases, attempts, prompt):
    requests = [solver_request(case, prompt) for case in cases]
    hits, totals = defaultdict(int), defaultdict(int)
    for case, responses in zip(cases, solver.generate(requests, n=attempts)):
        category = case["category"]
        correct = sum(matches(response, case) for response in responses)
        for key in (category, (category, case["difficulty"])):
            hits[key] += correct
            totals[key] += len(responses)
    return {key: hits[key] / total for key, total in totals.items()}


def normalize(weights):
    total = sum(weights)
    return [weight / total for weight in weights] if total else [1 / len(weights)] * len(weights)


def allocate(accuracy, previous, budget, epsilon, direction):
    weakness = normalize([1 - accuracy[category] for category in CATEGORIES])
    targets = {}
    for category, weight in zip(CATEGORIES, weakness):
        topic_probability = epsilon / len(CATEGORIES) + (1 - epsilon) * weight
        change = accuracy[category] - previous[category] if previous is not None else 0
        accuracies = [accuracy[category, difficulty] for difficulty in DIFFICULTIES]
        uncertainty = normalize([score * (1 - score) for score in accuracies])
        tilted = normalize([weight * exp(coefficient * change) for weight, coefficient in zip(uncertainty, direction)])
        for difficulty, probability in zip(DIFFICULTIES, tilted):
            targets[category, difficulty] = budget * topic_probability * probability

    counts = {key: int(value) for key, value in targets.items()}
    fractional_order = sorted(targets, key=lambda key: targets[key] - counts[key], reverse=True)
    for key in fractional_order[:budget - sum(counts.values())]:
        counts[key] += 1
    return counts

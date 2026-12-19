"""How many adjacent pairs could any fixed binary map of discrete ratings get right?

The input is a square contingency table of previous and next symbols, pooled
over successful executions. The same row and column represent the same
combination of ratings. There are no episode identities or rating values here.
"""
from __future__ import annotations

from collections import Counter
from itertools import product

from grade_limit import require


def aggregate(pairs):
    edges = Counter((tuple(left), tuple(right)) for left, right in pairs)
    require(bool(edges))
    names = sorted({s for edge in edges for s in edge})
    return [[edges[a, b] for b in names] for a in names]


def result(matrix):
    """Maximize sum of w[i,j] * (1-x[i]) * x[j] by binary variable elimination.

    Each active table contains a score for every assignment of its variables.
    When eliminating v, combine all terms mentioning v and take the better of
    its two assignments for every assignment of the remaining neighbors.
    Only the number of neighbors controls the table size, not the total
    number of possible grading rules. We do not return a fitted rule.
    """
    n = len(matrix)
    require(0 < n <= 625 and all(len(row) == n for row in matrix))
    require(all(type(w) is int and w >= 0 for row in matrix for w in row))
    total = sum(map(sum, matrix))
    same = sum(row[i] for i, row in enumerate(matrix))
    require(total > 0)
    terms = []
    remaining = set()
    for i in range(n):
        for j in range(i):
            a, b = matrix[j][i], matrix[i][j]
            if a or b:
                terms.append(((j, i), {(0, 0): 0, (0, 1): a, (1, 0): b, (1, 1): 0}))
                remaining.update((j, i))
    width = optimum = 0
    while remaining:
        adjacency = {v: set() for v in remaining}
        for scope, _ in terms:
            for v in scope:
                adjacency[v].update(scope)
        vertex = min(remaining, key=lambda v: (len(adjacency[v]), v))
        others = tuple(sorted(adjacency[vertex] - {vertex}))
        require(len(others) <= 16)
        width = max(width, len(others))
        related = [(s, t) for s, t in terms if vertex in s]
        terms = [(s, t) for s, t in terms if vertex not in s]
        scores = {}
        for bits in product((0, 1), repeat=len(others)):
            labels = dict(zip(others, bits, strict=True))
            value = 0
            for flag in (0, 1):
                labels[vertex] = flag
                score = sum(table[tuple(labels[v] for v in scope)] for scope, table in related)
                value = max(value, score)
            scores[bits] = value
        if others:
            terms.append((others, scores))
        else:
            optimum += scores[()]
        remaining.remove(vertex)
    require(0 <= optimum <= total-same)
    return dict(symbols=n, pairs=total, identical=same, different=total-same, best=optimum, width=width)

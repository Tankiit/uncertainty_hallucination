"""Belief-function backends for question-specific interpretation frames."""
from collections import Counter
from itertools import product
from math import isclose, prod


def empirical_mass(focals):
    return {focal: count / len(focals) for focal, count in Counter(focals).items()}


def builtin_readings(labels, mass):
    if not mass:
        return {}
    return {
        label: {
            "belief": mass.get(frozenset({label}), 0.0),
            "split_mass": sum(weight / len(focal) for focal, weight in mass.items() if label in focal),
            "plausibility": sum(weight for focal, weight in mass.items() if label in focal),
        }
        for label in labels
    }


def evtools_backend():
    try:
        from evtools.dsvector import DSVector
    except ImportError as exc:
        raise ValueError("the evtools backend requires requirements-evtools.txt") from exc

    def readings(labels, mass):
        if not mass:
            return {}
        vector = DSVector.from_sparse(labels, mass)
        belief, plausibility, betp = vector.to_bel(), vector.to_pl(), vector.to_betp()
        return {
            label: {
                "belief": float(belief[frozenset({label})]),
                "split_mass": float(betp[index]),
                "plausibility": float(plausibility[frozenset({label})]),
            }
            for index, label in enumerate(labels)
        }

    return readings


def probly_checker(max_allocations):
    try:
        import numpy as np
        from probly.representation.credal_set.numpy import NumpyConvexCredalSet
        from probly.representation.distribution.numpy_categorical import NumpyProbabilityCategoricalDistribution
    except (ImportError, SyntaxError) as exc:
        raise ValueError("the Probly check requires Python 3.13+ and requirements-probly.txt") from exc

    def verify(labels, mass, readings):
        if not mass:
            return {"status": "no_valid_draws"}
        positions = {label: index for index, label in enumerate(labels)}
        choices = [tuple(sorted(positions[label] for label in focal)) for focal in mass]
        count = prod(map(len, choices))
        if count > max_allocations:
            return {"status": "allocation_limit", "allocations": count}

        # Each vertex assigns the entire mass of each distinct focal set to one reading.
        # The convex hull also contains the distributions that split a focal set's mass.
        vertices = np.zeros((count, len(labels)), dtype=float)
        for row, assignment in enumerate(product(*choices)):
            for position, weight in zip(assignment, mass.values()):
                vertices[row, position] += weight
        hull = NumpyConvexCredalSet(array=NumpyProbabilityCategoricalDistribution(vertices))
        lower, upper = hull.lower(), hull.upper()
        for index, label in enumerate(labels):
            if not (isclose(lower[index], readings[label]["belief"], abs_tol=1e-10)
                    and isclose(upper[index], readings[label]["plausibility"], abs_tol=1e-10)):
                raise ValueError(f"Probly bounds disagree with the mass function for reading {label!r}")
        return {"status": "passed", "allocations": count}

    return verify

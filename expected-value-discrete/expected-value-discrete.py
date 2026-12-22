def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    total = 0.0

    for outcome, probability in zip(x, p):
        total += outcome * probability

    return float(total)
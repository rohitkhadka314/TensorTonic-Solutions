import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    a = np.asarray(x, dtype = float)
    
    return 1 / (1 + np.exp(-a))
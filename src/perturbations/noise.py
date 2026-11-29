import numpy as np

def add_noise(signal, amount, rng=None):
    """
    Adds Gaussian white noise to the audio signal.
    
    Parameters:
    -----------
    signal : np.ndarray
        The input audio signal.
    amount : float
        Standard deviation of the Gaussian noise (noise intensity).
    rng : np.random.Generator, optional
        Generator to draw the noise from, for reproducible runs. Without it the
        global NumPy generator is used (unseeded unless the caller seeds it).
        
    Returns:
    --------
    np.ndarray
        The noisy audio signal.
    """
    noise = (rng if rng is not None else np.random).normal(0, amount, size=signal.shape)
    return signal + noise

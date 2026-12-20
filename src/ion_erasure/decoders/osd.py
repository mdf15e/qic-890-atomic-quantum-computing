"""Solve order-zero ordered statistics decoding using packed binary column elimination."""

import numpy as np


def osd_zero(syndrome: np.ndarray, llr: np.ndarray, masks: list[int], k: int) -> np.ndarray:
    """Solve on the first independent columns in increasing posterior log odds.

    Each mask carries H in the high bits and L in the low bits. Applying the same
    elimination steps to both computes the predicted logicals without a dense inverse.
    Once the syndrome has been eliminated all later basis coefficients are zero.
    """
    target = int.from_bytes(np.packbits(syndrome, bitorder="little").tobytes(), "little") << k
    pivots: dict[int, int] = {}
    for index in np.argsort(llr, kind="stable"):
        value = masks[index]
        while (pivot := value.bit_length()) > k:
            previous = pivots.get(pivot)
            if previous is None:
                pivots[pivot] = value
                break
            value ^= previous
        while (pivot := target.bit_length()) > k:
            previous = pivots.get(pivot)
            if previous is None:
                break
            target ^= previous
        if pivot <= k:
            return np.unpackbits(
                np.frombuffer(target.to_bytes((k + 7) // 8, "little"), dtype=np.uint8),
                bitorder="little",
                count=k,
            ).astype(bool)
    raise ValueError("syndrome outside detector column span")

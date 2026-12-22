"""viterbidec: tame the exponential path search with dynamic programming.

Two applications of one recurrence:

* :func:`viterbi_min_cost` / :func:`hmm_viterbi` -- generic trellis
  decoding (most likely state path under an HMM, in log domain).
* :class:`ConvCode` -- K=7 rate-1/2 convolutional encoding with
  hard-decision Viterbi decoding over the 64-state trellis.

Quick start::

    from viterbidec import ConvCode

    code = ConvCode()
    bits = [1, 0, 1, 1, 0, 0, 1, 0]
    assert code.decode(code.encode(bits)) == bits
"""
from .convolutional import ConvCode, binary_symmetric_channel, bit_error_rate
from .trellis import hmm_viterbi, viterbi_min_cost

__version__ = "0.1.0"

__all__ = [
    "viterbi_min_cost",
    "hmm_viterbi",
    "ConvCode",
    "binary_symmetric_channel",
    "bit_error_rate",
    "__version__",
]

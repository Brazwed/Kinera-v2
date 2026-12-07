"""Conta isolada aqui (nn.py).

Toda a matemática pesada passa por este módulo, para dar para trocar
o motor depois (Rust / C) sem espalhar NumPy pelo projeto.

TODO: Linear, softmax, loss e backward manual com NumPy.
"""

import numpy as np

__all__ = []

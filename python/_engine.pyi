import numpy as np
from numpy.typing import ArrayLike, NDArray

class Sequence:
    @property
    def length(self) -> int: ...
    @property
    def pages(self) -> int: ...
    @property
    def bytes(self) -> int: ...

class Input:
    def __init__(
        self,
        sequence: Sequence,
        tokens: list[int],
        all_logits: bool = ...,
        logits: bool = ...,
    ) -> None: ...

class Model:
    def __init__(
        self,
        directory: str,
        backend: str = ...,
        format: str = ...,
        group: int = ...,
        page_size: int = ...,
        tiled: bool = ...,
    ) -> None: ...
    def sequence(self) -> Sequence: ...
    @property
    def vocab(self) -> int: ...
    @property
    def eos(self) -> int: ...
    @property
    def context(self) -> int: ...
    @property
    def weight_bytes(self) -> int: ...
    def step(self, batch: list[Input]) -> list[NDArray[np.float32]]: ...

class Operators:
    def __init__(self, backend: str = ...) -> None: ...
    def norm(
        self, x: ArrayLike, weight: ArrayLike, epsilon: float
    ) -> NDArray[np.float32]: ...
    def rope(
        self, x: ArrayLike, dim: int, position: int, theta: float
    ) -> NDArray[np.float32]: ...
    def softmax(self, x: ArrayLike) -> NDArray[np.float32]: ...
    def attention(
        self,
        q: ArrayLike,
        k: ArrayLike,
        v: ArrayLike,
        kv_heads: int,
        dim: int,
        tiled: bool,
    ) -> NDArray[np.float32]: ...
    def linear(
        self,
        x: ArrayLike,
        weights: ArrayLike,
        bias: ArrayLike,
        format: str,
        group: int,
    ) -> NDArray[np.float32]: ...

def _launch_rms_norm(
    x: int,
    weight: int,
    output: int,
    rows: int,
    cols: int,
    epsilon: float,
    stream: int,
) -> None: ...

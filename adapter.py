
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

                                                                             
                                                            
                                                                             
try:
    from rsuq.core.signals import credal_width as _credal_width                 
    RSUQ_LIB = True
except Exception:                                                                    
    RSUQ_LIB = False

    def _credal_width(m: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        sizes = np.asarray(sizes, dtype=float)
        return (np.asarray(m, dtype=float) * (1.0 - 1.0 / sizes)).sum(axis=-1)


def credal_width(m: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    return _credal_width(m, sizes)


if not RSUQ_LIB:
    _W = "!" * 78
    print(f"\n{_W}\n!! RSUQ LIBRARY NOT FOUND — running STUB credal_width.\n"
          f"!! Results from this run are NOT paper-grade. Install rsuq or\n"
          f"!! re-run inside the rsuq repo before reporting numbers.\n{_W}\n")


                                                                             
                                    
                                                                             
@dataclass
class Cell:
    h: np.ndarray
    conf: np.ndarray
    err: np.ndarray
    name: str
    has_raw: bool = False


                                                                             
                                                               
                                                                             
def load_cell(cache_path: str) -> Cell:
    raise NotImplementedError("bind to your cache loader; return a Cell")


def build_frame(h: np.ndarray, K: int, seed: int):
    raise NotImplementedError("bind to your frame builder; disjoint partition")


def mass_head(h: np.ndarray, frame, mode: str, seed: int, tau: float = 1.0) -> np.ndarray:
    raise NotImplementedError("bind to your mass head; respect the two modes")


def frame_sizes(frame) -> np.ndarray:
    return np.asarray(frame.sizes, dtype=float)

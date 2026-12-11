"""The teammates' code this model is assembled from, imported from their contribution folders (not copied).

  tgmrf.model                     thanhphan (2670371): Student-t noise model and the exact variational EM step
  graph.trend_projected_laplacian Thái Ngọc Rạng (2570785): K = L - L P (P^T L P)^+ P^T L, the Laplacian with the
                                  planar trend span{1, xi, eta} removed (the K of STAR-GSR)
Rạng's package is called graph_signal_recovery, like Khoa's, so only its graph.py is loaded, under a private name.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

CONTRIB = Path(__file__).resolve().parents[3]
TGMRF_SRC = CONTRIB / "2670371_thanhphan" / "src"
RANG_GRAPH = CONTRIB / "2570785_thaingocrang" / "src" / "graph_signal_recovery" / "graph.py"


def _tgmrf():
    if "tgmrf" not in sys.modules and str(TGMRF_SRC) not in sys.path:
        sys.path.insert(0, str(TGMRF_SRC))
    return importlib.import_module("tgmrf")


def _rang_graph():
    name = "hybrid_gsr._rang_graph"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RANG_GRAPH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tgmrf = _tgmrf()
tgmrf_model = importlib.import_module("tgmrf.model")
tgmrf_data = importlib.import_module("tgmrf.data")
trend_projected_laplacian = _rang_graph().trend_projected_laplacian

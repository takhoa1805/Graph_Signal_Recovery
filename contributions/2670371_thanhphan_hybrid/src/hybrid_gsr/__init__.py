"""TK-GMRF: Student-t noise (T-GMRF) + trend-free Laplacian penalty K (STAR-GSR) + per-case empirical Bayes
centred at the smoothing level chosen on TRAIN (Khoa's rule). Hybrid of the group's models, MSSV 2670371."""
from ._deps import tgmrf_data as _data
from .model import (DEFAULT_NU, DEFAULT_PENALTY, DEFAULT_PRIOR_CENTRE, DEFAULT_PRIOR_SD, PENALTIES, Fit, fit,
                    fit_case, fit_q, penalty)

Case, load_case, load_cases = _data.Case, _data.load_case, _data.load_cases

__all__ = ["Case", "Fit", "fit", "fit_case", "fit_q", "penalty", "load_case", "load_cases", "PENALTIES",
           "DEFAULT_PENALTY", "DEFAULT_NU", "DEFAULT_PRIOR_CENTRE", "DEFAULT_PRIOR_SD"]

"""T-GMRF: Student-t noise + graph (GMRF) prior, hyperparameters by variational EM (MSSV 2670371)."""
from .data import Case, laplacian, load_case, load_cases
from .model import Fit, fit, fit_case, log_marginal_gaussian

__all__ = ["Case", "Fit", "fit", "fit_case", "laplacian", "load_case", "load_cases", "log_marginal_gaussian"]

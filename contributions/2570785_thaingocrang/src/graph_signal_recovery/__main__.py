"""CLI: khôi phục tín hiệu và (tùy chọn) xuất CSV nộp bài.

    python -m graph_signal_recovery --group MSSV_DAI_DIEN [MSSV ...] [--model STAR]
        [--cases assignment/public_cases.json] [--mapping modulo] [--out submission]

Không có ``--out`` thì chỉ in kết quả, không ghi file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import MAPPINGS, get_problem
from .pipeline import MODELS, recover_problem
from .submission import check_group, read_submission, save_submission

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="graph_signal_recovery", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", required=True, help="MSSV nhóm, đại diện đứng đầu")
    ap.add_argument("--cases", default=str(ROOT.parents[1] / "assignment" / "public_cases.json"))
    ap.add_argument("--mapping", choices=MAPPINGS, default="modulo")
    ap.add_argument("--model", choices=MODELS, default="STAR")
    ap.add_argument("--out", default=None, help="Thư mục ghi submission_<MSSV>.csv")
    args = ap.parse_args(argv)

    try:
        rep, ids = check_group(args.group)
        problem = get_problem(rep, args.cases, mapping=args.mapping)
        result = recover_problem(problem, args.model)
    except (ValueError, KeyError, TypeError, OverflowError, OSError, RuntimeError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2
    if not result.converged:
        print(f"Lỗi: bộ giải {args.model} chưa đạt điều kiện tối ưu (kkt={result.info.get('kkt')})",
              file=sys.stderr)
        return 3
    summary = dict(representative=rep, group=ids, case_id=problem.case_id, n=problem.n,
                   edges=problem.G.number_of_edges(), model=args.model, params=result.params,
                   kkt=result.info.get("kkt"), sigma_hat=result.info.get("sigma_hat"),
                   trimmed_loo_rmse=result.info.get("trimmed_loo_rmse"),
                   rms_change_from_y=float(np.sqrt(np.mean((result.x_hat - problem.y) ** 2))))
    if args.out:
        path = save_submission(result.x_hat, ids, rep, args.out, n_expected=problem.n)
        read_submission(path, n_expected=problem.n, group_mssvs=ids)
        summary["csv"] = str(path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

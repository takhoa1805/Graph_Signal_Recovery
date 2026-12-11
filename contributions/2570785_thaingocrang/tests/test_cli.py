"""Ca biên cho CLI ``python -m graph_signal_recovery``.

Kỳ vọng: mã 0 + JSON tóm tắt khi hợp lệ; ``--out`` ghi CSV đúng Mục VIII đọc lại được;
nhóm trùng/không hợp lệ, MSSV không có (direct), file đề thiếu/hỏng -> mã khác 0, thông báo
lỗi trên stderr, không traceback và không ghi file.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from graph_signal_recovery.__main__ import main
from graph_signal_recovery.data import get_problem
from graph_signal_recovery.pipeline import recover_problem
from graph_signal_recovery.submission import read_submission

ROOT = Path(__file__).resolve().parents[1]
GROUP = ["20260001", "20260002", "20260003"]


def _run(capsys, argv):
    code = main(argv)
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("model", ["RAW", "M1", "M1_uniform", "M2", "M3", "M4"])
def test_cli_fixed_models_print_json(capsys, model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, err = _run(capsys, ["--group", *GROUP, "--model", model])
    assert code == 0, err
    summary = json.loads(out)
    assert summary["representative"] == "20260001"
    assert summary["group"] == GROUP
    assert summary["case_id"] == "20260001"
    assert summary["n"] == 32
    assert summary["model"] == model
    assert summary["edges"] == get_problem("20260001", ROOT.parents[1] / "assignment" / "public_cases.json").G.number_of_edges()
    assert "csv" not in summary
    assert list(tmp_path.iterdir()) == []         # không --out thì không ghi file


def test_cli_out_writes_valid_csv_matching_recover(capsys, tmp_path):
    code, out, err = _run(capsys, ["--group", *GROUP, "--model", "M1", "--out", str(tmp_path / "sub")])
    assert code == 0, err
    summary = json.loads(out)
    path = Path(summary["csv"])
    assert path.name == "submission_20260001.csv" and path.is_file()
    rep, group, x = read_submission(path, n_expected=32, group_mssvs=GROUP)
    p = get_problem("20260001", ROOT.parents[1] / "assignment" / "public_cases.json")
    np.testing.assert_allclose(x, recover_problem(p, "M1").x_hat, atol=5e-11)
    assert summary["rms_change_from_y"] == pytest.approx(float(np.sqrt(np.mean((x - p.y) ** 2))), abs=1e-9)


def test_cli_default_star_with_out(capsys, tmp_path):
    code, out, err = _run(capsys, ["--group", "20260007", "20260001", "--out", str(tmp_path)])
    assert code == 0, err
    summary = json.loads(out)
    assert summary["model"] == "STAR"
    assert summary["case_id"] == "20260007"
    assert set(summary["params"]) == {"lam", "delta", "gamma"}
    assert summary["sigma_hat"] > 0
    rep, group, x = read_submission(summary["csv"], n_expected=32, group_mssvs=["20260007", "20260001"])
    assert rep == "20260007" and x.size == 32 and np.isfinite(x).all()


def test_cli_modulo_unknown_id(capsys):
    code, out, err = _run(capsys, ["--group", "20260150", "--model", "M1"])
    assert code == 0, err
    assert json.loads(out)["case_id"] == "20260051"        # sorted_ids[20260150 % 100] = sorted_ids[50]


def test_cli_leading_zero_kept(capsys, tmp_path):
    code, out, err = _run(capsys, ["--group", "020260001", "--model", "M1", "--out", str(tmp_path)])
    assert code == 0, err
    summary = json.loads(out)
    assert summary["representative"] == "020260001"
    assert Path(summary["csv"]).name == "submission_020260001.csv"


@pytest.mark.parametrize("group", [["20260001", "20260001"], ["20260001", " 20260001"], ["20260001", "a|b"],
                                   ["20260001", "a,b"], [""], ["   "], ["20260001", "a b"]])
def test_cli_bad_group_nonzero_and_no_file(capsys, tmp_path, group):
    code, out, err = _run(capsys, ["--group", *group, "--model", "M1", "--out", str(tmp_path / "o")])
    assert code != 0
    assert "Lỗi" in err
    assert out == ""
    assert not (tmp_path / "o").exists()


def test_cli_direct_mapping_unknown_id(capsys):
    code, out, err = _run(capsys, ["--group", "99999999", "--mapping", "direct", "--model", "M1"])
    assert code != 0 and "Lỗi" in err and out == ""


def test_cli_direct_mapping_known_id(capsys):
    code, out, err = _run(capsys, ["--group", "20260042", "--mapping", "direct", "--model", "M1"])
    assert code == 0 and json.loads(out)["case_id"] == "20260042"


def test_cli_missing_cases_file(capsys, tmp_path):
    code, out, err = _run(capsys, ["--group", "20260001", "--cases", str(tmp_path / "nope.json"), "--model", "M1"])
    assert code != 0 and "Lỗi" in err


def test_cli_invalid_cases_json(capsys, tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("{not json", encoding="utf-8")
    code, out, err = _run(capsys, ["--group", "20260001", "--cases", str(f), "--model", "M1"])
    assert code != 0 and "Lỗi" in err


def test_cli_disconnected_case(capsys, tmp_path):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"cases": {"1": {"positions": [[0, 0], [1, 0], [0, 1]], "edges": [[0, 1, 1.0]],
                                             "y": [1.0, 2.0, 3.0]}}}), encoding="utf-8")
    code, out, err = _run(capsys, ["--group", "1", "--cases", str(f), "--model", "M1"])
    assert code != 0 and "Lỗi" in err


def test_cli_corrupt_numeric_case_reports_error_not_traceback(capsys, tmp_path):
    """Số nguyên JSON quá lớn (không đổi được sang float) là dữ liệu đề hỏng: CLI phải trả mã lỗi
    (như các lỗi dữ liệu khác) thay vì để OverflowError thoát ra."""
    f = tmp_path / "bad.json"
    f.write_text('{"cases": {"1": {"positions": [[0,0],[1,0]], "edges": [[0,1,1.0]], "y": [1' + "0" * 400 + ', 2.0]}}}',
                 encoding="utf-8")
    code, out, err = _run(capsys, ["--group", "1", "--cases", str(f), "--model", "M1"])
    assert code != 0 and "Lỗi" in err


@pytest.mark.parametrize("argv", [[], ["--model", "M1"], ["--group"], ["--group", "1", "--model", "M9"],
                                  ["--group", "1", "--mapping", "hash"]])
def test_cli_argparse_errors_exit_2(capsys, argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_cli_subprocess_module_entry(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "-m", "graph_signal_recovery", "--group", "20260003", "--model", "M4",
                           "--out", str(tmp_path)], capture_output=True, text=True, encoding="utf-8", env=env,
                          cwd=str(tmp_path), timeout=120)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["case_id"] == "20260003"
    read_submission(tmp_path / "submission_20260003.csv", n_expected=32, group_mssvs=["20260003"])


def test_cli_subprocess_bad_group_exit_code(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "-m", "graph_signal_recovery", "--group", "1", "1", "--model", "M1"],
                          capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(tmp_path), timeout=120)
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr

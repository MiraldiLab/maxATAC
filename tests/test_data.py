import pytest

from maxatac.analyses import data


def _data_dir(tmp_path, legacy_models=False):
    data_dir = tmp_path / "data"
    (data_dir / "models-v2" / "CTCF").mkdir(parents=True)
    (data_dir / "models-v2" / "CTCF" / "CTCF_poissonnll_100_epochs_84.h5").touch()

    if legacy_models:
        (data_dir / "models" / "CTCF").mkdir(parents=True)
        (data_dir / "models" / "CTCF" / "CTCF_binary_revcomp99_fullModel_RR0_95.h5").touch()

    return str(data_dir)


def _answer(monkeypatch, reply):
    """Simulate a terminal and record the question asked"""
    asked = []
    monkeypatch.setattr(data.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda question: asked.append(question) or reply)
    return asked


@pytest.mark.parametrize("reply, expected", [("y", True), ("yes", True), ("n", False), ("", False)])
def test_overwrite_question(tmp_path, monkeypatch, reply, expected):
    data_dir = _data_dir(tmp_path)
    asked = _answer(monkeypatch, reply)

    assert data.confirm_overwrite(data_dir, assume_yes=False) is expected
    assert asked == [f"\nThe download will overwrite {data_dir}. Continue? [y/N] "]


def test_yes_flag_skips_the_question(tmp_path, monkeypatch):
    asked = _answer(monkeypatch, "n")

    assert data.confirm_overwrite(_data_dir(tmp_path), assume_yes=True) is True
    assert asked == []


def test_no_terminal_requires_yes(tmp_path, monkeypatch):
    monkeypatch.setattr(data.sys.stdin, "isatty", lambda: False, raising=False)

    with pytest.raises(RuntimeError, match="would be overwritten.*--yes"):
        data.confirm_overwrite(_data_dir(tmp_path), assume_yes=False)


def test_existing_data_lists_each_models_folder(tmp_path):
    summary = data.describe_existing_data(_data_dir(tmp_path, legacy_models=True))

    assert "models-v2/ (v2): 1 .h5 files for 1 TFs" in summary
    assert "models/ (no longer used): 1 .h5 files for 1 TFs" in summary

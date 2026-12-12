import pytest

from params import Params, read_command_line_params


def test_defaults():
    assert read_command_line_params([]) == Params(6000, 1000, [28, 14, 7, 4, 2, 1], 0, False)


def test_custom_defaults():
    p = read_command_line_params([], cell_sizes=[28, 14], seed=3)
    assert p.cell_sizes == [28, 14] and p.seed == 3


def test_override():
    p = read_command_line_params(
        ["--n-train", "100", "--n-test", "all", "--cell-sizes", "7", "4", "--seed", "5", "--show-incorrect"]
    )
    assert p == Params(100, None, [7, 4], 5, True)


def test_show_incorrect_switch():
    assert read_command_line_params([], show_incorrect=True).show_incorrect is True
    assert read_command_line_params(["--no-show-incorrect"], show_incorrect=True).show_incorrect is False


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_bad_count(bad):
    with pytest.raises(SystemExit):
        read_command_line_params(["--n-train", bad])

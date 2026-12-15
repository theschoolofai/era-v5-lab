"""--qualify, --native-route, --receipt and --capability act for a role. Without --role the preflight used to run the source scan only, skip what
they ask for and still say ok; now it refuses, as it already does for --native-route without --qualify."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
import preflight as pf


@pytest.mark.parametrize("flags", [["--qualify"], ["--qualify", "--native-route"], ["--receipt", "{tmp}/receipt.json"], ["--capability", "dedup"]],
                         ids=["qualify", "qualify-native-route", "receipt", "capability"])
def test_a_flag_for_a_role_without_role_is_refused(flags, tmp_path, capsys):
    args = [f.format(tmp=tmp_path) for f in flags]
    assert pf.main(args) == 1
    out = capsys.readouterr()
    assert "need --role" in out.err and out.out == ""
    assert not (tmp_path / "receipt.json").exists()


def test_native_route_without_qualify_keeps_its_own_refusal(capsys):
    assert pf.main(["--native-route", "--role", "trainer"]) == 1
    assert "--native-route needs --qualify" in capsys.readouterr().err

from pathlib import Path

import pytest
import toml

from fitting.settings import (
    FileClassifier,
    Settings,
    chain_stem,
    check_chain_collisions,
    data_jobs,
    find_data_files,
)
from fitting.utilfuncs import warn_if_chain_exists

BASE_CONFIG = """
[run]
ncores = 1
nit = 10
burn_in = 10
nwalkers = 8
do_plot = false
overwrite = true
[cosmology]
model = "lcdm"
is_flat = true
[cosmology.lcdm]
h = 1.0
Om0 = 0.31
Ode0 = 0.69
Tcmb0 = 0.0
Ob0 = 0.0
m_nu = 0.0
[data]
folder = "lensing/results/"
[chain]
folder = "fitting/results/"
sample = ""
[fit]
cov_mode = "full"
observables = ["delta_sigma"]
models = ["HSW"]
pos_dist = "uniform"
seed = 0
discardp = 0.4
moves = []
"""


def pname(gravity="GR", rv="13-30", z="010-035", vt="R", label="thr09_q0311"):
    return f"lensing_{gravity}_{label}_N15_Rv{rv}_z{z}_type{vt}_binlin_map.fits"


def touch(folder, name):
    p = Path(folder) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return p


def write_config(tmp_path, **data):
    cfg = toml.loads(BASE_CONFIG)
    cfg["data"].update(data)
    out = tmp_path / "config.toml"
    out.write_text(toml.dumps(cfg))
    return out


# ---- FileClassifier.from_name ----


def test_from_name_matches_positional_constructor():
    name = pname()
    new = FileClassifier.from_name(name)
    old = FileClassifier(*name.split("_"))
    assert vars(new) == vars(old)
    assert (new.gravity, new.rv_range, new.z_range, new.voidtype) == ("GR", "Rv13-30", "z010-035", "R")


def test_from_name_label_with_underscores():
    fc = FileClassifier.from_name(pname(label="thr09_quantile031126_test"))
    assert (fc.threshold, fc.label) == ("thr09", "quantile031126_test")
    assert (fc.nbins, fc.rv_range, fc.voidtype, fc.sourcemode) == ("N15", "Rv13-30", "R", "map")
    # negative control: the positional parser cannot read it
    with pytest.raises(TypeError):
        FileClassifier(*pname(label="thr09_quantile031126_test").split("_"))


def test_from_name_accepts_a_full_path():
    assert FileClassifier.from_name("/a/b/" + pname()).gravity == "GR"


@pytest.mark.parametrize(
    "bad",
    [
        "lensing_GR_thr09_q_N15_z010-035_typeR_binlin_map.fits",  # no Rv
        "lensing_GR_thr09_q_N15_Rv1-2_Rv3-4_z010-035_typeR_binlin_map.fits",  # two Rv
        "lensing_GR_thr09_q_Rv1-2_z010-035_typeR_binlin_map.fits",  # no N<nbins>
        "lensing_GR_thr09_q_N15_Rv1-2_z010-035_typeR_binlin_extra_map.fits",  # extra field
        "lensing_GR_N15_Rv1-2_z010-035_typeR_binlin_map.fits",  # no label
    ],
)
def test_from_name_bad_names_name_the_file(bad):
    with pytest.raises(ValueError, match="cannot classify"):
        FileClassifier.from_name(bad)


# ---- find_data_files ----


def test_pattern_mode_finds_files_with_real_paths(tmp_path):
    a = touch(tmp_path, pname(gravity="GR"))
    b = touch(tmp_path / "sub", pname(gravity="GR", rv="05-09"))
    touch(tmp_path, pname(gravity="MG"))
    found = find_data_files(tmp_path, label="GR_thr09")
    assert sorted(found) == sorted([a, b])
    assert all(p.is_file() for p in found)  # the subfolder path is the real one


def test_pattern_mode_no_match(tmp_path):
    touch(tmp_path, pname())
    with pytest.raises(FileNotFoundError):
        find_data_files(tmp_path, label="nothing_here")


def test_list_mode_relative_and_absolute(tmp_path):
    here = tmp_path / "here"
    elsewhere = tmp_path / "elsewhere"
    touch(here, pname(gravity="GR"))
    other = touch(elsewhere, pname(gravity="MG"))
    found = find_data_files(here, files=[pname(gravity="GR"), str(other)])
    assert found == [here / pname(gravity="GR"), other]


def test_list_mode_only_the_listed_files(tmp_path):
    touch(tmp_path, pname(rv="05-09"))
    keep = touch(tmp_path, pname(rv="13-30"))
    assert find_data_files(tmp_path, files=[keep.name]) == [keep]


def test_list_mode_reports_all_missing_files(tmp_path):
    touch(tmp_path, pname(rv="13-30"))
    with pytest.raises(FileNotFoundError) as e:
        find_data_files(tmp_path, files=[pname(rv="13-30"), pname(rv="01-02"), pname(rv="03-04")])
    assert "Rv01-02" in str(e.value) and "Rv03-04" in str(e.value)


def test_list_mode_rejects_repeated_files(tmp_path):
    p = touch(tmp_path, pname())
    with pytest.raises(ValueError, match="more than once"):
        find_data_files(tmp_path, files=[p.name, str(p)])


def test_find_requires_exactly_one_selection(tmp_path):
    p = touch(tmp_path, pname())
    with pytest.raises(ValueError):
        find_data_files(tmp_path, label="thr09", files=[p.name])
    with pytest.raises(ValueError):
        find_data_files(tmp_path)


def test_unclassifiable_file_is_named(tmp_path):
    touch(tmp_path, "profile_without_fields.fits")
    with pytest.raises(ValueError, match="profile_without_fields"):
        find_data_files(tmp_path, files=["profile_without_fields.fits"])


# ---- Settings: exclusivity and --files ----


def test_settings_label_only(tmp_path):
    cfg = Settings(write_config(tmp_path, label="thr09"))
    assert cfg.data["label"] == "thr09" and cfg.data["files"] is None


def test_settings_files_only(tmp_path):
    cfg = Settings(write_config(tmp_path, files=["a.fits"]))
    assert cfg.data["label"] is None and cfg.data["files"] == ["a.fits"]


@pytest.mark.parametrize(
    "data",
    [
        dict(label="thr09", files=["a.fits"]),  # both
        dict(),  # neither
        dict(files=[]),  # empty list
        dict(files=["a.fits", 3]),  # not names
        dict(label=""),
    ],
)
def test_settings_selection_errors(tmp_path, data):
    with pytest.raises(ValueError):
        Settings(write_config(tmp_path, **data))


def test_cli_files_replace_the_label(tmp_path):
    cfg = Settings(write_config(tmp_path, label="thr09"))
    cfg.apply_cli_files(["x.fits", "y.fits"])
    assert cfg.data["label"] is None
    assert cfg.data["files"] == ["x.fits", "y.fits"]
    assert cfg.data_source == "--files"


def test_cli_files_replace_the_config_list(tmp_path):
    cfg = Settings(write_config(tmp_path, files=["a.fits"]))
    cfg.apply_cli_files(["x.fits"])
    assert cfg.data["files"] == ["x.fits"]


def test_cli_files_empty_is_an_error(tmp_path):
    cfg = Settings(write_config(tmp_path, label="thr09"))
    with pytest.raises(ValueError):
        cfg.apply_cli_files([])


# ---- jobs, chain names and collisions ----


def test_jobs_order_is_z_then_rv_then_type(tmp_path):
    names = [
        pname(z="035-060", rv="05-09", vt=vt) for vt in ("R", "S", "mixed")
    ] + [
        pname(z="010-035", rv="13-30", vt="R"),
        pname(z="010-035", rv="05-09", vt="R"),
        pname(z="010-035", rv="05-09", vt="mixed"),
    ]
    paths = [touch(tmp_path, n) for n in names]
    got = [
        (fc.z_range, fc.rv_range, fc.voidtype) for fc, _ in data_jobs(paths)
    ]
    assert got == [
        ("z010-035", "Rv05-09", "mixed"),
        ("z010-035", "Rv05-09", "R"),
        ("z010-035", "Rv13-30", "R"),
        ("z035-060", "Rv05-09", "mixed"),
        ("z035-060", "Rv05-09", "S"),
        ("z035-060", "Rv05-09", "R"),
    ]


def test_chain_stem_skips_empty_sample():
    fc = FileClassifier.from_name(pname())
    assert chain_stem("", fc) == "fitting_Rv13-30_z010-035_typeR"
    assert chain_stem("GR", fc) == "fitting_GR_Rv13-30_z010-035_typeR"


def test_gr_mg_collision_is_an_error(tmp_path):
    paths = [touch(tmp_path, pname(gravity=g)) for g in ("GR", "MG")]
    jobs = data_jobs(paths)
    with pytest.raises(ValueError, match="same chain file"):
        check_chain_collisions(jobs, "")
    # a different sample name per run avoids it
    check_chain_collisions(data_jobs(paths[:1]), "GR")


def test_collision_check_is_what_stops_the_overwrite(tmp_path):
    # without the check, both files map to one chain: the second overwrites the first
    paths = [touch(tmp_path, pname(gravity=g)) for g in ("GR", "MG")]
    stems = [chain_stem("", fc) for fc, _ in data_jobs(paths)]
    assert stems[0] == stems[1]


# ---- warning when the chain file exists ----


def test_warning_when_chain_file_exists(tmp_path, capsys):
    chain = touch(tmp_path, "fitting_Rv13-30_z010-035_typeR.hdf5")
    warn_if_chain_exists(chain, "P13/joint/block")
    out = capsys.readouterr().out
    assert "WARNING" in out and "P13/joint/block" in out and chain.name in out


def test_no_warning_for_a_new_chain_file(tmp_path, capsys):
    warn_if_chain_exists(tmp_path / "new.hdf5", "P13/joint/block")
    assert capsys.readouterr().out == ""

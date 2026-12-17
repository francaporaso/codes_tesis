import re
import numpy as np
import toml
from pathlib import Path

from fitting.constants import get_cosmo


def parse_cosmoargs(cosmo_cfg):
    model = cosmo_cfg.get("model", "lcdm").lower()
    if model not in ["lcdm", "wcdm", "w0wacdm"]:
        raise ValueError(f"invalid model, got {model!r}.")

    params = cosmo_cfg[model]
    params.update({"model": model, "is_flat": cosmo_cfg["is_flat"]})

    return params


# for reading and autoclassify files
class FileClassifier:
    def __init__(
        self,
        prefix,
        gravity,
        threshold,
        label,
        nbins,
        rv_range,
        z_range,
        voidtype,
        binning,
        sourcemode,
    ):
        self.prefix = prefix
        self.gravity = gravity
        self.threshold = threshold
        self.label = label
        self.nbins = nbins
        self.rv_range = rv_range
        self.z_range = z_range
        self.voidtype = voidtype
        self.binning = binning
        self.sourcemode = sourcemode

        self.filename = "_".join(
            [
                prefix,
                gravity,
                threshold,
                label,
                nbins,
                rv_range,
                z_range,
                voidtype,
                binning,
                sourcemode,
            ]
        )

        self.clear_type()
        self.clear_sourcemode()

    @classmethod
    def from_name(cls, name):
        """FileClassifier of a profile file name, with the fields found by their
        prefix instead of their position, so the label can have any number of '_':

            prefix_gravity_threshold_<label...>_N<nbins>_Rv..._z..._type..._bin..._<mode>.fits
        """
        name = Path(name).name
        parts = name.split("_")
        nbins = [k for k, p in enumerate(parts[:-1]) if re.fullmatch(r"N\d+", p)]
        if not nbins or nbins[-1] < 4:
            raise ValueError(
                f"cannot classify {name!r}: expected "
                "prefix_gravity_threshold_label_N<nbins>_Rv*_z*_type*_bin*_mode.fits"
            )
        i = nbins[-1]
        tail = parts[i + 1 :]
        fields = []
        for pre in ("Rv", "z", "type", "bin"):
            hits = [p for p in tail[:-1] if p.startswith(pre)]
            if len(hits) != 1:
                raise ValueError(
                    f"cannot classify {name!r}: expected one field starting with "
                    f"{pre!r} after {parts[i]!r}, found {len(hits)}"
                )
            fields.append(hits[0])
        if len(tail) != len(fields) + 1:
            raise ValueError(
                f"cannot classify {name!r}: unexpected fields after {parts[i]!r}: {tail}"
            )
        return cls(parts[0], parts[1], parts[2], "_".join(parts[3:i]), parts[i], *fields, parts[-1])

    def clear_type(self):
        self.voidtype = self.voidtype.removeprefix("type")

    def clear_sourcemode(self):
        self.sourcemode = self.sourcemode.removesuffix(".fits")


def check_data_selection(label, files):
    """[data] takes `label` (pattern) or `files` (list of names), never both"""
    if label is not None and files is not None:
        raise ValueError("[data] 'label' and 'files' are mutually exclusive: give only one")
    if label is None and files is None:
        raise ValueError("[data] needs one of 'label' (pattern) or 'files' (list of names)")
    if label is not None and not (isinstance(label, str) and label):
        raise ValueError(f"[data] 'label' must be a non-empty string, got {label!r}")
    if files is not None and not (
        isinstance(files, (list, tuple))
        and len(files) > 0
        and all(isinstance(f, str) and f for f in files)
    ):
        raise ValueError(f"[data] 'files' must be a non-empty list of file names, got {files!r}")


def find_data_files(folder, label=None, files=None):
    """Profile files to fit, as paths. Exactly one of:

    label: every file of `folder` (and its subfolders) with `label` in its name
    files: the listed names, relative to `folder` or absolute
    """
    check_data_selection(label, files)
    folder = Path(folder).expanduser()

    if files is None:
        paths = sorted(p for p in folder.rglob(f"*{label}*") if p.is_file())
        if not paths:
            raise FileNotFoundError(f"no files with '{label}' in their name in {folder}")
    else:
        # an absolute name replaces the folder
        paths = [folder / Path(f).expanduser() for f in files]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("data files not found:\n  " + "\n  ".join(missing))
        resolved = [p.resolve() for p in paths]
        repeated = sorted({str(p) for p in resolved if resolved.count(p) > 1})
        if repeated:
            raise ValueError("data files listed more than once:\n  " + "\n  ".join(repeated))

    for p in paths:
        FileClassifier.from_name(p.name)
    return paths


def data_jobs(paths):
    """[(FileClassifier, path)] ordered by z, then Rv, then void type (mixed, S, R)"""
    jobs = [(FileClassifier.from_name(p.name), p) for p in paths]
    # stable sorts, from the least to the most significant key
    jobs.sort(key=lambda j: j[0].voidtype, reverse=True)
    jobs.sort(key=lambda j: j[0].rv_range[2:])
    jobs.sort(key=lambda j: j[0].z_range[1:])
    return jobs


def chain_stem(sample, fc):
    """name (without extension) of the chain file of the profile `fc`"""
    # rv_range and z_range already carry their 'Rv'/'z' prefix
    return "_".join(
        s for s in ("fitting", sample, fc.rv_range, fc.z_range, f"type{fc.voidtype}") if s
    )


def check_chain_collisions(jobs, sample):
    """Stops if two files of the run would write to the same chain file (for example GR and
    MG with an empty [chain] sample): one would silently overwrite the other"""
    stems = {}
    for fc, path in jobs:
        stems.setdefault(chain_stem(sample, fc), []).append(path)
    clashes = {k: v for k, v in stems.items() if len(v) > 1}
    if clashes:
        lines = [f"  {k}.hdf5 <- " + ", ".join(p.name for p in v) for k, v in clashes.items()]
        raise ValueError(
            "several data files write to the same chain file:\n"
            + "\n".join(lines)
            + "\nuse a different [chain] sample for each run, or fit them in separate runs"
        )


class Settings:
    def __init__(self, configfile):

        cfg = toml.load(configfile)

        self.data: dict = {
            "folder": cfg["data"]["folder"],
            "label": cfg["data"].get("label"),
            "files": cfg["data"].get("files"),
        }
        check_data_selection(self.data["label"], self.data["files"])
        self.data_source: str = "config"
        self.chain: dict = {
            "folder": cfg["chain"]["folder"],
            # "prefix": "_".join(self.data["prefix"].split("_")[1:]),
            "sample": cfg["chain"]["sample"],
        }

        # kept to save it with the fits, so a result file can rebuild the cosmology
        self.cosmo_params: dict = parse_cosmoargs(cfg["cosmology"])
        self.cosmo = get_cosmo(**self.cosmo_params)

        # self.rv_ranges: list[str] = cfg["data"]["rv_ranges"]
        # self.z_ranges: list[str] = cfg["data"]["z_ranges"]
        # self.voidtypes: list[str] = cfg["data"]["voidtypes"]
        # self.binning: str = cfg["data"]["binning"]

        self.ncores: int = cfg["run"]["ncores"]
        self.nit: int = cfg["run"]["nit"]
        self.burn_in: int = cfg["run"]["burn_in"]
        self.nwalkers: int = cfg["run"]["nwalkers"]
        self.do_plot: bool = cfg["run"]["do_plot"]
        self.overwrite: bool = cfg["run"]["overwrite"]

        self.cov_mode: str = cfg["fit"]["cov_mode"]
        self.hartlap: bool = cfg["fit"].get("hartlap", False)
        self.observables: list = cfg["fit"]["observables"]
        self.models: list = cfg["fit"]["models"]
        self.pos_dist: str = cfg["fit"]["pos_dist"]
        self.seed: int = cfg["fit"]["seed"]
        self.discardp: float = cfg["fit"]["discardp"]
        self.moves: list[dict] = cfg["fit"]["moves"]

        raw_limits = cfg["fit"].get("limits", {})
        self.limits: dict = {
            model: {k: tuple(v) for k, v in params.items()}
            for model, params in raw_limits.items()
        }

        raw_guess = cfg["fit"].get("guess", {})
        self.guess: dict = {model: params for model, params in raw_guess.items()}

        self.fixed: dict = cfg["fit"].get("fixed", {})

    def apply_cli_files(self, files):
        """--files replaces the [data] selection (label or files) of the config"""
        check_data_selection(None, files)
        self.data["label"] = None
        self.data["files"] = list(files)
        self.data_source = "--files"

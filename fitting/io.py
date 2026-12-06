import json
import numpy as np
import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from astropy.io import fits
# from astropy.table import Table


@dataclass
class DataProfile:
    redshift: np.float64
    Njk: np.float64
    R: np.ndarray
    Sigma: np.ndarray = None
    DSigma_t: np.ndarray = None
    DSigma_x: np.ndarray = None
    Kappa: np.ndarray = None
    covS: np.ndarray = None
    covDSt: np.ndarray = None
    covDSx: np.ndarray = None
    covK: np.ndarray = None
    jack_Sigma: np.ndarray = None
    jack_DSigma_t: np.ndarray = None
    jack_DSigma_x: np.ndarray = None

    def joint(self):
        """Stacked (Sigma, DSigma_t) data vector and its jackknife samples.

        Returns x of shape (2*NBINS,) and jk of shape (Njk, 2*NBINS). Both
        profiles are computed in the same stack, so row k of the two jackknife
        arrays must be the same region: this is checked through their shapes
        and the Njk of the header.
        """
        if self.Sigma is None or self.DSigma_t is None:
            raise ValueError("joint fit needs both Sigma and DSigma_t")
        if self.jack_Sigma is None or self.jack_DSigma_t is None:
            raise ValueError(
                "joint fit needs the jackknife profiles (HDUs jack_Sigma and "
                "jack_DSigma_t) in the data file"
            )

        nbins = len(self.R)
        expected = (int(self.Njk), nbins)
        for name in ("jack_Sigma", "jack_DSigma_t"):
            shape = getattr(self, name).shape
            if shape != expected:
                raise ValueError(f"{name} has shape {shape}, expected {expected}")

        x = np.concatenate([self.Sigma, self.DSigma_t])
        jk = np.hstack([self.jack_Sigma, self.jack_DSigma_t])
        return x, jk

    def get(self, observable):
        if observable == "sigma":
            return self.Sigma, np.sqrt(np.diag(self.covS))
        if observable == "delta_sigma":
            return self.DSigma_t, np.sqrt(np.diag(self.covDSt))
        if observable == "kappa":
            return self.Kappa, np.sqrt(np.diag(self.covK))
        else:
            raise KeyError(f"observable not recognized. got {observable!r}")


# the **kwargs requires giving the arg name when calling this function
# ex: data = read_dataprofile_fits(name='myprofile.fits')
# this is not going to work: data = read_dataprofile_fits('myprofile.fits').
def read_dataprofile_fits(filename, binning="lin", **kwargs):

    binspace = np.linspace if binning == "lin" else np.geomspace
    with fits.open(name=filename, **kwargs) as f:
        hd = f[0].header
        dt = f["profiles"].data
        if "R" in f["profiles"].columns.names:
            R = dt["R"]
        else:
            R = binspace(hd["RIN"], hd["ROUT"], hd["NBINS"])

        data = DataProfile(
            R=R,
            redshift=hd["Z_MEAN"],
            Njk=hd["NJK"],
            Sigma=dt["Sigma"],
            DSigma_t=dt["DSigma_t"],
            DSigma_x=dt["DSigma_x"],
            covS=f["cov_sigma"].data,
            covDSt=f["cov_dsigma_t"].data,
            covDSx=f["cov_dsigma_x"].data,
            jack_Sigma=_read_hdu(f, "jack_sigma"),
            jack_DSigma_t=_read_hdu(f, "jack_dsigma_t"),
            jack_DSigma_x=_read_hdu(f, "jack_dsigma_x"),
        )
    return data


def _read_hdu(f, name):
    # HDU names are case-insensitive; older files do not have the jackknife HDUs
    return f[name].data if name in f else None


def save_chains_h5():
    pass


# ---------------------------------------------------------------------------
# readers of the files written by fitting.main (emcee chains + fitedparams)
#
# plotting, inference, models and constants are imported inside the functions
# that need them, so importing fitting.io stays light (and plotting.py can
# never import this module at load time)
# ---------------------------------------------------------------------------


@dataclass
class FitResult:
    """One fit read from a hdf5 file: chains, fitted parameters and settings.

    `chain` and `log_prob` are the full stored ones, shape (nit, nwalkers, nparams) and
    (nit, nwalkers). `discard` steps are dropped for `flat`, `params` and `errors`.
    It also has get_chain/get_log_prob with the emcee signature, so it can be given
    where a sampler is expected (plotting.plot_corner, plotting.set_mcsamples).
    """

    filename: str
    model: str
    observable: str
    cov_mode: str
    chain: np.ndarray = field(repr=False)
    log_prob: np.ndarray = field(repr=False)
    discard: int
    param_names: list
    params: dict  # median of each free parameter
    errors: dict  # (16th - median, 84th - median) of each free parameter
    limits: dict  # prior limits of each free parameter
    fixed: dict
    chi2_red: float
    ndof: int
    meta: dict = field(repr=False)
    cov: np.ndarray = field(default=None, repr=False)  # joint fits only
    label: str = None
    _L: object = field(default=None, repr=False)

    @property
    def theta(self):
        """medians in the order of the chain, ready for Likelihood.predict"""
        return [self.params[p] for p in self.param_names]

    @property
    def flat(self):
        return self.get_chain(discard=self.discard, flat=True)

    def get_chain(self, discard=0, thin=1, flat=False):
        c = self.chain[discard::thin]
        return c.reshape(-1, c.shape[-1]) if flat else c

    def get_log_prob(self, discard=0, thin=1, flat=False):
        lp = self.log_prob[discard::thin]
        return lp.reshape(-1) if flat else lp

    def likelihood(self, data_filename=None, cosmo=None, model_class=None):
        """Likelihood of the fit, rebuilt from the settings saved in the file.

        Files written before the settings were saved need `data_filename` and
        `cosmo` (an astropy cosmology). `model_class` is for models that are not in
        fitting.models.models_dict (e.g. defined in a notebook).
        """
        given = (data_filename, cosmo, model_class)
        if self._L is not None and all(g is None for g in given):
            return self._L

        from fitting.constants import get_cosmo
        from fitting.inference import JointLikelihood, Likelihood
        from fitting.models import models_dict

        data_filename = data_filename or self.meta.get("data_filename")
        if data_filename is None:
            raise ValueError(
                "this file has no saved data_filename (written by an older version): "
                "pass data_filename=... (and cosmo=...)"
            )
        if cosmo is None:
            if "cosmo_params" not in self.meta:
                raise ValueError(
                    "this file has no saved cosmology (written by an older version): "
                    "pass cosmo=... (an astropy cosmology)"
                )
            cosmo = get_cosmo(**json.loads(self.meta["cosmo_params"]))

        data = read_dataprofile_fits(filename=data_filename)
        model = (model_class or models_dict[self.model])(cosmo, data.redshift)
        kwargs = dict(
            data=data,
            model=model,
            param_limits=self.limits,
            fixed_params=self.fixed,
            cov_mode=self.cov_mode,
            hartlap=bool(self.meta.get("hartlap", False)),
        )
        if self.observable == "joint":
            L = JointLikelihood(**kwargs)
        else:
            L = Likelihood(observable=self.observable, **kwargs)

        assert L.param_name == self.param_names, (L.param_name, self.param_names)
        self._L = L
        return L

    def mcsamples(self, label=None):
        """getdist MCSamples of the chain (after discard)"""
        from getdist import MCSamples

        return MCSamples(
            samples=self.flat,
            loglikes=-self.get_log_prob(discard=self.discard, flat=True),
            ranges={p: tuple(self.limits[p]) for p in self.param_names},
            labels=self.param_names,
            names=self.param_names,
            label=label or self.label,
        )

    def plot_chains(self):
        from fitting.plotting import plot_chains

        return plot_chains(self.chain, self.param_names, discard=self.discard)

    def plot_corner(self, lib="getdist", **kwargs):
        """lib: 'getdist' | 'corner'"""
        if lib == "corner":
            from fitting.plotting import plot_corner

            return plot_corner(self, self.param_names, discard=self.discard, **kwargs)
        if lib == "getdist":
            from fitting.plotting import plot_getdist

            return plot_getdist([self.mcsamples()], **kwargs)
        raise ValueError(f"lib must be 'getdist' or 'corner', got {lib!r}")

    def plot_profile(
        self, residues=False, color="k", data_filename=None, cosmo=None, model_class=None
    ):
        from fitting.plotting import plot_profile

        L = self.likelihood(data_filename, cosmo, model_class)
        return plot_profile(L, self.theta, color=color, residues=residues)


def _fitted_group(f, model, observable, cov_mode):
    path = f"{model}/{observable}/{cov_mode}"
    for top in ("emcee", "fitedparams"):
        if f"{top}/{path}" not in f:
            raise KeyError(
                f"no {top}/{path} in {f.filename}. "
                f"Available fits: {_list_fits(f)}"
            )
    return f[f"fitedparams/{path}"]


def _list_fits(f):
    """[(model, observable, cov_mode)] of a open file"""
    if "fitedparams" not in f:
        return []
    return [
        (model, obs, cov)
        for model in f["fitedparams"]
        for obs in f[f"fitedparams/{model}"]
        for cov in f[f"fitedparams/{model}/{obs}"]
    ]


def _decode(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_fit(filename, model, observable, cov_mode, discard=None, label=None):
    """Reads a fit saved by fitting.main (or by emcee's HDFBackend with the same group
    names) into a FitResult.

    discard: steps dropped from the chains for the parameters and plots. Default: the
    value saved with the fit (40% of the chain for files that do not have it). The medians
    and errors are computed from the chain with that discard; `chi2_red` is the saved one.
    """
    import h5py
    from emcee.backends import HDFBackend

    from fitting.utilfuncs import get_fitted_params

    filename = str(Path(filename).expanduser())
    with h5py.File(filename, "r") as f:
        grp = _fitted_group(f, model, observable, cov_mode)
        meta = {k: _decode(v) for k, v in grp.attrs.items() if np.ndim(v) == 0}
        attrs = dict(grp.attrs)
        cov = grp["cov"][:] if "cov" in grp else None

    backend = HDFBackend(
        filename, name=f"emcee/{model}/{observable}/{cov_mode}", read_only=True
    )
    chain, log_prob = backend.get_chain(), backend.get_log_prob()

    fixed = {k.removesuffix("_fixed"): float(v) for k, v in attrs.items() if k.endswith("_fixed")}
    if "param_names" in attrs:
        param_names = [_decode(p) for p in attrs["param_names"]]
    else:
        # older files: free params are those of the model that are not fixed
        from fitting.models import models_dict

        names = models_dict[model].params["sigma" if observable == "joint" else observable]
        param_names = [p for p in names if p not in fixed]
    if len(param_names) != chain.shape[-1]:
        raise ValueError(f"{param_names=} do not match the chain {chain.shape}")

    if discard is None:
        discard = int(meta.get("discard", 0.4 * len(chain)))
    params, errors = get_fitted_params(chain[discard:], param_names)

    return FitResult(
        filename=filename,
        model=model,
        observable=observable,
        cov_mode=cov_mode,
        chain=chain,
        log_prob=log_prob,
        discard=discard,
        param_names=param_names,
        params=params,
        errors=errors,
        limits={p: tuple(attrs[f"{p}_lim"]) for p in param_names},
        fixed=fixed,
        chi2_red=float(attrs["chi2_red"]),
        ndof=int(attrs["ndof"]) if "ndof" in attrs else None,
        meta=meta,
        cov=cov,
        label=label or f"{model}/{observable}/{cov_mode}",
    )


class FitCollection(Mapping):
    """The fits of one or several files, opened (and cached) only when accessed.

    Keys are (model, observable, cov_mode) for one file, and (file stem, model,
    observable, cov_mode) for a folder.
    """

    def __init__(self, index, discard=None):
        self._index = index  # key -> (filename, model, observable, cov_mode)
        self._discard = discard
        self._cache = {}

    def __getitem__(self, key):
        if key not in self._index:
            raise KeyError(key)
        if key not in self._cache:
            filename, model, obs, cov = self._index[key]
            label = "/".join(str(k) for k in key)
            self._cache[key] = read_fit(
                filename, model, obs, cov, discard=self._discard, label=label
            )
        return self._cache[key]

    def __iter__(self):
        return iter(self._index)

    def __len__(self):
        return len(self._index)

    def __repr__(self):
        return "FitCollection(\n  " + "\n  ".join(map(str, self._index)) + "\n)"


def read_all(path, discard=None):
    """All the fits of a hdf5 file, or of every *.hdf5 file of a folder.

    Returns a FitCollection, a dict-like of FitResult: fits[model, obs, cov_mode]
    (fits[file_stem, model, obs, cov_mode] for a folder). See also `summary`.
    """
    import h5py

    path = Path(path).expanduser()
    files = sorted(path.glob("*.hdf5")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no .hdf5 files in {path}")

    index = {}
    for fn in files:
        with h5py.File(fn, "r") as f:
            for model, obs, cov in _list_fits(f):
                key = (model, obs, cov) if not path.is_dir() else (fn.stem, model, obs, cov)
                index[key] = (str(fn), model, obs, cov)
    return FitCollection(index, discard=discard)


def summary(fits):
    """pandas table of the saved results of a FitCollection (or a dict of FitResult):
    chi2_red and, for each parameter, its median and the (lower, upper) errors"""
    import h5py
    import pandas as pd

    if isinstance(fits, FitCollection):
        entries = list(fits._index.values())
    else:
        entries = [(r.filename, r.model, r.observable, r.cov_mode) for r in fits.values()]

    rows = []
    for filename, model, obs, cov in entries:
        with h5py.File(filename, "r") as f:
            attrs = dict(f[f"fitedparams/{model}/{obs}/{cov}"].attrs)
        row = {"file": Path(filename).name, "model": model, "observable": obs, "cov_mode": cov}
        row["chi2_red"] = float(attrs["chi2_red"])
        row["ndof"] = _decode(attrs.get("ndof"))
        for k, v in attrs.items():
            if k.endswith("_median"):
                p = k.removesuffix("_median")
                row[p] = float(v)
                row[f"{p}_lo"], row[f"{p}_hi"] = (float(e) for e in attrs[f"{p}_err"])
        rows.append(row)
    return pd.DataFrame(rows)


def read_dataprofile_pickle(filename, folder="merged_data", covtype='cmb'):

    with open(filename, "rb") as f:
        data = pickle.load(f)

        dataobject = DataProfile(
            R=data[folder][0]["r_frac"],
            Kappa=data[folder][0]["profile"],
            covK=data[folder][0][f"cov_{covtype}"],
            redshift=data[folder][0]["z_mean"],
            Njk=data["parameters"]["n_subsamples"],
        )

    return dataobject

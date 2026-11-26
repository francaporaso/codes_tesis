import numpy as np
from dataclasses import dataclass
from astropy.io import fits
import pickle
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

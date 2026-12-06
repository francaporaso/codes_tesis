import numpy as np

from fitting.utilfuncs import cov_matrix


def hartlap_factor(njk, p):
    """(Njk - p - 2)/(Njk - 1): debiases the inverse of a covariance of p bins
    estimated from Njk samples"""
    factor = (njk - p - 2) / (njk - 1)
    assert factor > 0, f"hartlap factor <= 0 (Njk={njk}, p={p}): too few samples"
    return factor


def invert_cov(cov, cov_mode, njk, hartlap=False):
    """Inverse covariance (precision matrix) used in the likelihood.

    cov_mode: "full" inverts the whole matrix; "diag" keeps only the variances
    (the result is still a matrix, so log_likelihood works with both modes).
    The Hartlap factor is only applied to the full inverse.
    """
    if cov_mode == "full":
        factor = hartlap_factor(njk, len(cov)) if hartlap else 1.0
        return np.linalg.inv(cov) * factor
    if cov_mode == "diag":
        yerr = np.zeros_like(cov)
        np.fill_diagonal(yerr, 1.0 / np.diag(cov))
        return yerr
    raise ValueError('cov_mode must be either "full" or "diag"')


class Likelihood:
    OBSERVABLES = {
        "sigma": ("Sigma", "covS", "sigma"),
        "delta_sigma": ("DSigma_t", "covDSt", "delta_sigma"),
        "kappa": ("Kappa", "covK", "kappa"),
    }

    def __init__(
        self,
        data,
        model,
        param_limits,
        observable,
        cov_mode,
        fixed_params=None,
        hartlap=False,
    ):

        self.R = data.R
        self.redshift = data.redshift
        self.hartlap = hartlap

        try:
            data_attr, cov_attr, func_name = self.OBSERVABLES[observable]
        except KeyError:
            raise ValueError(
                f"observable must be one of {list(self.OBSERVABLES)}, got {observable!r}"
            )

        self.ydata = getattr(data, data_attr)
        self.cov = getattr(data, cov_attr)
        self.func = getattr(model, func_name)

        self.yerr = invert_cov(self.cov, cov_mode, data.Njk, hartlap)

        self._set_params(
            list(model.params[observable]), param_limits, fixed_params or {}
        )

    def _set_params(self, all_params, param_limits, fixed_params):
        self.all_params = all_params
        # keep only fixed params used by this observable (e.g. no sigma0 for delta_sigma)
        self.fixed = {k: v for k, v in fixed_params.items() if k in self.all_params}
        self.param_name = [p for p in self.all_params if p not in self.fixed]
        self.limits = {k: param_limits[k] for k in self.param_name}
        self.nparams = len(self.param_name)
        self.ndof = len(self.ydata) - self.nparams

    def params(self, theta):
        """free-parameter vector -> full {name: value} dict (fixed included),
        ordered as in the model signature"""
        values = {**dict(zip(self.param_name, theta)), **self.fixed}
        return {k: values[k] for k in self.all_params}

    def predict(self, theta):
        # positional: the base-class methods only accept *params
        return self.func(self.R, *self.params(theta).values())

    def chi2(self, theta):
        """chi2 of the whole data vector, with the covariance used in the fit"""
        return -2.0 * self.log_likelihood(theta)

    def chi2_red(self, theta):
        return self.chi2(theta) / self.ndof

    def log_likelihood(self, theta):
        dist = self.ydata - self.predict(theta)
        return -0.5 * np.dot(dist, np.dot(self.yerr, dist))

    def log_prior(self, theta):
        ### tener cuidado con el orden de lims!
        if np.prod(
            [
                self.limits[self.param_name[j]][0]
                < theta[j]
                < self.limits[self.param_name[j]][1]
                for j in range(self.nparams)
            ],
            dtype=bool,
        ):
            return 0
        return -np.inf

    def log_probability(self, theta):
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)


class JointLikelihood(Likelihood):
    """Joint fit of Sigma and DSigma_t, sharing the model parameters.

    The data vector is x = (Sigma, DSigma_t) and its covariance is the jackknife
    covariance of the stacked jackknife samples, so the correlation between the
    two profiles (same lenses, sources and regions) is kept.

    cov_mode:
        "full":  whole covariance, cross terms included
        "block": block diagonal (cross terms removed), chi2_Sigma + chi2_DSigma_t
        "diag":  variances only
    """

    COV_MODES = ("full", "block", "diag")

    def __init__(
        self,
        data,
        model,
        param_limits,
        cov_mode,
        fixed_params=None,
        hartlap=False,
    ):
        if cov_mode not in self.COV_MODES:
            raise ValueError(f"cov_mode must be one of {self.COV_MODES}, got {cov_mode!r}")

        self.R = data.R
        self.redshift = data.redshift
        self.nR = len(self.R)
        self.hartlap = hartlap
        self.cov_mode = cov_mode

        self.ydata, jk = data.joint()
        cov = cov_matrix(jk)
        self.cov_full = cov

        self.slices = (slice(0, self.nR), slice(self.nR, 2 * self.nR))
        if cov_mode == "block":
            cov = np.zeros_like(cov)
            for s in self.slices:
                cov[s, s] = self.cov_full[s, s]
        self.cov = cov

        njk = data.Njk
        # "block" is the full inverse of a block-diagonal matrix
        self.yerr = invert_cov(
            self.cov, "diag" if cov_mode == "diag" else "full", njk, hartlap
        )
        # each profile with its own covariance block, for diagnostics
        block_mode = "diag" if cov_mode == "diag" else "full"
        self.yerr_blocks = [
            invert_cov(self.cov_full[s, s], block_mode, njk, hartlap)
            for s in self.slices
        ]

        self.func_sigma = model.sigma
        self.func_dsigma = model.delta_sigma
        sigma_params = list(model.params["sigma"])
        self.dsigma_params = list(model.params["delta_sigma"])
        missing = set(self.dsigma_params) - set(sigma_params)
        assert not missing, f"delta_sigma params not in sigma params: {missing}"

        self._set_params(sigma_params, param_limits, fixed_params or {})

    def predict_blocks(self, theta):
        p = self.params(theta)
        sigma = self.func_sigma(self.R, *p.values())
        dsigma = self.func_dsigma(self.R, *[p[k] for k in self.dsigma_params])
        return sigma, dsigma

    def predict(self, theta):
        return np.concatenate(self.predict_blocks(theta))

    def chi2_red_blocks(self, theta):
        """Reduced chi2 of Sigma and of DSigma_t, each with its own covariance
        block and its own degrees of freedom (bins minus the free parameters that
        enter that profile; sigma0 only enters Sigma).

        Diagnostic to see which profile pulls the fit. For cov_mode="full" the
        two do not combine into the joint chi2_red: the cross covariance is left out.
        """
        dist = self.ydata - self.predict(theta)
        free_dsigma = [p for p in self.param_name if p in self.dsigma_params]
        nfree = (self.nparams, len(free_dsigma))
        out = [
            float(dist[s] @ yerr @ dist[s]) / (self.nR - n)
            for s, yerr, n in zip(self.slices, self.yerr_blocks, nfree)
        ]
        return dict(zip(("sigma", "delta_sigma"), out))

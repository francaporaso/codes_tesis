import matplotlib.pyplot as plt
from corner import corner
import numpy as np
from getdist import plots as gdplots
from getdist import MCSamples


def plot_profile(L, theta, color="k", residues=False):
    if hasattr(L, "slices"):  # JointLikelihood: one column per profile
        err = np.sqrt(np.diag(L.cov))
        pred = L.predict(theta)
        labels = (r"$\Sigma$", r"$\Delta\Sigma_t$")
        if residues:
            fig, axes = plt.subplots(
                2, 2, sharex="col", figsize=(10, 5), height_ratios=(2, 1)
            )
            fig.subplots_adjust(hspace=0)
            for j, (s, label) in enumerate(zip(L.slices, labels)):
                axes[0, j].errorbar(L.R, L.ydata[s], err[s], fmt=".k", capsize=2)
                axes[0, j].plot(L.R, pred[s], color)
                axes[0, j].set_ylabel(label)
                axes[1, j].errorbar(
                    L.R, L.ydata[s] - pred[s], err[s], fmt=f".{color}", capsize=2
                )
                axes[1, j].axhline(0, ls=":", lw=0.8, alpha=0.5)
                axes[1, j].set_xlabel("R")
                axes[1, j].set_ylabel("residues")
            return fig

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, s, label in zip(axes, L.slices, labels):
            ax.errorbar(L.R, L.ydata[s], err[s], fmt=".k", capsize=2)
            ax.plot(L.R, pred[s], color)
            ax.set_xlabel("R")
            ax.set_ylabel(label)
        fig.tight_layout()
        return fig

    if residues:
        fig, (ax1,ax2) = plt.subplots(2,1, sharex=True, height_ratios=(2,1))
        fig.subplots_adjust(hspace=0, wspace=0)
        ax1.errorbar(L.R, L.ydata, np.sqrt(np.diag(L.cov)), fmt=".k", capsize=2)
        ax1.plot(L.R, L.predict(theta), color)
        ax2.errorbar(L.R, L.ydata-L.predict(theta), np.sqrt(np.diag(L.cov)), fmt=f".{color}", capsize=2)
        ax2.axhline(0, ls=':', lw=0.8, alpha=0.5)
    else:
        fig, ax = plt.subplots(1, 1)
        ax.errorbar(L.R, L.ydata, np.sqrt(np.diag(L.cov)), fmt=".k", capsize=2)
        ax.plot(L.R, L.predict(theta), color)

    return fig


def plot_chains(chain, labels, discard=None):
    """discard: draws a dashed line where the discarded steps end"""

    nit, _, nparams = chain.shape

    fig, axes = plt.subplots(nparams, 1, sharex=True, squeeze=False)
    axes = axes[:, 0]
    for i in range(nparams):
        axes[i].plot(chain[:, :, i], "k", alpha=0.3)
        axes[i].set_xlim(0.0, nit)
        axes[i].set_ylabel(labels[i])
        axes[i].yaxis.set_label_coords(-0.1, 0.5)
        if discard:
            axes[i].axvline(discard, color="r", ls="--", lw=0.8)

    axes[-1].set_xlabel("Step Number")
    return fig


def plot_corner(sampler, labels, discard=100, fig=None, color=None, **kwargs):

    flat_samples = sampler.get_chain(discard=discard, flat=True)
    if fig is None:
        fig = corner(flat_samples, color=color, labels=labels, **kwargs)
        return fig
    else:
        corner(flat_samples, fig=fig, color=color, **kwargs)


def plot_pos(pos):

    nwalkers, nparams = pos.shape

    fig, axes = plt.subplots(1, nparams, figsize=(2 * nparams, 2))
    for i in range(nparams):
        axes[i].hist(pos.T[i], bins=nwalkers // 10)
        axes[i].set_xlabel(f"$a_{i}$")

    return fig


def set_mcsamples(
    samplers, discard, thin, limits, param_names, latex_labels, samplelabels
):

    mcsamples = []
    for spl, spllabel in zip(samplers, samplelabels):
        mcsample = MCSamples(
            samples = spl.get_chain(discard=discard, flat=True, thin=thin),
            loglikes = spl.get_log_prob(discard=discard, flat=True, thin=thin),
            ranges = limits,
            labels = latex_labels,
            names = param_names,
            label = spllabel,
        )

        mcsamples.append(mcsample)

    return mcsamples


def plot_getdist(mcsamples, fig=None, **kwargs):

    if fig is None:
        fig = gdplots.get_subplot_plotter(width_inch=6.0)
    fig.settings.figure_legend_loc = 'upper right'
    fig.triangle_plot(mcsamples, filled=True, **kwargs)
    fig.fig.align_labels()

    return fig


def plot_triangle(results, labels=None, params=None, fig=None, **kwargs):
    """Overlaid getdist triangle plot of several fits.

    results: list of FitResult (see fitting.io.read_fit / read_all)
    labels:  legend label of each fit (default: the label of each FitResult)
    params:  parameters to show (default: the free parameters common to all fits)
    """
    results = list(results)
    labels = labels or [r.label for r in results]
    if params is None:
        params = [
            p
            for p in results[0].param_names
            if all(p in r.param_names for r in results)
        ]
    if not params:
        raise ValueError("the fits have no free parameters in common")

    mcsamples = [r.mcsamples(label=lab) for r, lab in zip(results, labels)]
    return plot_getdist(mcsamples, fig=fig, params=params, **kwargs)


# def plot_getdist(
#     labels, names, discard, model, samplers, samplename, active_limits, kwargs
# ):
#     log_prob = {}
#     chain = {}
#     log_prob_list = {}
#     chain_list = {}
#
#     samples = {}
#
#     for i, (spl, actl) in enumerate(zip(samplers, active_limits)):
#         log_prob[i] = spl.get_log_prob(discard=discard)
#         chain[i] = spl.get_chain(discard=discard)
#         log_prob_list[i] = [log_prob[i][:, j] for j in range(log_prob[i].shape[1])]
#         chain_list[i] = [chain[i][:, j] for j in range(chain[i].shape[1])]
#
#         samples[i] = MCSamples(
#             samples=chain_list[i],
#             loglikes=[-lp for lp in log_prob_list[i]],
#             ranges=actl,
#             labels=labels[i],
#             names=names[i],
#             label=samplename[i],
#         )
#
#     g = gdplots.get_subplot_plotter()
#     g.triangle_plot(list(samples.values()), filled=True, **kwargs)
#     return g

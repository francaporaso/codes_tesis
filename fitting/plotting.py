import matplotlib.pyplot as plt
from corner import corner
import numpy as np
from getdist import plots as gdplots
from getdist import MCSamples


def plot_profile(L, theta, color="k"):
    if hasattr(L, "slices"):  # JointLikelihood: one panel per profile
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        err = np.sqrt(np.diag(L.cov))
        pred = L.predict(theta)
        for ax, s, label in zip(axes, L.slices, (r"$\Sigma$", r"$\Delta\Sigma_t$")):
            ax.errorbar(L.R, L.ydata[s], err[s], fmt=".k", capsize=2)
            ax.plot(L.R, pred[s], color)
            ax.set_xlabel("R")
            ax.set_ylabel(label)
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(1, 1)
    ax.errorbar(L.R, L.ydata, np.sqrt(np.diag(L.cov)), fmt=".k", capsize=2)
    ax.plot(L.R, L.predict(theta), color)

    return fig


def plot_chains(chain, labels):

    nit, _, nparams = chain.shape

    fig, axes = plt.subplots(nparams, 1, sharex=True)
    for i in range(nparams):
        axes[i].plot(chain[:, :, i], "k", alpha=0.3)
        axes[i].set_xlim(0.0, nit)
        axes[i].set_ylabel(labels[i])
        axes[i].yaxis.set_label_coords(-0.1, 0.5)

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

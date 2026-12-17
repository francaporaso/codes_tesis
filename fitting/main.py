import os

os.environ["OMP_NUM_THREADS"] = "1"

import json
from multiprocessing import Pool
from argparse import ArgumentParser
import emcee
import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

from fitting.settings import (
    Settings,
    FileClassifier,
    check_chain_collisions,
    chain_stem,
    data_jobs,
    find_data_files,
)
from fitting.constants import get_cosmo
from fitting.inference import Likelihood, JointLikelihood
from fitting.io import read_dataprofile_fits
from fitting.models import models_dict, default_limits, default_guess
from fitting.utilfuncs import (
    # check_output_exists,
    check_group_exists,
    warn_if_chain_exists,
    get_fitted_params,
    validate_pos,
    make_pos,
    normalize_cov,
)
from fitting.plotting import plot_chains, plot_corner, plot_profile


def nested_dict():
    return defaultdict(nested_dict)

def run_emcee(
    cosmo,
    NCORES: int,
    NIT: int,
    NWALKERS: int,
    burn_in: int,
    moves: list[dict],
    data_filename: str,
    save_filename: str,
    overwrite: bool,
    model_name: str,
    observable: str,
    cov_mode: str,
    limits: dict,
    fixed: dict,
    guess: dict,
    pos_dist: str,
    seed: int,
    hartlap: bool = False,
):

    group_name = f"emcee/{model_name}/{observable}/{cov_mode}"
    assert check_group_exists(save_filename, group_name, overwrite)

    data = read_dataprofile_fits(filename=data_filename)
    model = models_dict[model_name](cosmo, data.redshift)

    if observable == "joint":
        L = JointLikelihood(
            data=data,
            model=model,
            param_limits=limits,
            fixed_params=fixed,
            cov_mode=cov_mode,
            hartlap=hartlap,
        )
    else:
        L = Likelihood(
            data=data,
            model=model,
            param_limits=limits,
            fixed_params=fixed,
            observable=observable,
            cov_mode=cov_mode,
            hartlap=hartlap,
        )

    init_guess = [guess[p] for p in L.param_name]
    init_pos = make_pos(
        init_guess=init_guess,
        NWALKERS=NWALKERS,
        seed=seed,
        dist=pos_dist,
    )
    assert init_pos.shape[1] == L.nparams, f"{init_pos.shape}!={L.nparams}"
    # init_pos = validate_pos(init_pos, L.param_name, L.limits, seed=seed)
    moves_list = [(emcee.moves.__dict__[m["name"]](), m["weight"]) for m in moves]

    backend = emcee.backends.HDFBackend(str(save_filename), name=group_name)
    with Pool(processes=NCORES) as pool:
        sampler = emcee.EnsembleSampler(
            NWALKERS,
            L.nparams,
            L.log_probability,
            pool=pool,
            backend=backend,
            moves=moves_list,
        )
        print(" >> running burn in")
        state = sampler.run_mcmc(init_pos, burn_in, progress=True, store=False)
        sampler.reset()
        print(" >> running emcee")
        sampler.run_mcmc(state, NIT, progress=True, store=True)

    return sampler, L


def main():

    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.toml", action="store")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="profile files to fit (relative to [data] folder, or absolute); "
        "replaces the [data] label/files of the config",
    )
    args = parser.parse_args()

    cfg = Settings(args.config)
    if args.files:
        cfg.apply_cli_files(args.files)

    if cfg.cov_mode == "block" and cfg.observables != ["joint"]:
        raise ValueError(
            "cov_mode 'block' only exists for the 'joint' observable, "
            f"got observables={cfg.observables}"
        )

    paths = find_data_files(cfg.data["folder"], cfg.data["label"], cfg.data["files"])
    jobs = data_jobs(paths)
    check_chain_collisions(jobs, cfg.chain["sample"])

    Total = len(cfg.models) * len(cfg.observables) * len(jobs)
    if cfg.data["files"] is None:
        print(f" >> DATA: pattern '{cfg.data['label']}' in {cfg.data['folder']} -> {len(jobs)} file(s)")
    else:
        print(f" >> DATA: list ({cfg.data_source}) -> {len(jobs)} file(s)")
    for _, path in jobs:
        print(f"    {path}")
    print(
        (
            f" >> Fitting {len(cfg.models)} model(s) "
            f"x {len(cfg.observables)} profile(s) "
            f"x {len(jobs)} file(s)"
        )
    )
    print(f" >> {Total=}")

    i = 0
    for model in cfg.models:
        for obs in cfg.observables:
            # resolve limits and guess with fallback to defaults
            limits = cfg.limits.get(model, default_limits[model])
            guess = cfg.guess.get(model, default_guess[model])
            fixed = cfg.fixed.get(model, {})

            unknown = set(fixed) - set(models_dict[model].params["sigma"])
            if unknown:
                raise ValueError(f"unknown fixed params for {model!r}: {unknown}")

            for fc, data_path in jobs:
                rv, redshift, vt = fc.rv_range, fc.z_range, fc.voidtype
                i += 1
                print(f"\n [{i}/{Total}]")

                print(f"Fitting {data_path}")
                chain_name = chain_stem(cfg.chain["sample"], fc)
                chain_filename = Path(
                    f"{cfg.chain['folder']}{chain_name}.hdf5"
                ).expanduser()
                warn_if_chain_exists(chain_filename, f"{model}/{obs}/{cfg.cov_mode}")

                print(" " + "-" * 25)
                print(f" Model: {model}")
                print(f" Profile: {obs}")
                print(f" z: {redshift}")
                print(f" Rv: {rv}")
                print(f" Type: {vt}")
                print(" " + "-" * 25)

                sampler, L = run_emcee(
                    cosmo=cfg.cosmo,
                    NCORES=cfg.ncores,
                    NIT=cfg.nit,
                    NWALKERS=cfg.nwalkers,
                    burn_in=cfg.burn_in,
                    moves=cfg.moves,
                    data_filename=str(data_path),
                    save_filename=chain_filename,
                    overwrite=cfg.overwrite,
                    model_name=model,
                    observable=obs,
                    cov_mode=cfg.cov_mode,
                    limits=limits,
                    fixed=fixed,
                    guess=guess,
                    pos_dist=cfg.pos_dist,
                    seed=cfg.seed,
                    hartlap=cfg.hartlap,
                )

                discard = int(cfg.nit * cfg.discardp)
                fitpar, errpar = get_fitted_params(
                    sampler.get_chain(discard=discard), L.param_name
                )
                theta_fit = [fitpar[k] for k in L.param_name]
                chi2_red = L.chi2_red(theta_fit)
                chi2_red_blocks = (
                    L.chi2_red_blocks(theta_fit) if obs == "joint" else {}
                )

                print(" Fitted params:")
                for (key, value), e in zip(fitpar.items(), errpar.values()):
                    print(
                        f"    > {key} = {value:.4g} ± ({e[0]:.4g},{e[1]:.4g})"
                    )
                for key, value in L.fixed.items():
                    print(f"    > {key} = {value:.4g} (fixed)")
                print(f"    > chi2_red = {chi2_red:.4g} (ndof = {L.ndof})")
                for key, value in chi2_red_blocks.items():
                    print(f"    > chi2_red_{key} = {value:.4g}")

                with h5py.File(chain_filename, "a") as f:
                    group_path = f"fitedparams/{model}/{obs}/{cfg.cov_mode}"

                    # Overwrite if exists
                    if (group_path in f) and (cfg.overwrite):
                        del f[group_path]

                    grp = f.create_group(group_path)

                    grp.attrs["chi2_red"] = chi2_red
                    grp.attrs["ndof"] = L.ndof
                    grp.attrs["hartlap"] = cfg.hartlap

                    # settings, to rebuild the likelihood from the file
                    grp.attrs["data_filename"] = str(
                        Path(data_path).resolve()
                    )
                    grp.attrs["redshift"] = L.redshift
                    grp.attrs["model_name"] = model
                    grp.attrs["observable"] = obs
                    grp.attrs["cov_mode"] = cfg.cov_mode
                    grp.attrs["param_names"] = np.array(L.param_name, dtype="S")
                    grp.attrs["cosmo_params"] = json.dumps(cfg.cosmo_params)
                    grp.attrs["nit"] = cfg.nit
                    grp.attrs["nwalkers"] = cfg.nwalkers
                    grp.attrs["burn_in"] = cfg.burn_in
                    grp.attrs["discard"] = discard
                    grp.attrs["seed"] = cfg.seed
                    for key, value in chi2_red_blocks.items():
                        grp.attrs[f"chi2_red_{key}"] = value

                    if obs == "joint":
                        grp.create_dataset("cov", data=L.cov)
                        grp.create_dataset("corr", data=normalize_cov(L.cov))

                    for pname in L.param_name:
                        grp.attrs[f"{pname}_median"] = fitpar[pname]
                        grp.attrs[f"{pname}_err"] = np.array(errpar[pname])

                        # used limits to plot the correct posteriors
                        grp.attrs[f"{pname}_lim"] = np.array(L.limits[pname])

                    for pname, value in L.fixed.items():
                        grp.attrs[f"{pname}_fixed"] = value

                if cfg.do_plot:
                    plot_chains(sampler.get_chain(), labels=L.param_name)
                    plot_corner(sampler, L.param_name, discard=discard)
                    plot_profile(L, theta_fit, color="k")

                    plt.show()


if __name__ == "__main__":
    from time import time

    print(" Start ".center(15, "#"))
    tini = time()
    main()
    print(" End :) ".center(15, "#"))
    print(f" >> Took {(time() - tini) / 60.0} min <<\n")

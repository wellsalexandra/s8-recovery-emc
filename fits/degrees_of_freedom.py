import argparse
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import dual_annealing, minimize

import jerboa

# %%

parser = argparse.ArgumentParser(
    description='Determine the degrees of freedom.')
parser.add_argument('observations', help='observations to fit')
parser.add_argument('cosmology', help='AbacusSummit cosmology', type=int)
parser.add_argument('--assembly_bias_mock', help='mock with assembly bias',
                    action='store_true')
parser.add_argument('--assembly_bias_model', help='model with assembly bias',
                    action='store_true')
parser.add_argument('--n_jobs', help='how many processes to use', default=1,
                    type=int)

args = parser.parse_args()

prior = jerboa.prior(args.observations, args.assembly_bias_model)
obs = jerboa.observations(args.observations, args.assembly_bias_mock)
model = jerboa.model()
halotab = jerboa.halotab(args.observations, args.cosmology)

# %%

path = Path(
    f"{args.observations}{'_mock_gab' if args.assembly_bias_mock else ''}"
    f"{'_model_gab' if args.assembly_bias_model else ''}")
param_dict = Table.read(path / f"{args.cosmology}.hdf5").meta
x0 = []
for key, dist in zip(prior.keys, prior.dists):
    x0.append(1 - dist.sf(param_dict[key]))
x0 = np.array(x0)
n_obs, xi_obs = obs['n'], jerboa.dict_to_vector(**obs)

def predict(x):

    model.param_dict.update(prior.physical_to_dictionary(
        prior.unit_to_physical(x)))

    mod = {}

    for key in halotab:
        n, xi = halotab[key].predict(model, check_consistency=False,
                                     extrapolate=True)
        if key == 'ds':
            xi /= 1e12
        if key in ['wp', 'xi0', 'xi2', 'xi4']:
            n_mod = n
        mod[key] = xi

    xi_mod = jerboa.dict_to_vector(**(obs | mod))
    return n_mod, xi_mod

def chi_square(x, n_obs, xi_obs):
    n_mod, xi_mod = predict(x)
    xi_diff = xi_obs - xi_mod
    chi2 = np.inner(np.inner(xi_diff, obs['pre']), xi_diff)
    chi2 += (n_obs - n_mod)**2 / obs['n_err']**2
    return chi2

assert np.isclose(chi_square(x0, n_obs, xi_obs), -2 * param_dict['log L_max'])

n_mod_0, xi_mod_0 = predict(x0)

# %%

def chi_square_diff(seed):

    np.random.seed(seed)
    n_obs = n_mod_0 + np.random.normal(scale=obs['n_err'])
    xi_obs = xi_mod_0 + np.random.multivariate_normal(
        mean=np.zeros_like(xi_mod_0), cov=obs['cov'])
    f = partial(chi_square, n_obs=n_obs, xi_obs=xi_obs)

    result = minimize(f, x0, bounds=[(0, 1)] * len(x0))
    if not result.success:
        print(f"Warning: Local minimization failed for seed {seed}.")
        result = dual_annealing(f, bounds=[(0, 1)] * len(x0), x0=x0)
    print(f"Seed {seed}: {f(x0) - result.fun:.2f}")
    return f(x0) - result.fun

if __name__ == "__main__":
    with Pool(os.cpu_count()) as pool:
        diff = np.array(pool.map(chi_square_diff, range(1024)))
    print(f"Data Set: {args.observations.upper()}")
    print(f"Mock Assembly Bias: {args.assembly_bias_mock}")
    print(f"Model Assembly Bias: {args.assembly_bias_model}")
    diff = diff[~np.isnan(diff)]
    print(f"Effective DoF of Fit: {np.mean(diff):.2f} +/- "
          f"{np.sqrt(np.var(diff)/len(diff)):.2f}")

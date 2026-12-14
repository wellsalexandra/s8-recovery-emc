from pathlib import Path

import numpy as np
from astropy.table import Table

import jerboa

# %%

assembly_bias_mock = False
assembly_bias_model = True

halotab_all = {}
for observations in ['ggl', 'rsd']:
    halotab_all[observations] = []
    for phase in range(25):
        halotab_all[observations].append(jerboa.halotab(
            observations, 0, phase))

# %%

for observations in ['ggl', 'rsd']:
    obs = jerboa.observations(observations, assembly_bias_mock)
    model = jerboa.model()
    path = Path(
        f"{observations}{'_mock_gab' if assembly_bias_mock else ''}"
        f"{'_model_gab' if assembly_bias_model else ''}")
    model.param_dict.update(Table.read(path / "0.hdf5").meta)

    for key in['wp', 'ds'] if observations == 'ggl' else ['xi0', 'xi2', 'xi4']:
        mod = []
        for halotab in halotab_all[observations]:
            mod.append(halotab[key].predict(
                model, check_consistency=False)[1][obs[f"{key}_use"]])
        mod = np.array(mod)
        if key == 'ds':
            mod /= 1e12
        mod_err = np.std(mod, axis=0)
        obs_err = obs[f'{key}_err'][obs[f'{key}_use']]
        print(f"Observable: {key}, Variance Ratio: "
              f"{np.mean((mod_err / obs_err)**2):.0%}")

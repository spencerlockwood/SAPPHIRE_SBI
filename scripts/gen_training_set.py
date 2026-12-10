# Run SAPPHIRE for N Latin-hypercube parameter sets on the paper's 1000 TNG100 halos and save
# kernel-regression summaries. Written by SAPPHIRE_SBI/SAPH_NRE_home_build.ipynb (step 3a).
import argparse, os, time, json
p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--data_path", required=True)
p.add_argument("--n_sims", type=int, required=True)
p.add_argument("--chunk", type=int, required=True)
p.add_argument("--num_cpus", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

# jax must be told how many CPU devices to make BEFORE anything initialises it
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_num_cpu_devices", args.num_cpus)
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from sapphire.utils import read_config, read_trees, read_obs
from sapphire.models import model_loader
from sapphire.solvers import diffrax as solver
from sapphire.summaries import gaussian_kernel_regression as gkr

config = read_config.get({"path_config": args.config, "data_path": args.data_path,
                          "runtype": "sampling", "num_cpus": args.num_cpus})
print("jax", jax.__version__, "devices:", jax.local_device_count(), flush=True)
assert jax.local_device_count() == args.num_cpus
assert config["Nbatch"] % args.num_cpus == 0, "num_cpus must divide Nbatch, or sapphire drops halos"
assert args.chunk % args.num_cpus == 0, "chunk must be a multiple of num_cpus"

# ---- the same halos, model, solver and observed bins as the HMC fit ----
halo_matrix, coeff_matrix, halo_tinit, halo_index, ts_interp = read_trees.get(config)
integrator, saveat_fn, _ = model_loader.get(config)
batch_solve, _ = solver.setup(config, integrator, saveat_fn, halo_matrix, coeff_matrix, halo_tinit, ts_interp)
obs_stats = read_obs.get(config)
assert len(halo_index) == config["Nbatch"]

# ---- parameter sets: Latin hypercube over the prior box ----
bounds = config["sampling_config"]["params_bounds"]
free = list(bounds)
lo = np.array([bounds[k][0] for k in free]); hi = np.array([bounds[k][1] for k in free])
theta = qmc.scale(qmc.LatinHypercube(d=len(free), seed=args.seed).random(args.n_sims), lo, hi)

# sapphire's full 17-entry parameter vector, as in sapphire/utils/setup_parameters.py
ORDER = ["A_M", "alpha0_M", "alphaz_M", "beta_M", "A_E", "alpha0_E", "alphaz_E", "beta_E",
         "A_SF", "alpha0_SF", "alphaz_SF", "beta_SF", "A_Z", "alpha0_Z", "alphaz_Z", "beta_Z"]
fixed = config["params_fixed_astro"]
def full_params(rows):
    out = np.array([[{**fixed, **dict(zip(free, r))}[k] for k in ORDER] + [0.0] for r in rows], dtype=np.float64)
    out[:, [0, 4, 8, 12]] = 10 ** out[:, [0, 4, 8, 12]]     # the solver wants 10**A, not A
    return jnp.asarray(out)

SUMM = {"smhm": (2, 3), "fgas": (6, 7), "mzr_gas": (18, 19)}       # (mean, std error) in summarize_mock's output
HALO = {"Mvir": 0, "smhm": 1, "Mstar": 4, "fgas": 5, "sfr": 7, "mzr_gas": 8}   # in extract_quantities' output
keys = [f"avg_{n}" for n in SUMM] + [f"err_{n}" for n in SUMM] + ["nfail"] + [f"halo_{n}" for n in HALO]
res = {k: [] for k in keys}

def save(n_done):
    tmp = args.out + ".tmp.npz"
    np.savez(tmp, theta=theta[:n_done], param_names=np.array(free), n_done=n_done, n_sims=args.n_sims,
             halo_logmvir_z0_input=np.asarray(halo_matrix[:, 1, -1]), seed=args.seed,
             config=json.dumps(config, default=str),
             **{k: np.concatenate(v) for k, v in res.items()})
    os.replace(tmp, args.out)                                 # never leaves a half-written file

t_start = time.time()
for start in range(0, args.n_sims, args.chunk):
    rows = theta[start:start + args.chunk]
    n_real = len(rows)
    if n_real < args.chunk:                                    # pad the last chunk; padded rows are dropped below
        rows = np.vstack([rows, np.repeat(rows[:1], args.chunk - n_real, axis=0)])
    t0 = time.time()
    sol = batch_solve(halo_index, full_params(rows))           # leading axes: (theta, halo)
    s = jax.vmap(gkr.summarize_mock, in_axes=(0, None))(sol, obs_stats)   # summaries at the observed x0 and width
    q = jax.vmap(gkr.extract_quantities)(sol)
    for n, (ia, ie) in SUMM.items():
        res[f"avg_{n}"].append(np.asarray(s[ia])[:n_real])
        res[f"err_{n}"].append(np.asarray(s[ie])[:n_real])
    res["nfail"].append(np.asarray(q[3])[:n_real])
    for n, i in HALO.items():
        res[f"halo_{n}"].append(np.asarray(q[i], dtype=np.float32)[:n_real])
    n_done = start + n_real
    save(n_done)
    print(f"{n_done}/{args.n_sims} done; chunk {time.time() - t0:.0f} s, total {(time.time() - t_start) / 60:.1f} min", flush=True)

print("finished:", args.out, flush=True)

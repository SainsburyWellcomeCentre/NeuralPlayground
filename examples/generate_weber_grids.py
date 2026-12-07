"""Generate the pre-computed Weber & Sprekeler (2018) rate maps used in the
hackathon notebooks (examples/weber_grids.npy).

The setup matches the hackathon notebook: the Sargolini et al. (2006) arena
using the recorded rat trajectory (recording 3), and the Weber2018 agent with
the parameters of the "Training agents" section. For each seed, the output rate
map is saved at 0, 1e5, 2e5 and 3e5 training steps.

Output array shape: (n_seeds, resolution_depth, resolution_width, n_stages), with
rate maps in image convention (first row = top of the arena).

Usage (from the examples folder):
    python generate_weber_grids.py --n_seeds 30 --n_workers 4
"""

import argparse
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

from neuralplayground.agents import Weber2018
from neuralplayground.arenas import Sargolini2006

SAVE_STEPS = (0, 100000, 200000, 300000)


def make_env():
    env = Sargolini2006(
        environment_name="Sargolini2006",
        time_step_size=0.1,
        agent_step_size=5,
        use_behavioral_data=True,
    )
    env.set_animal_data(recording_index=3)
    return env


def make_agent(env):
    # Same parameters as the hackathon notebook
    return Weber2018(
        model_name="model_example",
        exc_eta=2e-4,
        inh_eta=8e-4,
        sigma_exc=np.array([0.05, 0.05]),
        sigma_inh=np.array([0.1, 0.1]),
        Ne=4900,
        Ni=1225,
        Nef=1,
        Nif=1,
        agent_step_size=0.1,
        ro=1,
        room_width=env.room_width,
        room_depth=env.room_depth,
        alpha_i=1,
        alpha_e=1,
        we_init=1.0,
        wi_init=1.5,
        disable_tqdm=True,
    )


def train_one_seed(seed, save_steps=SAVE_STEPS, show_progress=False):
    """Train one agent and return its rate maps at the given steps.

    Returns
    -------
    rate_maps: ndarray (resolution_depth, resolution_width, len(save_steps))

    """
    np.random.seed(seed)
    env = make_env()
    agent = make_agent(env)
    rate_maps = []
    obs, state = env.reset()
    for step in tqdm(range(max(save_steps) + 1), disable=not show_progress):
        if step in save_steps:
            rate_maps.append(agent.get_rate_map_matrix())
        if step == max(save_steps):
            break
        obs = obs[:2]
        action = agent.act(obs)
        agent.update()
        obs, state, reward = env.step(action, normalize_step=True)
    return np.stack(rate_maps, axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n_seeds", type=int, default=30)
    parser.add_argument("--n_workers", type=int, default=1)
    parser.add_argument("--output", type=str, default="weber_grids.npy")
    args = parser.parse_args()

    seeds = list(range(args.n_seeds))
    if args.n_workers > 1:
        with Pool(args.n_workers) as pool:
            results = list(
                tqdm(pool.imap(train_one_seed, seeds), total=len(seeds), desc="seeds")
            )
    else:
        results = [train_one_seed(s) for s in tqdm(seeds, desc="seeds")]

    weber_grids = np.stack(results, axis=0)
    np.save(args.output, weber_grids)
    print("Saved", args.output, "with shape", weber_grids.shape)


if __name__ == "__main__":
    main()

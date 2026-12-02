"""Implementation for 2017 by Kimberly L. Stachenfeld1,2,*, Matthew M.
Botvinick1,3,and Samuel J. Gershman
The hippocampus as a predictive map
https://doi.org/10.1101/097170;

This implementation can interact with environments from the package as shown in the
examples jupyter notebook.
Check examples/Stachenfeld_2018_example.ipynb
"""

import random
import sys
from typing import Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from neuralplayground.plotting.plot_utils import make_plot_rate_map

from .agent_core import AgentCore

sys.path.append("../")


class Stachenfeld2018(AgentCore):
    """Implementation for SR 2017 by Kimberly L. Stachenfeld1,2,*, Matthew M.
    Botvinick1,3, and Samuel J. Gershman4
    The hippocampus as a predictive map
    https://doi.org/10.1101/097170;

    This implementation can interact with environments from the package as shown in
    the examples jupyter notebook.
    Check examples/SRexample.ipynb
    ----

    Attributes
    ----------
     mod_kwargs : dict
        Model parameters
        gamma: scalar,
            discounting factor
        learning_rate: scalar,
            scaling the magnitude of the TD update
        threshold: scalar,
            upper bound for the update size
        transmat: (n_state, n_state)
            numpy array, transition matrix
        room_width: float
                    room width specified by the environment
                    (see examples/examples/SRexample.ipynb)
        room_depth: float
                    room depth specified by the environment
                    (see examples/examples/SRexample.ipynb)
        state_density: float
            density of SR-agent states (should be proportional to the step-size)
        twoD: bool
                When true creates a (n_state, n_state) transition array for a
                rectangular 2D state space.


    Methods
    -------
    reset(self):
        Initialize the successor matrices, normalized transition matrix and observation
        variables ( history and initialisation)
    obs_to_state(self, pos):
        Converts the agent's position in the environment to the agent's position in the
        SR-agent state space.
    act: float
        The base model executes one of four action (up-down-right-left) with equal
        probability.This is used to move on the rectangular environment states space
         (transmat).
    get_T_from_M(self, M):
        Compute the transition matrix from the computationally simulated successor
        representation matrix M
    create_transmat(self, state_density, name_env, plotting_varible=True):
        Creates the normalised transition matrix for a rectangular environment '2D_env'
    update_successor_rep(self):
        Compute the successor representation matrix using geometric sums
    successor_rep_sum(self):
        Compute the successor representation using successive additive update
    update_successor_rep_td_full(self):
        Compute the successor representation matrix using TD learning
    update(self):
        Compute the successor representation matrix using TD learning while interacting
        with the environement
    plot_transition(self, matrix, save_path=None, ax=None):
        Plot the input matrix and compare it to the transition matrix from the
        rectangular environment states space (rectangular- transmat).
    plot_eigen(self,matrix, save_path, ax=None):
        Plot the matrix and the 4 largest modes of its eigen-decomposition

    """

    def __init__(
        self,
        agent_name: str = "SR",
        discount: float = 0.9,
        threshold: float = 1e-6,
        lr_td: float = 1e-2,
        room_width: float = 12,
        room_depth: float = 12,
        state_density: float = 1.0,
        twoD: bool = True,
        obs_hist_length: int = 1000,
        **mod_kwargs,
    ):
        """Parameters
        ----------
        agent_name : str
            Name of the specific instantiation of the ExcInhPlasticity class
        mod_kwargs : dict
            gamma: scalar,
                 discounting factor
            learning_rate: scalar,
                scaling the magnitude of the TD update
            threshold: scalar,
               upper bound for the update size
            twoD: bool
                When true creates a (n_state, n_state) transition array for a
                rectangular 2D state space.
            room_width: float
                room width specified by the environment
                (see examples/examples/SRexample.ipynb)
            room_depth: float
                room depth specified by the environment
                (see examples/examples/SRexample.ipynb)
            state_density: float
                density of SR-agent states (should be proportional to the step-size)

        """
        super().__init__(
            agent_name=agent_name, obs_hist_length=obs_hist_length, **mod_kwargs
        )
        self.metadata = {"mod_kwargs": mod_kwargs}
        self.obs_history = []  # Initialize observation history to update weights later
        self.grad_history = []

        self.gamma = discount
        self.threshold = threshold
        self.learning_rate = lr_td
        self.room_width = room_width
        self.room_depth = room_depth
        self.state_density = state_density
        twoD = twoD
        self.initial_obs_variable = None
        self.reset()
        # Variables for the SR-agent state space
        self.resolution_depth = int(self.state_density * self.room_depth)
        self.resolution_width = int(self.state_density * self.room_width)
        self.x_array = np.linspace(
            -self.room_width / 2, self.room_width / 2, num=self.resolution_width
        )
        self.y_array = np.linspace(
            self.room_depth / 2, -self.room_depth / 2, num=self.resolution_depth
        )
        self.mesh = np.array(np.meshgrid(self.x_array, self.y_array))
        self.xy_combinations = self.mesh.T.reshape(-1, 2)
        self.width = int(self.room_width * self.state_density)
        self.depth = int(self.room_depth * self.state_density)
        self.n_state = int(self.depth * self.width)
        self.obs_history = []
        if twoD:
            self.create_transmat(self.state_density, "2D_env")

    def reset(self):
        """Initialize the successor matrices, normalized transition matrix and
        observation variables (history and initialisation)
        """
        self.srmat = []
        self.srmat_sum = []
        self.srmat_ground = []
        self.srmat_full_td = []
        self.transmat_norm = []
        self.initial_obs_variable = None
        self.obs_history = []  # Reset observation history

    def obs_to_state(self, pos: np.ndarray):
        """Converts the agent's position in the environment to the agent's
        position in the SR-agent state space.

        Parameters
        ----------
        pos: array (2,1)
            array containing the observed position of the agent in the environment

        Returns
        -------
        curr_state: int
            integer corresponding to the position in the SR-agent state space

        """
        np.arange(self.n_state).reshape(self.depth, self.width)

        diff = self.xy_combinations - pos[np.newaxis, ...]
        dist = np.sum(diff**2, axis=1)
        index = np.argmin(dist)
        curr_state = index
        return curr_state

    def act(self, obs):
        """The base model executes one of four action (up-down-right-left) with
        equal probability. This is used to move on the rectangular environment
        states space (transmat).

        Parameters
        ----------
        obs: array (2,1)
            Observation from the environment class needed to choose the right action
            (Here the position).

        Returns
        -------
        action : array (2,1)
            Action value (Direction of the agent step) in this case executes one of
            four action (up-down-right-left) with equal probability.

        """
        self.obs_history.append(obs)
        if len(self.obs_history) >= self.obs_hist_length:
            self.obs_history = [
                obs,
            ]

        if len(obs) == 0:
            action = None
        else:
            action = np.random.normal(scale=self.agent_step_size, size=(2,))
            arrow = [[0, 1], [0, -1], [1, 0], [-1, 0]]
            action = np.random.normal(scale=0.1, size=(2,))
            diff = action - arrow
            dist = np.sum(diff**2, axis=1)
            index = np.argmin(dist)
            action = arrow[index]
            self.next_state = self.obs_to_state(obs)
            action = np.array(action)
        return action

    def get_T_from_M(self, M: np.ndarray):
        """Compute the transition matrix from the computationally simulated
        successor matrix M.

        Parameters
        ----------
        M: array (n_state,n_state)
            Successor representation matrix M

        Returns
        -------
        T: array (n_state,n_state)
             The computed transition matrix from the successor representation matrix M

        """
        T = (1 / self.gamma) * np.linalg.inv(M) @ (M - np.eye(self.n_state))
        return T

    def create_transmat(
        self, state_density: float, name_env: str, plotting_variable: bool = False
    ):
        """Creates the normalised transition matrix for a rectangular
        environment '2D_env'.

        Parameters
        ----------
        state_density : float
            Density of SR-agent states (should be proportional to the step size).
        name_env : str
            Name of the environment type to create. Currently only ``'2D_env'``
            is supported; add new types here if extending the state space.
        plotting_variable : bool
            If True, plot the normalised transition matrix.

        Returns
        -------
        transmat_norm : np.ndarray of shape (n_state, n_state)
            Normalised transition matrix.

        """
        if name_env == "2D_env":
            adjmat_triu = np.zeros((self.n_state, self.n_state))
            node_layout = np.arange(self.n_state).reshape(self.depth, self.width)
            np.linspace(0, np.min([self.depth / self.width, 1]), num=self.depth)
            np.linspace(0, np.min([self.width / self.depth, 1]), num=self.width)
            self.xy = []

            for i in range(self.depth):
                for j in range(self.width):
                    s = node_layout[i, j]
                    neighbours = []
                    if i - 1 >= 0:
                        neighbours.append(node_layout[i - 1, j])
                    if i + 1 < self.depth:
                        neighbours.append(node_layout[i + 1, j])
                    if j - 1 >= 0:
                        neighbours.append(node_layout[i, j - 1])
                    if j + 1 < self.width:
                        neighbours.append(node_layout[i, j + 1])
                    adjmat_triu[s, neighbours] = 1

            transmat = adjmat_triu + adjmat_triu.T
            transmat = np.array(transmat, dtype=np.float64)
            row_sums = np.sum(transmat, axis=1)
            row_sums[row_sums == 0] = 1
            self.transmat_norm = transmat / row_sums.reshape(-1, 1)

        # Initial srmat
        self.srmat = np.eye(self.n_state)

        if plotting_variable is True:
            f, ax = plt.subplots(1, 1, figsize=(14, 5))
            ax.imshow(self.transmat_norm, interpolation="nearest", cmap="jet")

        return self.transmat_norm

    def successor_rep_solution(self):
        """Compute closed form solution of successor representation matrix
        using geometric sums.

        Returns
        -------
            srmat_ground: (n_state, n_state) numpy array,
                Successor representation matrix

        """
        transmat_type = np.array(self.transmat_norm, dtype=np.float64)

        self.srmat_ground = np.linalg.inv(
            np.eye(self.n_state) - self.gamma * transmat_type
        )
        return self.srmat_ground

    def successor_rep_sum(self):
        """Compute the successor representation using successive additive
        update.

        Returns
        -------
            srmat_sum: (n_state, n_state) numpy array, successor representation matrix

        """
        self.srmat_sum = np.zeros_like(self.transmat_norm)
        keep_going = True
        while keep_going:
            new_srmat = self.gamma * self.transmat_norm.dot(self.srmat_sum) + np.eye(
                self.n_state
            )
            update = new_srmat - self.srmat_sum
            self.srmat_sum = new_srmat
            if np.max(np.abs(update)) < self.threshold:
                keep_going = False

        return self.srmat_sum

    def update(self):
        """Compute the successor representation matrix using TD learning while
        interacting with the environment.

        Returns
        -------
            srmat: (n_state, n_state) successor representation matrix

        """
        if hasattr(self, "next_state"):
            if self.initial_obs_variable is None:
                self.curr_state = self.next_state
                self.initial_obs_variable = True
            next_state = self.next_state
            self.n_state = self.transmat_norm.shape[0]
            a = np.array(self.curr_state)
            x = a.flatten()
            b = np.eye(self.n_state)[x, : self.n_state]
            L = b.reshape(a.shape + (self.n_state,))
            curr_state_vec = L

            # TD update of the row of the current state: M[s, :] is the expected
            # discounted future occupancy of every state when starting from s
            td_error = (
                curr_state_vec
                + self.gamma * self.srmat[next_state, :]
                - self.srmat[self.curr_state, :]
            )
            self.srmat[self.curr_state, :] = (
                self.srmat[self.curr_state, :] + self.learning_rate * td_error
            )

            self.grad_history.append(np.sqrt(np.sum(td_error**2)))
            self.curr_state = next_state
            return {"state_td_error": td_error}

    def update_successor_rep_td_full(self, n_episode: int = 100, t_episode: int = 100):
        """Compute the successor representation matrix using TD learning.

        Returns
        -------
            srmat_full: (n_state, n_state)
                successor representation matrix

        """
        random_state = np.random.RandomState(1234)
        t_elapsed = 0
        srmat0 = np.eye(self.n_state)
        srmat_full = srmat0.copy()
        for i in range(n_episode):
            curr_state = random_state.randint(self.n_state)
            for j in range(t_episode):
                a = np.array([curr_state])
                x = a.flatten()
                b = np.eye(self.n_state)[x, : self.n_state]
                L = b.reshape(a.shape + (self.n_state,))
                curr_state_vec = L
                random_state.multinomial(1, self.transmat_norm[curr_state, :])
                next_state = np.where(
                    random_state.multinomial(1, self.transmat_norm[curr_state, :])
                )[0][0]

                # TD update of the row of the current state (see update)
                srmat_full[curr_state, :] = srmat_full[
                    curr_state, :
                ] + self.learning_rate * (
                    curr_state_vec[0]
                    + self.gamma * srmat_full[next_state, :]
                    - srmat_full[curr_state, :]
                )
                curr_state = next_state
                t_elapsed += 1
                self.srmat_full_td = srmat_full
        return self.srmat_full_td

    def get_rate_map_matrix(
        self,
        sr_matrix=None,
        eigen_vector: int = 10,
    ):
        """Rate map given by one eigenvector of the successor representation.

        Parameters
        ----------
        sr_matrix : np.ndarray, optional
            Successor-representation matrix. If None, the closed form solution
            is used.
        eigen_vector : int
            Index of the eigenvector, sorted by decreasing eigenvalue (0 is the
            eigenvector with the largest eigenvalue, higher indices give finer
            spatial patterns)

        Returns
        -------
        r_out_im : np.ndarray
            (resolution_depth, resolution_width) rate map. Image convention:
            columns go from min to max x and rows from max y (first row, top of
            the arena) to min y, so plt.imshow shows the arena upright, matching
            the experimental rate maps

        """
        if sr_matrix is None:
            sr_matrix = self.successor_rep_solution()
        # Eigenvectors of the symmetrised SR are real and orthogonal. A learned SR
        # is not symmetric (e.g. uneven occupancy), and np.linalg.eig would return
        # complex eigenvectors in an arbitrary order
        sr_sym = (sr_matrix + sr_matrix.T) / 2
        evals, evecs = np.linalg.eigh(sr_sym)
        order = np.argsort(evals)[::-1]
        r_out_im = (
            evecs[:, order[eigen_vector]]
            .reshape((self.resolution_width, self.resolution_depth))
            .T
        )
        return r_out_im

    def eigenvector_similarity(
        self, sr_matrix: np.ndarray, reference_sr: np.ndarray = None, n_eigenvectors=20
    ):
        """Similarity between the spatial patterns (eigenvectors) of two SR
        matrices.

        Computed as the mean cosine of the principal angles between the
        subspaces spanned by eigenvectors 1 to n_eigenvectors of each
        (symmetrised) SR, sorted by decreasing eigenvalue. Eigenvector 0, which is
        nearly constant over the arena, is excluded. Comparing subspaces rather
        than single eigenvectors makes the measure insensitive to mixing between
        eigenvectors with (nearly) equal eigenvalues.

        Parameters
        ----------
        sr_matrix : np.ndarray
            (n_state, n_state) successor representation matrix, e.g. learned with TD
        reference_sr : np.ndarray, optional
            (n_state, n_state) reference SR. If None, the closed form solution for a
            random walk is used
        n_eigenvectors : int
            Number of eigenvectors to compare

        Returns
        -------
        similarity : float
            1 for identical patterns, close to 0 for unrelated patterns

        """
        if reference_sr is None:
            reference_sr = self.successor_rep_solution()

        def top_eigenvectors(M):
            evals, evecs = np.linalg.eigh((M + M.T) / 2)
            order = np.argsort(evals)[::-1]
            return evecs[:, order[1 : n_eigenvectors + 1]]

        overlap = top_eigenvectors(sr_matrix).T @ top_eigenvectors(reference_sr)
        return float(np.mean(np.linalg.svd(overlap, compute_uv=False)))

    def plot_transition(self, T=None, save_path: str = None, ax: mpl.axes.Axes = None):
        """Plot the input matrix and compare it to the transition matrix from
        the rectangular environment states space (rectangular- transmat). (If a
        new state space type is added please update this function)

        Parameters
        ----------
        T : array, optional
            Transition matrix to plot alongside the environment's transition
            matrix. If None, it is derived from ``self.srmat``.
        save_path : str, optional
            Path to save the figure. If None, the figure is not saved.
        ax : mpl.axes.Axes, optional
            Axes to plot into. If None, a new figure is created.

        Returns
        -------
        ax : mpl.axes.Axes
            Axes containing the plots.

        """
        if T is None:
            T = self.get_T_from_M(self.srmat)
        if ax is None:
            f, ax = plt.subplots(1, 2, figsize=(14, 5))
            make_plot_rate_map(
                self.transmat_norm,
                ax[0],
                "Transition matrix",
                "states",
                "states",
                "State occupency",
            )
            make_plot_rate_map(
                T,
                ax[1],
                "Transition calculated from SR matrix",
                "states",
                "states",
                "State occupency",
            )
        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close("all")
        return ax

    def plot_rate_map(
        self,
        sr_matrix=None,
        eigen_vectors: Union[int, list, tuple] = None,
        ax: mpl.axes.Axes = None,
        save_path: str = None,
    ):
        """Plot the successor-representation rate map(s) for given eigenvectors.

        Parameters
        ----------
        sr_matrix : np.ndarray, optional
            Successor-representation matrix to use. If None, the stored SR
            solution is used.
        eigen_vectors : int or list or tuple, optional
            Index (or indices) of the eigenvector(s) to plot. If None, a
            random index between 5 and 19 is chosen.
        ax : mpl.axes.Axes or array of Axes, optional
            Axes to plot into. Created automatically if None.
        save_path : str, optional
            Path to save the figure. Figure is not saved if None.

        Returns
        -------
        ax : mpl.axes.Axes or array of Axes
            Axes containing the rate-map plot(s).

        """
        if eigen_vectors is None:
            eigen_vectors = random.randint(5, 19)

        if isinstance(eigen_vectors, int):
            rate_map_mat = self.get_rate_map_matrix(
                sr_matrix, eigen_vector=eigen_vectors
            )

            if ax is None:
                f, ax = plt.subplots(1, 1, figsize=(4, 5))
            make_plot_rate_map(
                rate_map_mat,
                ax,
                "Rate map: Eig" + str(eigen_vectors),
                "width",
                "depth",
                "Firing rate",
            )
        else:
            if ax is None:
                f, ax = plt.subplots(
                    1, len(eigen_vectors), figsize=(4 * len(eigen_vectors), 5)
                )
            if isinstance(ax, mpl.axes.Axes):
                ax = [
                    ax,
                ]
            for i, eig in enumerate(eigen_vectors):
                rate_map_mat = self.get_rate_map_matrix(sr_matrix, eigen_vector=eig)
                make_plot_rate_map(
                    rate_map_mat,
                    ax[i],
                    "Rate map: " + "Eig" + str(eig),
                    "width",
                    "depth",
                    "Firing rate",
                )
        if save_path is None:
            pass
        else:
            plt.savefig(save_path, bbox_inches="tight")
            return ax

"""Implementation for Weber and Sprekeler 2018
Learning place cells, grid cells and invariances with excitatory and inhibitory
plasticity
https://doi.org/10.7554/eLife.34560.001

This implementation can interact with environments from the package as shown in the
examples jupyter notebook.
Check examples/testing_weber_model.ipynb
"""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from neuralplayground.plotting.plot_utils import make_plot_rate_map

from .agent_core import RatMovementAgent


def _matmul(a: np.ndarray, b: np.ndarray):
    """Matrix product a @ b ignoring spurious floating point warnings.

    Some BLAS backends (e.g. Apple Accelerate used by numpy on macOS) raise
    "divide by zero / overflow / invalid value encountered in matmul" warnings
    for perfectly finite inputs and outputs. These are silenced here, and a
    warning is raised only if the result actually contains non-finite values.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        result = a @ b
    if not np.all(np.isfinite(result)):
        warnings.warn(
            "Non-finite values in Weber2018 rates, the weights may have diverged",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


class Weber2018(RatMovementAgent):
    """Implementation for Weber and Sprekeler 2018
    Learning place cells, grid cells and invariances with excitatory and inhibitory
    plasticity https://doi.org/10.7554/eLife.34560.001

    This implementation can interact with environments from the package as shown in the
    examples jupyter notebook.
    ...

    Attributes
    ----------
    mod_kwargs : dict
        Model parameters, please refer to ExcInhPlasticity.__init__ parameters
    inh_cell_list: ndarray
        Ni x (self.resolution**2) with tuning curves for each inhibitory neuron and
        each pixel in the 2D array
    exc_cell_list: ndarray
        Ne x (self.resolution**2) with tuning curves for each excitatory neuron and
        each pixel in the 2D array
    wi: ndarray
        (Ni, ) with inhibitory weights
    we: ndarray
        (Ne, ) with excitatory weights
    init_we_sum: float
        init normalization factor to maintain norm of excitatory weights constant
    obs_history: list
        List of past observations while interacting with the environment in the act
        method
    global_steps: int
        Record of number of updates done on the weights
    inh_rates_functions: list
        List of parameters of Gaussian functions in tuning curves for each inhibitory
        neuron
    exc_rates_functions: list
        List of parameters of Gaussian functions in tuning curves for each excitatory
        neuron

    Methods
    -------
    reset(self)
        Initialize weights, tuning curves and global counter for weights updates done
    generate_tuning_curves(self, n_curves, cov_scale, Nf, alpha)
        Generate tuning curves as a combination of Gaussians
        for a given number of neurons, covariance, number of Gaussian per tuning curve
        and height
    get_output_rates(self, pos)
        Compute firing rate of the output neuron for the specific position, equation 1
    get_rates(self, cell_list, pos)
        Get firing rate if input neurons at the given position by finding the pixel
        that is closest
        to the position given
    get_full_output_rate(self)
        It computes equation 1 (or 4) for all available pixels at the same time taking
        advantage of broadcasting
    update(self)
        Update weights using hebbian plasticity according to equation 2 for excitatory
        weights and equation 3 for inhibitory weights for a given position
    full_average_update(self, exc_normalization=True)
        Update weights using hebbian plasticity according to equation 2 for excitatory
        weights and equation 3 for inhibitory weights for all available positions
        in the grid
    full_update(self, exc_normalization=True)
        Update weights using hebbian plasticity according to equation 2 for excitatory
        weights and equation 3, but using self.update function as a sub routine
    plot_rate_map(self, save_path=None)
        Plot current rates and an example of inhibitory and excitatory neuron

    """

    def __init__(
        self,
        model_name: str = "ExcInhibPlastic",
        agent_step_size: float = 0.1,
        exc_eta: float = 2e-4,
        inh_eta: float = 8e-4,
        Ne: int = 4900,
        Ni: int = 1225,
        Nef: int = 1,
        Nif: int = 1,
        alpha_i: float = 1,
        alpha_e: float = 1,
        we_init: float = 1.0,
        wi_init: float = 1.5,
        sigma_exc: np.array = np.array([0.05, 0.05]),
        sigma_inh: np.array = np.array([0.1, 0.1]),
        ro: float = 1,
        room_width: float = 20.0,
        room_depth: float = 20.0,
        resolution: int = 100,
        disable_tqdm: bool = False,
        obs_hist_length: int = 1000,
        take_fixed_point_weights: bool = True,
        symmetric_centers: bool = True,
        center_overlap_factor: float = 3.0,
        **mod_kwargs,
    ):
        """Refer to Table 1 and Table 2 from the paper for best parameter
        selection. Defaults follow the 2D place-to-grid cell simulation of the
        original implementation (https://github.com/sim-web/spatial_patterns).

        Parameters
        ----------
        model_name : str
            Name of the specific instantiation of the ExcInhPlasticity class
        Parameters of the model from Weber and Sprekeler 2018
            https://doi.org/10.7554/eLife.34560.001
            agent_step_size: float
                Size of movement by the agent within the environment
            exc_eta: float
                Excitatory learning rate (equation 2). The old name ``etaexc`` is
                still accepted
            inh_eta: float
                Inhibitory learning rate (equation 3). The old name ``etainh`` is
                still accepted
            Ne: int
                Number of excitatory neurons (equation 1)
            Ni: int
                Number of inhibitory neurons (equation 1)
            Nef: int
                Number of Gaussians in the spatial tuning of excitatory neurons
                (Table 1)
            Nif: int
                Number of Gaussians in the spatial tuning of inhibitory neurons
                (Table 2)
            alpha_e: float
                Gaussian height of Gaussian functions in spatial tuning for
                excitatory neurons (equation 12)
            alpha_i: float
                Gaussian height of Gaussian functions in spatial tuning for
                inhibitory neurons (equation 12)
            we_init: float
                Initial weights for excitatory neurons (Tables 1 and 2)
            wi_init: float
                Initial weights for inhibitory neurons (Tables 1 and 2). Only used
                if take_fixed_point_weights is False
            sigma_exc: float or ndarray (2,)
                Standard deviation of Gaussian functions in excitatory tuning curves
                (equation 12), as a fraction of the largest side of the room
            sigma_inh: float or ndarray (2,)
                Standard deviation of Gaussian function in inhibitory tuning curves
                (equation 12), as a fraction of the largest side of the room
            ro: float
                Target rate of the output neuron (equation 3)
            room_width: float
                room width specified by the environment
                (see examples/testing_weber_model.ipynb)
            room_depth: float
                room depth specified by the environment
                (see examples/testing_weber_model.ipynb)
            resolution: int
                Number of spatial bins along the room width used to discretise the
                input tuning curves
            take_fixed_point_weights: bool
                If True (default), the initial inhibitory weights are chosen so that
                the average output rate over the arena equals the target rate ro,
                as in the original implementation. If False, wi_init is used
            symmetric_centers: bool
                If True (default), the centres of the input tuning curves are placed
                on a randomly distorted lattice (each centre shifted by up to half
                the lattice spacing), as in the original implementation. If False,
                centres are sampled uniformly at random
            center_overlap_factor: float
                Input centres extend center_overlap_factor * sigma beyond the walls
                of the room to reduce boundary effects (default 3, as in the
                original implementation)

        """
        # Backwards compatibility with the old names of the learning rates
        exc_eta = mod_kwargs.pop("etaexc", exc_eta)
        inh_eta = mod_kwargs.pop("etainh", inh_eta)
        mod_kwargs["agent_step_size"] = agent_step_size
        super().__init__(
            model_name=model_name,
            obs_hist_length=obs_hist_length,
            room_width=room_width,
            room_depth=room_depth,
            **mod_kwargs,
        )
        self.agent_step_size = agent_step_size
        self.metadata = {"mod_kwargs": mod_kwargs}
        self.etaexc = exc_eta
        self.etainh = inh_eta
        self.Ne = Ne
        self.Ni = Ni
        self.Nef = Nef
        self.Nif = Nif
        self.alpha_i = alpha_i
        self.alpha_e = alpha_e
        self.we_init = we_init
        self.wi_init = wi_init
        self.sigma_exc = sigma_exc
        self.sigma_inh = sigma_inh
        self.resolution = resolution
        self.disable_tqdm = disable_tqdm
        self.room_width = room_width
        self.room_depth = room_depth
        self.ro = ro
        self.take_fixed_point_weights = take_fixed_point_weights
        self.symmetric_centers = symmetric_centers
        self.center_overlap_factor = center_overlap_factor
        self.obs_history = []  # Initialize observation history to update weights later
        self.grad_history = []

        self.resolution_width = self.resolution
        self.resolution_depth = int(
            self.resolution * (self.room_depth / self.room_width)
        )

        self.x_array = np.linspace(
            -self.room_width / 2, self.room_width / 2, num=self.resolution_width
        )
        self.y_array = np.linspace(
            self.room_depth / 2, -self.room_depth / 2, num=self.resolution_depth
        )
        self.mesh = np.array(np.meshgrid(self.x_array, self.y_array))
        self.xy_combinations = self.mesh.T.reshape(-1, 2)
        self.reset()

    def reset(self):
        """Initialize tuning curves, weights and global counter for weights
        updates done.
        """
        self.global_steps = 0  # Reset global steps
        self.obs_history = []  # Reset observation history
        self.grad_history = []

        # Initialize tuning functions
        self.inh_rates_functions, self.inh_cell_list = self.generate_tuning_curves(
            n_curves=self.Ni, cov_scale=self.sigma_inh, Nf=self.Nif, alpha=self.alpha_i
        )
        self.exc_rates_functions, self.exc_cell_list = self.generate_tuning_curves(
            n_curves=self.Ne, cov_scale=self.sigma_exc, Nf=self.Nef, alpha=self.alpha_e
        )

        # Initialize weights, uniformly within +-5% of the initial value
        self.we = np.random.uniform(
            low=self.we_init - 0.05 * self.we_init,
            high=self.we_init + 0.05 * self.we_init,
            size=(self.Ne,),
        )
        if self.take_fixed_point_weights:
            wi_center = self.get_fixed_point_inh_weight()
        else:
            wi_center = self.wi_init
        self.wi = np.random.uniform(
            low=wi_center - 0.05 * wi_center,
            high=wi_center + 0.05 * wi_center,
            size=(self.Ni,),
        )
        self.init_we_sum = np.sqrt(
            np.sum(self.we**2) + 1e-8
        )  # Keep track of normalization constant

    def get_fixed_point_inh_weight(self):
        """Initial inhibitory weight for which the output rate, averaged over
        the arena, equals the target rate ro (as in the original
        implementation, take_fixed_point_weights=True).

        Returns
        -------
        wi_fixed_point: float
            Initial inhibitory weight (rectified to be non-negative)

        """
        mean_exc_input = np.mean(np.sum(self.exc_cell_list, axis=0))
        mean_inh_input = np.mean(np.sum(self.inh_cell_list, axis=0))
        wi_fixed_point = (self.we_init * mean_exc_input - self.ro) / mean_inh_input
        return max(wi_fixed_point, 0.0)

    def _distorted_lattice(self, n_points: int, limit: np.ndarray):
        """Centres on a lattice covering [-limit, limit], each shifted randomly
        by up to half the lattice spacing, as get_equidistant_positions with
        distortion='half_spacing' in the original implementation.

        Parameters
        ----------
        n_points: int
            Number of centres
        limit: ndarray (2,)
            Half-size of the region covered by the centres in x and y

        Returns
        -------
        centers: ndarray (n_points, 2)
            x, y coordinates of the centres

        """
        nx = max(int(round(np.sqrt(n_points * limit[0] / limit[1]))), 1)
        ny = int(np.ceil(n_points / nx))
        n_per_dim = np.array([nx, ny])
        # Points are half a lattice spacing away from the limits
        xs = np.linspace(-limit[0] + limit[0] / nx, limit[0] - limit[0] / nx, nx)
        ys = np.linspace(-limit[1] + limit[1] / ny, limit[1] - limit[1] / ny, ny)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.stack([xx.ravel(), yy.ravel()], axis=1)
        distortion = limit / np.maximum(n_per_dim - 1, 1)
        centers = centers + np.random.uniform(-distortion, distortion, centers.shape)
        if centers.shape[0] > n_points:
            keep = np.random.choice(centers.shape[0], n_points, replace=False)
            centers = centers[keep]
        return centers

    def generate_tuning_curves(
        self, n_curves: int, cov_scale: float, Nf: int, alpha: float
    ):
        """Generate tuning curves as a combination of Gaussians for a given
        number of neurons, covariance, number of Gaussian per tuning curve and
        height.

        Parameters
        ----------
        n_curves: int
            Number of neurons (Ne or Ni in __init__)
        cov_scale: float or ndarray (2,)
            Standard deviation of Gaussian functions of each neuron tuning curves
            (sigma_exc or sigma_inh in __init__), as a fraction of the largest side
            of the room
        Nf: int
            Number of Gaussians in the spatial tuning of each neuron
            (Nef or Nif in __init__)
        alpha: float
            Height of Gaussian functions in spatial tuning for neurons
            (alpha_i or alpha_e in __init__)

        Returns
        -------
        function_list: list
            List with parameters (mean, covariance) of each gaussian in the tuning
            curve of each neuron
        cell_list: numpy ndarray
            n_curves x (number of pixels) with tuning curves for each neuron and
            each pixel in the 2D array

        """
        room_scale = max(self.room_width, self.room_depth)
        sigma = np.broadcast_to(np.asarray(cov_scale, dtype=float) * room_scale, (2,))
        cov = np.diag(sigma**2)
        # Centres extend beyond the walls to avoid border effects
        limit = (
            np.array([self.room_width / 2.0, self.room_depth / 2.0])
            + self.center_overlap_factor * sigma
        )
        if self.symmetric_centers:
            centers = np.concatenate(
                [self._distorted_lattice(n_curves, limit) for _ in range(Nf)], axis=0
            )
            if Nf > 1:
                centers = np.random.permutation(centers)
        else:
            centers = np.random.uniform(-limit, limit, size=(n_curves * Nf, 2))
        centers = centers.reshape(n_curves, Nf, 2)

        cell_list = np.zeros((n_curves, self.xy_combinations.shape[0]))
        function_list = []
        for i in tqdm(range(n_curves), disable=self.disable_tqdm):
            # Gaussians of height alpha (equation 12)
            diff = self.xy_combinations[np.newaxis, :, :] - centers[i, :, np.newaxis, :]
            cell_list[i] = alpha * np.sum(
                np.exp(-np.sum(diff**2 / (2 * sigma**2), axis=-1)), axis=0
            )
            function_list.append([[centers[i, j], cov] for j in range(Nf)])
        return function_list, cell_list

    def _get_position_index(self, pos: np.ndarray):
        """Index of the pixel closest to the given position."""
        diff = self.xy_combinations - np.asarray(pos, dtype=float)[np.newaxis, :2]
        return np.argmin(np.sum(diff**2, axis=1))

    def get_output_rates(self, pos: np.ndarray):
        """Compute firing rate of the output neuron for the specific position,
        equation 1.

        Parameters
        ----------
        pos : ndarray
            (2,) array with x, y coordinates

        Returns
        -------
        r_out : float
            output neuron firing rate in equation 1 (or equation 4), rectified to
            be non-negative

        """
        index = self._get_position_index(pos)
        r_out = _matmul(self.we, self.exc_cell_list[:, index]) - _matmul(
            self.wi, self.inh_cell_list[:, index]
        )
        return max(r_out, 0.0)

    def get_rates(self, cell_list: np.ndarray, pos: np.ndarray):
        """Get firing rate if input neurons at the given position by finding
        the pixel that is closest to the position given.

        Parameters
        ----------
        cell_list : numpy ndarray
            n_curves x (number of pixels) with tuning curves for each neuron and each
            pixel in the 2D array
        pos : ndarray
            (2,) array with x, y coordinates

        Returns
        -------
        rout : ndarray
            (number_of_neurons, ) array with the output firing rate for each of the
            tuning curves at position pos

        """
        index = self._get_position_index(pos)
        return np.maximum(cell_list[:, index], 0.0)  # negatives to zero

    def get_full_output_rate(self):
        """It computes equation 1 (or 4) for all available pixels at the same
        time taking advantage of broadcasting.

        Returns
        -------
        r_out: ndarray
            (number of pixels, ) with output firing rate at each available position

        """
        r_out = _matmul(self.we, self.exc_cell_list) - _matmul(
            self.wi, self.inh_cell_list
        )
        return np.maximum(r_out, 0.0)

    def _clip_and_normalize_weights(self, exc_normalization: bool):
        """Set negative weights to zero, then normalise excitatory weights to
        keep their L2 norm constant (same order as the original implementation).
        """
        self.we = np.maximum(self.we, 0.0)
        self.wi = np.maximum(self.wi, 0.0)
        if exc_normalization:
            self.we = self.init_we_sum / np.sqrt(np.sum(self.we**2) + 1e-8) * self.we

    def update(self, exc_normalization: bool = True, pos: np.ndarray = None):
        """Update weights using hebbian plasticity according to equation 2 for
        excitatory weights and equation 3 for inhibitory weights for a given
        position.

        Parameters
        ----------
        exc_normalization : bool
            If True, excitatory weights are L2-normalised after each update.
        pos : np.ndarray, optional
            Position at which to evaluate the update. Defaults to None, in
            which case the last entry in ``obs_history`` is used.

        Returns
        -------
        dict or None
            Dictionary with keys ``'delta_we'`` and ``'delta_wi'`` containing
            the weight updates, or None if ``pos`` is empty.

        """
        if pos is None:
            pos = self.obs_history[-1]
        if len(pos) == 0:
            return None

        index = self._get_position_index(pos)
        exc_rates = self.exc_cell_list[:, index]
        inh_rates = self.inh_cell_list[:, index]
        r_out = max(_matmul(self.we, exc_rates) - _matmul(self.wi, inh_rates), 0.0)
        # Excitatory weights update (eq 2)
        delta_we = self.etaexc * exc_rates * r_out
        # Inhibitory weights update (eq 3)
        delta_wi = self.etainh * inh_rates * (r_out - self.ro)
        self.grad_history.append(np.sqrt(np.sum(delta_we**2) + np.sum(delta_wi**2)))

        self.we = self.we + delta_we
        self.wi = self.wi + delta_wi
        self._clip_and_normalize_weights(exc_normalization)
        return {"delta_we": delta_we, "delta_wi": delta_wi}

    def full_average_update(self, exc_normalization: bool = True):
        """Update weights using hebbian plasticity according to equation 2 for
        excitatory weights and equation 3 for inhibitory weights for all
        available positions in the grid.

        Parameters
        ----------
        exc_normalization : bool
            True if excitatory weights are normalized after each update

        """
        n_pixels = self.xy_combinations.shape[0]
        r_out = self.get_full_output_rate()
        r_out = r_out[..., np.newaxis]
        # Excitatory weights update (eq 2)
        delta_we = self.etaexc * _matmul(self.exc_cell_list, r_out) / n_pixels
        # Inhibitory weights update (eq 3)
        delta_wi = self.etainh * _matmul(self.inh_cell_list, r_out - self.ro) / n_pixels

        self.we = self.we + delta_we[:, 0]
        self.wi = self.wi + delta_wi[:, 0]
        self._clip_and_normalize_weights(exc_normalization)

    def full_update(self, exc_normalization: bool = True):
        """Update weights using hebbian plasticity according to equation 2 for
        excitatory weights and equation 3, but using self.update function as a
        sub routine.

        Parameters
        ----------
        exc_normalization : bool
            True if excitatory weights are normalized after each update

        """
        random_permutation = np.arange(self.xy_combinations.shape[0])
        xy_array = self.xy_combinations[
            random_permutation, :
        ]  # All points (x, y) in the grid
        for i in range(self.xy_combinations.shape[0]):
            self.update(exc_normalization=exc_normalization, pos=xy_array[i, :])

    def get_rate_map_matrix(
        self,
    ):
        """Get the ratemap matrix of the network.

        Returns
        -------
        ratemap_matrix : ndarray
            (self.resolution_depth, self.resolution_width) with the ratemap matrix.
            Image convention: columns go from min to max x and rows from max y
            (first row, top of the arena) to min y, so plt.imshow shows the arena
            upright, matching the experimental rate maps

        """
        r_out_im = self.get_full_output_rate()
        return self._to_image(r_out_im)

    def _to_image(self, values: np.ndarray):
        """Reshape values over xy_combinations into an image with rows along y
        (top = max y) and columns along x.
        """
        return values.reshape((self.resolution_width, self.resolution_depth)).T

    def plot_rate_map(self, save_path: str = None, ax: mpl.axes.Axes = None):
        """Plot the output-cell rate map.

        Parameters
        ----------
        save_path : str, optional
            Path to save the figure. Figure is not saved if None.
        ax : mpl.axes.Axes, optional
            Single axes object to plot into. Created automatically if None.

        Returns
        -------
        ax : mpl.axes.Axes or None
            Axes with the rate-map plot, or None if ``save_path`` was given.

        """
        if ax is None:
            f, ax = plt.subplots()
        make_plot_rate_map(
            self.get_rate_map_matrix(), ax, "Out rate", "width", "depth", "Firing rate"
        )

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close("all")
        else:
            return ax

    def plot_all_rates(self, save_path: str = None, ax: mpl.axes.Axes = None):
        """Plot excitatory, inhibitory and output rate maps side by side.

        Parameters
        ----------
        save_path : str, optional
            Path to save the figure. Figure is not saved if None.
        ax : np.ndarray of mpl.axes.Axes, shape (3,), optional
            Three axes to plot into (excitatory, inhibitory, output).
            Created automatically in a 1×3 figure if None.

        Returns
        -------
        ax : np.ndarray of mpl.axes.Axes or None
            Axes with the three rate-map plots, or None if ``save_path`` was
            given.

        """
        if ax is None:
            f, ax = plt.subplots(1, 3, figsize=(14, 5))

        exc_im = self._to_image(
            self.exc_cell_list[np.random.choice(self.exc_cell_list.shape[0]), ...]
        )
        inh_im = self._to_image(
            self.inh_cell_list[np.random.choice(self.inh_cell_list.shape[0]), ...]
        )
        make_plot_rate_map(exc_im, ax[0], "Exc rates", "width", "depth", "Firing rate")
        make_plot_rate_map(inh_im, ax[1], "Inh rates", "width", "depth", "Firing rate")
        make_plot_rate_map(
            self.get_rate_map_matrix(),
            ax[2],
            "Out rate",
            "width",
            "depth",
            "Firing rate",
        )

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close("all")
        else:
            return ax

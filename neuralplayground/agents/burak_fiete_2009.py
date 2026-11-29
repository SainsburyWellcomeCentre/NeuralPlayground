"""Implementation of Burak and Fiete (2009)
Accurate path integration in continuous attractor network models of grid cells.
PLoS Computational Biology 5(2): e1000291.
https://doi.org/10.1371/journal.pcbi.1000291

Re-implemented from the Methods section of the paper by Terence Nkoua Mackyta
as a project for the Wits Computational Neuroscience course (2026).

This implementation can interact with environments from the package as shown in
examples/wits_comp_neuro_2026/burak_fiete_2009_grid_cell_path_integration.ipynb

Short description of the model
------------------------------
An n x n sheet of neurons with purely inhibitory, centre-surround recurrent
connections. The uniform state is unstable and the activity settles into a
triangular lattice of bumps. Every translation of this lattice is an equally good
steady state (a continuous attractor), so the position of the lattice on the sheet
can store the animal's position. Each neuron has one of four preferred directions
(W, N, S, E). Its outgoing weights are shifted by ``weight_shift`` neurons along
that direction and its feed-forward drive is modulated by the animal's velocity
along that direction. When the animal moves, the lattice flows across the sheet
at a speed proportional to the animal's speed, so the network integrates velocity
into position (path integration). A single neuron then fires whenever the animal
is at one of the vertices of a triangular grid in the arena: a grid cell.

Equations (numbers refer to the paper)
--------------------------------------
* Rate dynamics (Eq. 1): tau ds_i/dt = -s_i + f(sum_j W_ij s_j + B_i),
  with f(x) = max(x, 0).
* Weights (Eqs. 2-3): W_ij = W0(x_i - x_j - l e_j),
  W0(x) = a exp(-gamma |x|^2) - exp(-beta |x|^2), beta = 3 / lambda_net^2.
* Feed-forward input (Eq. 4): B_i = A(x_i) (1 + alpha e_i . v).
* Input envelope for the aperiodic sheet (Eq. 5): A(x) = 1 in the middle of the
  sheet and decays smoothly to zero over a width ``envelope_width`` at the edge.
* Spiking version (Eq. 6): each neuron spikes with probability proportional to
  f(.) in every time step, each spike increments s_i, which otherwise decays with
  time constant tau. Sub-Poisson spiking (CV = 1 / sqrt(cv_m)) keeps every
  ``cv_m``-th event of a Poisson process running ``cv_m`` times faster.

Differences from the paper
--------------------------
* ``gamma_over_beta`` defaults to 1.10 instead of the printed 1.05: with the
  printed value and the l = 2 weight shift the uniform state is linearly stable
  in this implementation (see ``linear_gain``) and no lattice forms.
* The paper does not specify how many spikes correspond to one unit of
  rate-model activity. This is the ``spike_scale`` parameter (kappa): the spike
  rate is kappa f / tau and each spike adds 1 / kappa to s, so the mean field is
  the rate model for any kappa and the spiking noise scales as 1 / sqrt(kappa).
* The position of the lattice is read out from the phases of its two
  fundamental Fourier components instead of by following a single bump.
"""

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter

from .agent_core import AgentCore

# Preferred directions: name -> unit vector (x, y) on the neural sheet
DIRECTIONS = {
    "W": (-1.0, 0.0),
    "N": (0.0, 1.0),
    "S": (0.0, -1.0),
    "E": (1.0, 0.0),
}


def input_envelope(n: int, radius: float, width: float, a0: float = 4.0):
    """Feed-forward input envelope A(x) of Eq. 5 of the paper.

    Parameters
    ----------
    n : int
        Number of neurons along each side of the sheet.
    radius : float
        Radius R (in neurons) beyond which the input is zero.
    width : float
        Width (in neurons) of the region over which the input tapers to zero.
    a0 : float
        Steepness of the taper, the input is exp(-a0) at distance R.

    Returns
    -------
    envelope : ndarray (n, n)
        1 in the centre of the sheet, smoothly decaying to 0 at the edge.

    """
    c = np.arange(n) - n / 2.0
    x, y = np.meshgrid(c, c, indexing="xy")
    r = np.sqrt(x**2 + y**2)
    envelope = np.ones((n, n))
    taper = r >= radius - width
    envelope[taper] = np.exp(-a0 * ((r[taper] - radius + width) / width) ** 2)
    envelope[r > radius] = 0.0
    return envelope


class LatticeTracker(object):
    """Track the translation and orientation of a triangular activity lattice.

    If the lattice translates rigidly by D, the Fourier coefficient of the activity
    at a lattice wavevector k picks up a phase exp(-i k . D). Comparing the phases
    of two wavevectors at successive times gives the displacement D (in neurons).
    The tracker must be updated often enough that the lattice moves less than
    half a period between updates.
    """

    def __init__(self, n: int, periodic: bool, window_radius: float = None):
        """Parameters
        ----------
        n : int
            Number of neurons along each side of the sheet.
        periodic : bool
            True for a sheet with periodic boundaries (a torus).
        window_radius : float, optional
            Radius of the Hann window used on aperiodic sheets, so that only the
            well-formed central part of the lattice is used.

        """
        self.n, self.periodic = n, periodic
        c = np.arange(n) - n / 2.0
        self.x, self.y = np.meshgrid(c, c, indexing="xy")
        if periodic:
            self.window = np.ones((n, n))
        else:
            r = np.sqrt(self.x**2 + self.y**2)
            wr = 0.6 * n / 2.0 if window_radius is None else window_radius
            self.window = np.where(r < wr, 0.5 * (1 + np.cos(np.pi * r / wr)), 0.0)
        self.k = None
        self.phi = None
        self.displacement = np.zeros(2)
        self._basis = None

    def _coef(self, s: np.ndarray, k: np.ndarray):
        phase = k[0] * self.x + k[1] * self.y
        return np.sum(self.window * s * np.exp(-1j * phase))

    def _set_basis(self):
        self._basis = [
            self.window * np.exp(-1j * (k[0] * self.x + k[1] * self.y)) for k in self.k
        ]

    def _phases(self, s: np.ndarray):
        return np.array([np.angle(np.sum(s * b)) for b in self._basis])

    def _refine(self, s, k, span=0.03, step=0.003):
        """Local grid search for the wavevector maximising |F(k)| around k."""
        best, best_k = -1.0, k.copy()
        offsets = np.arange(-span, span + 1e-12, step)
        for dx in offsets:
            for dy in offsets:
                kk = k + np.array([dx, dy])
                value = abs(self._coef(s, kk))
                if value > best:
                    best, best_k = value, kk
        return best_k

    def fit_wavevectors(self, s: np.ndarray):
        """Estimate two of the three lattice wavevectors (60 degrees apart) from
        the power spectrum of the activity.
        """
        n = self.n
        pad = 4 * n
        power = np.abs(np.fft.fft2((s - s.mean()) * self.window, s=(pad, pad))) ** 2
        freqs = 2 * np.pi * np.fft.fftfreq(pad)
        kx, ky = np.meshgrid(freqs, freqs, indexing="xy")
        kr = np.sqrt(kx**2 + ky**2)
        power[kr < 2 * np.pi / (n / 2.0)] = 0.0  # remove very long wavelengths
        power[kr > 2 * np.pi / 4.0] = 0.0  # ignore periods below 4 neurons
        i0 = np.unravel_index(np.argmax(power), power.shape)
        k1 = np.array([kx[i0], ky[i0]])
        # second wavevector: strongest peak at about 60 degrees from k1
        angle = np.arctan2(ky, kx)
        a1 = np.arctan2(k1[1], k1[0])
        dangle = np.angle(np.exp(1j * (angle - a1 - np.pi / 3)))
        k1_norm = np.linalg.norm(k1)
        mask = (np.abs(dangle) < np.pi / 12) & (np.abs(kr - k1_norm) < 0.3 * k1_norm)
        i1 = np.unravel_index(np.argmax(np.where(mask, power, 0.0)), power.shape)
        k2 = np.array([kx[i1], ky[i1]])
        if self.periodic:
            # on a torus the wavevectors are integer multiples of 2 pi / n
            k1 = np.round(k1 * n / (2 * np.pi)) * 2 * np.pi / n
            k2 = np.round(k2 * n / (2 * np.pi)) * 2 * np.pi / n
        else:
            k1 = self._refine(s, k1)
            k2 = self._refine(s, k2)
        return np.stack([k1, k2])

    def start(self, s: np.ndarray):
        """Fit the lattice and set the current displacement to zero."""
        self.k = self.fit_wavevectors(s)
        self._set_basis()
        self.phi = self._phases(s)
        self.displacement = np.zeros(2)

    def update(self, s: np.ndarray):
        """Accumulate the displacement of the lattice since the last call."""
        phi = self._phases(s)
        dphi = np.angle(np.exp(1j * (phi - self.phi)))
        self.phi = phi
        self.displacement = self.displacement + np.linalg.solve(self.k, -dphi)
        return self.displacement

    def retune(self, s: np.ndarray):
        """Re-fit the wavevectors locally to follow slow rotations of the lattice
        (aperiodic sheets only). The accumulated displacement is kept.
        """
        if self.periodic:
            return
        self.k = np.stack([self._refine(s, k, span=0.012, step=0.002) for k in self.k])
        self._set_basis()
        self.phi = self._phases(s)

    def orientation(self):
        """Orientation of the lattice in radians, folded into [0, pi / 3)."""
        return np.arctan2(self.k[0, 1], self.k[0, 0]) % (np.pi / 3)

    def period(self):
        """Lattice period in neurons."""
        return 2 * np.pi / np.mean(np.linalg.norm(self.k, axis=1))


class BurakFiete2009(AgentCore):
    """Continuous attractor network model of grid cells (Burak and Fiete, 2009).

    The agent moves through an arena (by default with a smooth random foraging
    policy), and at every call of ``act`` it feeds the velocity it actually moved
    with since the previous observation into the network, which integrates it.

    Attributes
    ----------
    s : ndarray (n, n)
        Synaptic activation of every neuron on the sheet (population activity).
    tracker : LatticeTracker
        Reads out the displacement and orientation of the activity lattice.
    position_history, displacement_history, orientation_history : list
        Position of the animal, displacement of the lattice (neurons) and lattice
        orientation (radians) recorded at every call of ``act``.
    activity_history : list
        Activity (rate model) or spike count since the previous observation
        (spiking model) of the recorded neurons, at every call of ``act``.

    Methods
    -------
    reset(self)
        Clear the history and form a new lattice from a random initial state.
    act(self, obs, policy_func=None)
        Integrate the movement since the last observation and choose a new action.
    update(self)
        No plasticity in this model; the network is advanced in ``act``.
    integrate(self, velocity, duration, noise_drive=0.0)
        Run the network for ``duration`` seconds with a constant velocity input.
    velocity_response(self, speeds, duration=2.0, direction=(1.0, 0.0))
        Flow rate of the lattice as a function of the input speed.
    get_ratemap_matrix(self, neuron=0, bin_size=5.0, smooth=1.2)
        Occupancy normalised firing map of a recorded neuron.
    estimated_trajectory(self, gain=None)
        Position estimate obtained from the integrated flow of the lattice.

    """

    def __init__(
        self,
        agent_name: str = "BurakFiete2009",
        n: int = 128,
        periodic: bool = True,
        lambda_net: float = 13.0,
        a: float = 1.0,
        gamma_over_beta: float = 1.10,
        alpha: float = 0.10315,
        weight_shift: int = 2,
        tau: float = 0.010,
        dt: float = 0.0005,
        envelope_radius: float = None,
        envelope_width: float = None,
        envelope_a0: float = 4.0,
        spiking: bool = False,
        cv_m: int = 1,
        spike_scale: float = 1.0,
        room_width: float = 100.0,
        room_depth: float = 100.0,
        time_step_size: float = 0.02,
        units_per_meter: float = 100.0,
        speed_sigma: float = 0.25,
        speed_tau: float = 0.7,
        max_speed: float = 2.0,
        wall_margin: float = 2.0,
        recorded_neurons: list = None,
        track_every: int = 4,
        retune_every: int = 2000,
        form_pattern: bool = True,
        seed: int = 0,
        obs_hist_length: int = 1000,
        **mod_kwargs,
    ):
        """Parameters
        ----------
        agent_name : str
            Name of this instance of the agent.
        n : int
            Number of neurons along each side of the sheet (n x n neurons, even).
        periodic : bool
            If True the sheet has periodic boundaries (a torus), otherwise it is
            aperiodic and the input is tapered by the envelope of Eq. 5.
        lambda_net : float
            Sets the width of the connectivity, beta = 3 / lambda_net^2. The lattice
            period is roughly 1.25 lambda_net neurons.
        a : float
            Amplitude of the narrow Gaussian of W0 (a = 1: purely inhibitory).
        gamma_over_beta : float
            Ratio gamma / beta of the two Gaussian widths of W0 (paper: 1.05).
        alpha : float
            Velocity gain of the feed-forward input, with velocity in m/s.
        weight_shift : int
            Shift l (neurons) of the outgoing weights along the preferred direction.
        tau : float
            Neural time constant (s).
        dt : float
            Integration time step of the network (s).
        envelope_radius : float, optional
            Envelope radius R (neurons) for the aperiodic sheet. Default n / 2.
        envelope_width : float, optional
            Envelope taper width (neurons) for the aperiodic sheet. Default R,
            the smooth envelope that the paper uses for accurate integration.
        envelope_a0 : float
            Steepness a0 of the envelope taper.
        spiking : bool
            If True use the stochastic spiking dynamics instead of the rate model.
        cv_m : int
            Spiking regularity, the inter-spike interval CV is 1 / sqrt(cv_m).
        spike_scale : float
            Number of spikes per unit of rate-model activity (kappa). Sets the
            spiking noise level without changing the mean dynamics.
        room_width, room_depth : float
            Size of the arena (environment units), assumed centred at the origin.
        time_step_size : float
            Duration (s) of one environment step. Use env.time_step_size.
        units_per_meter : float
            Environment units per metre (100 if the arena is in cm).
        speed_sigma : float
            Standard deviation (m/s) of each velocity component of the default
            random foraging policy (an Ornstein-Uhlenbeck process).
        speed_tau : float
            Correlation time (s) of the foraging velocity.
        max_speed : float
            Observed movements faster than this (m/s), e.g. jumps between recording
            sessions, are not integrated.
        wall_margin : float
            The foraging policy turns back when closer than this to a wall.
        recorded_neurons : list of (row, col), optional
            Neurons whose activity is recorded along the trajectory. Default: the
            neuron at the centre of the sheet.
        track_every : int
            Network steps between updates of the lattice tracker.
        retune_every : int
            Network steps between orientation re-fits of the tracker.
        form_pattern : bool
            If True, form the lattice when the agent is created or reset.
        seed : int
            Seed of the random number generator.

        """
        super().__init__(
            agent_name=agent_name, obs_hist_length=obs_hist_length, **mod_kwargs
        )
        self.metadata = {"mod_kwargs": mod_kwargs}
        self.n, self.periodic = n, periodic
        self.lambda_net, self.a = lambda_net, a
        self.beta = 3.0 / lambda_net**2
        self.gamma = gamma_over_beta * self.beta
        self.gamma_over_beta = gamma_over_beta
        self.alpha, self.weight_shift = alpha, weight_shift
        self.tau, self.dt = tau, dt
        self.spiking, self.cv_m, self.spike_scale = spiking, cv_m, spike_scale
        self.room_width, self.room_depth = room_width, room_depth
        self.time_step_size = time_step_size
        self.units_per_meter = units_per_meter
        self.speed_sigma, self.speed_tau = speed_sigma, speed_tau
        self.max_speed, self.wall_margin = max_speed, wall_margin
        self.track_every, self.retune_every = track_every, retune_every
        self.form_pattern_on_reset = form_pattern
        self.seed = seed
        if recorded_neurons is None:
            recorded_neurons = [(n // 2, n // 2)]
        self.recorded_neurons = [tuple(int(i) for i in rc) for rc in recorded_neurons]
        self._rec_rows = np.array([rc[0] for rc in self.recorded_neurons])
        self._rec_cols = np.array([rc[1] for rc in self.recorded_neurons])

        # Preferred directions, tiled in 2 x 2 blocks [[W, N], [S, E]]
        names = np.tile(np.array([["W", "N"], ["S", "E"]]), (n // 2, n // 2))
        self.direction_names = names
        self.ex, self.ey = np.zeros((n, n)), np.zeros((n, n))
        self.masks = {}
        for d, (ux, uy) in DIRECTIONS.items():
            self.masks[d] = names == d
            self.ex[self.masks[d]], self.ey[self.masks[d]] = ux, uy

        # Feed-forward input envelope
        if periodic:
            self.envelope = np.ones((n, n))
        else:
            envelope_radius = n / 2.0 if envelope_radius is None else envelope_radius
            envelope_width = (
                envelope_radius if envelope_width is None else envelope_width
            )
            self.envelope = input_envelope(
                n, envelope_radius, envelope_width, envelope_a0
            )
        self.envelope_radius, self.envelope_width = envelope_radius, envelope_width

        self._build_kernel()
        self.reset()

    # ------------------------------------------------------------------ network
    def _w0(self, x, y):
        r2 = x**2 + y**2
        return self.a * np.exp(-self.gamma * r2) - np.exp(-self.beta * r2)

    def _build_kernel(self):
        """Recurrent kernel W0 and its Fourier transform. The recurrent input is
        a convolution, computed with FFTs: circular on the torus, zero-padded
        (linear) on the aperiodic sheet so that nothing wraps around.
        """
        n, l_shift = self.n, self.weight_shift
        if self.periodic:
            size = n
            self._kernel_radius = None
        else:
            kr = int(np.ceil(4.0 / np.sqrt(self.beta)))  # W0 < 1e-7 beyond this
            self._kernel_radius = kr
            size = sfft.next_fast_len(n + 2 * kr + 2 * l_shift, real=True)
        self._fft_shape = (size, size)
        c = np.arange(size)
        c = np.where(c < size / 2, c, c - size)
        x, y = np.meshgrid(c, c, indexing="xy")
        w0 = self._w0(x, y)
        if not self.periodic:
            w0[np.sqrt(x**2 + y**2) > self._kernel_radius] = 0.0
        self.kernel = np.fft.fftshift(w0)
        self._w_hat = sfft.rfft2(w0)

    def linear_gain(self):
        """Largest Fourier gain of the recurrent weights linearised about the
        uniform (all active) state, including the smearing caused by the four
        shifted sub-populations. A lattice forms only if this is above 1.
        """
        size = self._fft_shape[0]
        kx = 2 * np.pi * np.fft.rfftfreq(size)
        ky = 2 * np.pi * np.fft.fftfreq(size)
        kx, ky = np.meshgrid(kx, ky, indexing="xy")
        smear = 0.5 * (np.cos(self.weight_shift * kx) + np.cos(self.weight_shift * ky))
        return float(np.max(self._w_hat.real * smear))

    def _shifted_activity(self):
        """Activity of each sub-population moved by l along its direction."""
        n, l_shift = self.n, self.weight_shift
        if self.periodic:
            out = np.zeros((n, n))
            for d, (ux, uy) in DIRECTIONS.items():
                # axis 0 is y (rows), axis 1 is x (columns)
                shift = (int(l_shift * uy), int(l_shift * ux))
                out += np.roll(self.s * self.masks[d], shift, axis=(0, 1))
            return out
        out = np.zeros(self._fft_shape)
        off = self._kernel_radius + l_shift
        for d, (ux, uy) in DIRECTIONS.items():
            y0, x0 = off + int(l_shift * uy), off + int(l_shift * ux)
            out[y0 : y0 + n, x0 : x0 + n] += self.s * self.masks[d]
        return out

    def recurrent_input(self):
        """Recurrent input sum_j W_ij s_j to every neuron."""
        src = self._shifted_activity()
        full = sfft.irfft2(sfft.rfft2(src) * self._w_hat, s=self._fft_shape)
        if self.periodic:
            return full
        off = self._kernel_radius + self.weight_shift
        return full[off : off + self.n, off : off + self.n]

    def feedforward_input(self, velocity):
        """Feed-forward input B_i (Eq. 4) for a velocity (vx, vy) in m/s."""
        vx, vy = velocity
        return self.envelope * (1.0 + self.alpha * (self.ex * vx + self.ey * vy))

    def _network_step(self, velocity, noise_drive: float = 0.0):
        total_input = self.recurrent_input() + self.feedforward_input(velocity)
        if noise_drive > 0.0:
            total_input += noise_drive * self.rng.standard_normal(total_input.shape)
        f = np.maximum(total_input, 0.0)
        if not self.spiking:
            self.s += (self.dt / self.tau) * (f - self.s)
        else:
            # rate kappa f / tau and increments of 1 / kappa: <s> = f for any kappa
            kappa = self.spike_scale
            p = np.clip(kappa * f * self.dt / self.tau, 0.0, 1.0)
            if self.cv_m == 1:
                spikes = (self.rng.random(f.shape) < p).astype(float)
            else:
                # Poisson process at cv_m times the rate, keep every cv_m-th event
                self._spike_counter += self.rng.binomial(self.cv_m, p)
                spikes = (self._spike_counter // self.cv_m).astype(float)
                self._spike_counter %= self.cv_m
            self.s += -(self.dt / self.tau) * self.s + spikes / kappa
            self._spike_acc += spikes[self._rec_rows, self._rec_cols]
        self.network_steps += 1
        self.network_time += self.dt

    def _track(self):
        if self.tracker is None:
            return
        if self.network_steps % self.track_every == 0:
            self.tracker.update(self.s)
        if self.network_steps % self.retune_every == 0:
            self.tracker.retune(self.s)

    def integrate(self, velocity=(0.0, 0.0), duration: float = None, noise_drive=0.0):
        """Run the network with a constant velocity input.

        Parameters
        ----------
        velocity : array-like (2,)
            Velocity of the animal (m/s) in arena coordinates.
        duration : float
            Duration (s). Defaults to one environment step, ``time_step_size``.
        noise_drive : float
            Standard deviation of Gaussian noise added to the input (used only
            to break the symmetry when the lattice is first formed).

        """
        duration = self.time_step_size if duration is None else duration
        velocity = np.asarray(velocity, dtype=float)
        for _ in range(int(round(duration / self.dt))):
            self._network_step(velocity, noise_drive)
            self._track()

    def form_pattern(
        self,
        form_time: float = 1.0,
        heal_speed: float = 0.8,
        heal_time: float = 0.25,
        init_noise: float = 0.05,
        max_strain: float = 1.12,
        max_attempts: int = 5,
    ):
        """Form the lattice from a small random initial state, then apply the
        "healing" flows of the paper (0.8 m/s in three directions for 250 ms
        each) to remove defects, and start the lattice tracker.

        On a torus the lattice has to fit an integer number of periods, and it
        sometimes forms in a strained (non-equilateral) configuration that later
        re-arranges itself, which would corrupt the position read-out. In that
        case the lattice is formed again from a new random state, up to
        ``max_attempts`` times, and the least strained lattice is kept.
        """
        best = None
        for _ in range(max_attempts):
            self._form_lattice(form_time, heal_speed, heal_time, init_noise)
            self.start_tracking()
            strain = self.lattice_strain()
            if best is None or strain < best[0]:
                best = (strain, self.s.copy())
            if not self.periodic or strain <= max_strain:
                break
        if strain > best[0]:
            self.s = best[1]
            self.start_tracking()

    def _form_lattice(self, form_time, heal_speed, heal_time, init_noise):
        spiking, self.spiking = self.spiking, False  # form deterministically
        self.tracker = None
        self.s = 0.1 * self.rng.random((self.n, self.n))
        self.integrate((0.0, 0.0), form_time, noise_drive=init_noise)
        self.integrate((0.0, 0.0), 2 * form_time)
        self.spiking = spiking
        for angle in (0.0, np.pi / 5, np.pi / 2 - np.pi / 5):
            v = (heal_speed * np.cos(angle), heal_speed * np.sin(angle))
            self.integrate(v, heal_time)
        self.integrate((0.0, 0.0), 0.25)

    def lattice_strain(self):
        """Ratio of the longest to the shortest of the three lattice periods
        (1 for a perfect triangular lattice).
        """
        k1, k2 = self.tracker.k
        norms = np.linalg.norm([k1, k2, k2 - k1], axis=1)
        return float(norms.max() / norms.min())

    def start_tracking(self):
        """(Re)start the lattice tracker from the current activity."""
        self.tracker = LatticeTracker(self.n, self.periodic)
        self.tracker.start(self.s)

    # ------------------------------------------------------------- agent API
    def reset(self):
        """Clear the history, reset the random number generator and, if
        ``form_pattern`` was set, form a new lattice.
        """
        self.obs_history = []
        self.global_steps = 0
        self.rng = np.random.default_rng(self.seed)
        self.s = np.zeros((self.n, self.n))
        self._spike_counter = np.zeros((self.n, self.n), dtype=np.int64)
        self._spike_acc = np.zeros(len(self.recorded_neurons))
        self.network_steps = 0
        self.network_time = 0.0
        self.tracker = None
        self.prev_pos = None
        self.n_skipped_steps = 0
        self._foraging_velocity = self.rng.normal(0.0, self.speed_sigma, 2)
        self.time_history = []
        self.position_history = []
        self.displacement_history = []
        self.orientation_history = []
        self.activity_history = []
        if self.form_pattern_on_reset:
            self.form_pattern()

    def _record(self, pos):
        self.time_history.append(self.global_steps * self.time_step_size)
        self.position_history.append(np.array(pos, dtype=float))
        if self.tracker is None:  # no lattice formed yet (form_pattern=False)
            self.displacement_history.append(np.full(2, np.nan))
            self.orientation_history.append(np.nan)
        else:
            self.displacement_history.append(self.tracker.displacement.copy())
            self.orientation_history.append(self.tracker.orientation())
        if self.spiking:
            self.activity_history.append(self._spike_acc.copy())
        else:
            self.activity_history.append(self.s[self._rec_rows, self._rec_cols].copy())
        self._spike_acc[:] = 0.0

    def _foraging_action(self, pos):
        """Smooth random foraging: Ornstein-Uhlenbeck velocity, turning back
        before the walls.
        """
        decay = np.exp(-self.time_step_size / self.speed_tau)
        self._foraging_velocity = decay * self._foraging_velocity + (
            self.speed_sigma * np.sqrt(1 - decay**2) * self.rng.normal(0.0, 1.0, 2)
        )
        step = self._foraging_velocity * self.units_per_meter * self.time_step_size
        limits = np.array([self.room_width, self.room_depth]) / 2.0 - self.wall_margin
        outside = np.abs(pos + step) > limits
        self._foraging_velocity[outside] = -np.sign(pos[outside]) * np.abs(
            self._foraging_velocity[outside]
        )
        return self._foraging_velocity * self.units_per_meter * self.time_step_size

    def act(self, obs, policy_func: Callable = None):
        """Integrate the movement since the previous observation and choose the
        next action.

        Parameters
        ----------
        obs : array-like
            Observation from the environment. The first two entries are the
            position of the animal (environment units).
        policy_func : callable, optional
            Custom policy, receives the observation and returns an action. If None,
            use the default smooth random foraging policy.

        Returns
        -------
        action : ndarray (2,)
            Displacement (environment units) for the next environment step.

        """
        obs = np.asarray(obs, dtype=float).ravel()
        if obs.size == 0:
            return None
        pos = obs[:2]
        self.obs_history.append(obs)
        if len(self.obs_history) >= self.obs_hist_length:
            self.obs_history.pop(0)
        if self.prev_pos is not None and np.all(np.isfinite(pos)):
            velocity = (pos - self.prev_pos) / self.units_per_meter
            velocity = velocity / self.time_step_size
            if np.linalg.norm(velocity) <= self.max_speed:
                self.integrate(velocity, self.time_step_size)
            else:
                # e.g. a jump between recording sessions: do not integrate it
                self.n_skipped_steps += 1
                self.integrate((0.0, 0.0), self.time_step_size)
        if np.all(np.isfinite(pos)):
            self.prev_pos = pos.copy()
            self._record(pos)
        self.global_steps += 1
        if policy_func is not None:
            return np.asarray(policy_func(obs))
        return self._foraging_action(pos)

    def update(self):
        """No synaptic plasticity in this model: the weights are fixed and the
        network state is advanced in ``act``.
        """
        return None

    def neural_response(self):
        """Population activity of the sheet, shape (n, n)."""
        return self.s.copy()

    # ------------------------------------------------------------- read-outs
    @property
    def displacement(self):
        """Integrated displacement of the lattice on the sheet (neurons)."""
        return self.tracker.displacement.copy()

    def lattice_period(self):
        """Period of the activity lattice (neurons)."""
        return self.tracker.period()

    def velocity_response(self, speeds, duration: float = 2.0, direction=(1.0, 0.0)):
        """Flow rate of the lattice for constant input velocities, with the
        protocol of the paper: start from the same state, apply the velocity
        for ``duration`` seconds and measure the flow in the second half.
        The state of the network is restored afterwards.

        Parameters
        ----------
        speeds : array-like
            Input speeds (m/s).
        duration : float
            Duration of each test (s).
        direction : array-like (2,)
            Direction of the velocity input.

        Returns
        -------
        flow : ndarray (len(speeds), 2)
            Lattice flow rate (neurons/s) along x and y of the sheet.

        """
        template, tracker = self.s.copy(), self.tracker
        steps, time = self.network_steps, self.network_time
        direction = np.asarray(direction, dtype=float)
        direction = direction / np.linalg.norm(direction)
        flow = []
        for speed in speeds:
            self.s = template.copy()
            self.start_tracking()
            self.integrate(speed * direction, duration / 2)
            half = self.tracker.displacement.copy()
            self.integrate(speed * direction, duration / 2)
            flow.append((self.tracker.displacement - half) / (duration / 2))
        self.s, self.tracker = template, tracker
        self.network_steps, self.network_time = steps, time
        return np.array(flow)

    def history(self):
        """Recorded history as a dict of arrays: time (s), position, displacement
        (neurons), orientation (radians) and activity of the recorded neurons.
        """
        return dict(
            time=np.array(self.time_history),
            position=np.array(self.position_history),
            displacement=np.array(self.displacement_history),
            orientation=np.array(self.orientation_history),
            activity=np.array(self.activity_history),
        )

    def estimated_trajectory(self, gain: float = None):
        """Position estimate from the integrated flow of the lattice.

        The scale (environment units per neuron) is not known by the network; as
        in the paper it is fitted by least squares to the true trajectory, unless
        ``gain`` is given.

        Returns
        -------
        estimate : ndarray (T, 2)
            Estimated positions.
        gain : float
            Environment units per neuron of lattice flow.

        """
        h = self.history()
        flow = h["displacement"] - h["displacement"][0]
        true = h["position"] - h["position"][0]
        if gain is None:
            gain = np.sum(flow * true) / np.sum(flow * flow)
        return gain * flow + h["position"][0], gain

    def path_integration_error(self, gain: float = None):
        """Distance between the estimated and the true position at every step."""
        estimate, gain = self.estimated_trajectory(gain)
        return np.linalg.norm(estimate - np.array(self.position_history), axis=1)

    def get_ratemap_matrix(
        self, neuron: int = 0, bin_size: float = 5.0, smooth: float = 1.2
    ):
        """Occupancy normalised firing map of one of the recorded neurons.

        Parameters
        ----------
        neuron : int
            Index in ``recorded_neurons``.
        bin_size : float
            Spatial bin size (environment units).
        smooth : float
            Width (bins) of the Gaussian smoothing.

        Returns
        -------
        rate_map : ndarray (n_y_bins, n_x_bins)
            Mean activity per bin, rows go from low to high y; NaN where the
            animal never went.

        """
        pos = np.array(self.position_history)
        act = np.array(self.activity_history)[:, neuron]
        x_edges = np.arange(-self.room_width / 2, self.room_width / 2 + 1e-9, bin_size)
        y_edges = np.arange(-self.room_depth / 2, self.room_depth / 2 + 1e-9, bin_size)
        occupancy, _, _ = np.histogram2d(pos[:, 1], pos[:, 0], bins=[y_edges, x_edges])
        total, _, _ = np.histogram2d(
            pos[:, 1], pos[:, 0], bins=[y_edges, x_edges], weights=act
        )
        occupancy_s = gaussian_filter(occupancy, smooth)
        total_s = gaussian_filter(total, smooth)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate_map = np.where(occupancy_s > 0, total_s / occupancy_s, np.nan)
        rate_map[occupancy == 0] = np.nan
        if self.spiking:
            rate_map = rate_map / self.time_step_size  # spikes per second
        return rate_map

    # -------------------------------------------------------------- plotting
    def plot_population_activity(self, ax: plt.Axes = None, title: str = None):
        """Image of the population activity on the neural sheet."""
        if ax is None:
            _, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(self.s, cmap="hot", origin="lower", interpolation="nearest")
        ax.set_title("population activity" if title is None else title)
        ax.set_xlabel("neuron (x)")
        ax.set_ylabel("neuron (y)")
        return ax

    def plot_rate_map(
        self,
        neuron: int = 0,
        ax: plt.Axes = None,
        title: str = None,
        bin_size: float = 5.0,
    ):
        """Firing map of a recorded neuron as a function of the animal's
        position.
        """
        if ax is None:
            _, ax = plt.subplots(figsize=(3, 3))
        rate_map = self.get_ratemap_matrix(neuron, bin_size=bin_size)
        extent = [
            -self.room_width / 2,
            self.room_width / 2,
            -self.room_depth / 2,
            self.room_depth / 2,
        ]
        ax.imshow(rate_map, cmap="jet", origin="lower", extent=extent)
        default = "neuron {}".format(self.recorded_neurons[neuron])
        ax.set_title(default if title is None else title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        return ax

    def plot_path_integration(self, ax: plt.Axes = None, gain: float = None):
        """Error of the network's position estimate against time, with the grid
        period for scale.
        """
        if ax is None:
            _, ax = plt.subplots(figsize=(4, 2.5))
        error = self.path_integration_error(gain)
        _, gain = self.estimated_trajectory(gain)
        period = abs(gain) * self.lattice_period()
        ax.plot(np.array(self.time_history), error, "k", lw=1)
        ax.axhline(period, color="r", ls="--", label="grid period")
        ax.set_ylim(0, 1.3 * max(np.nanmax(error), period))
        ax.set_xlabel("time (s)")
        ax.set_ylabel("|estimate - true|")
        ax.legend(loc="upper right", frameon=False)
        return ax

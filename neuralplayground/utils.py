import json
import os
from datetime import datetime

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter


def check_crossing_wall(
    pre_state: np.ndarray,
    new_state: np.ndarray,
    wall: np.ndarray,
    wall_closenes: float = 1e-5,
    tolerance: float = 1e-9,
):
    """Parameters
    ----------
    pre_state : (2,) 2d-ndarray
        2d position of pre-movement
    new_state : (2,) 2d-ndarray
        2d position of post-movement
    wall : (2, 2) ndarray
        [[x1, y1], [x2, y2]] where (x1, y1) is on limit of the wall, (x2, y2) second
        limit of the wall
    wall_closenes : float
        how close the agent is allowed to be from the wall
    tolerance: float
        Small constant to avoid inverting a singular matrix

    Returns
    -------
    new_state: (2,) 2d-ndarray
        corrected new state. If it is not crossing the wall, then the new_state stays
        the same, if the state cross the
        wall, new_state will be corrected to a valid place without crossing the wall
    cross_wall: bool
        True if the change in state cross a wall

    """
    # Check if the line of the wall and the line between the states cross
    A = np.stack([np.diff(wall, axis=0)[0, :], -new_state + pre_state], axis=1)
    b = pre_state - wall[0, :]
    try:
        intersection = np.linalg.inv(A) @ b
    except Exception:
        intersection = np.linalg.inv(A + np.identity(A.shape[0]) * tolerance) @ b
    smaller_than_one = intersection <= 1
    larger_than_zero = intersection >= 0

    # If condition is true, then the points cross the wall
    cross_wall = np.all(np.logical_and(smaller_than_one, larger_than_zero))
    if cross_wall:
        new_state = (intersection[-1] - wall_closenes) * (
            new_state - pre_state
        ) + pre_state

    return new_state, cross_wall


def create_circular_wall(center: np.ndarray, radius: float, n_walls: int = 100):
    """Generate a circular wall by discretizing the circle into many walls.

    Parameters
    ----------
    center: ndarray (2,)
        Center of the circular wall
    radius: float
        Radius of the circular wall
    n_walls: int
        Number of walls used to discretize the circle

    Returns
    -------
    list_of_segments: list of walls
        n_walls that creates a circle

    """
    d_angle = 2 * np.pi / n_walls
    list_of_segments = []
    for i in range(n_walls):
        init_point = (
            np.array([radius * np.cos(d_angle * i), radius * np.sin(d_angle * i)])
            + center
        )
        end_point = (
            np.array(
                [radius * np.cos(d_angle * (i + 1)), radius * np.sin(d_angle * (i + 1))]
            )
            + center
        )
        wall = np.stack([init_point, end_point])
        list_of_segments.append(wall)
    return list_of_segments


def inheritors(klass):
    """Given a class, returns child classes (for future implementation of
    comparison board)
    """
    subclasses = set()
    work = [klass]
    while work:
        parent = work.pop()
        for child in parent.__subclasses__():
            if child not in subclasses:
                subclasses.add(child)
                work.append(child)
    return subclasses


def clean_data(data, keep_headers=False):
    """For a dictionary with positional data, this function replace nans by
    interpolated positions Used in data readers in the experiment classes.

    Parameters
    ----------
    data: dict
        dictionary with values that might contain arrays with nans
    keep_headers: bool
        it will remove unwanted keys from the returned dictionary that are residuals of
        loading .mat files
        (sounds a bit cryptic, please check _load_data in experiment classes)

    Returns
    -------
    aux_dict: dict
        Modified dictionary with some keys removed and nans interpolated

    """
    aux_dict = {}
    for key, val in data.items():
        if isinstance(val, bytes) or isinstance(val, str) or key == "__globals__":
            if keep_headers:
                aux_dict[key] = val
            continue
        else:
            if not np.isnan(val).any():
                aux_dict[key] = val
            else:
                # Interpolate nans
                x_range = np.linspace(0, 1, num=len(val))
                nan_indexes = np.logical_not(np.isnan(val))[:, 0]
                clean_x = x_range[nan_indexes]
                clean_val = np.array(val)[nan_indexes, 0]
                # print(clean_x.shape, clean_val.shape)
                f = interp1d(clean_x, clean_val, kind="cubic", fill_value="extrapolate")
                aux_dict[key] = f(x_range)[..., np.newaxis]
    return aux_dict


def get_2D_ratemap(
    time_array: np.ndarray,
    spikes: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_size: int = 50,
    y_size: int = 50,
    filter_result: bool = False,
    x_limits: tuple = None,
    y_limits: tuple = None,
    smoothing_sigma: float = 5.0,
):
    """Compute an occupancy-normalised firing rate map (Hz) from spike times
    and the animal's trajectory.

    Spike counts and occupancy time are binned on a fixed spatial grid,
    optionally smoothed with the same Gaussian kernel, and divided to obtain the
    firing rate in each bin, as standard in the grid cell literature
    (e.g. Hafting et al. 2005, Sargolini et al. 2006). Bins never visited by the
    animal are set to NaN.

    Parameters
    ----------
    time_array: ndarray (n_samples,)
        array with the timestamps in seconds per position of the given session
    spikes: ndarray (n_spikes,)
        spike times in seconds of the given session
    x: ndarray (n_samples,)
        x position throughout recording of the given session
    y: ndarray (n_samples,)
        y position throughout recording of the given session
    x_size: int
        number of bins in x dim
    y_size: int
        number of bins in y dim
    filter_result: bool
        If true, spike counts and occupancy are smoothed with a Gaussian kernel of
        width smoothing_sigma before computing the rate
    x_limits: tuple (2,)
        (min, max) spatial limits of the bins in x, typically the arena limits.
        If None, the range of the trajectory is used
    y_limits: tuple (2,)
        (min, max) spatial limits of the bins in y, typically the arena limits.
        If None, the range of the trajectory is used
    smoothing_sigma: float
        standard deviation of the Gaussian smoothing kernel, in the same spatial
        units as x and y (cm for the experimental datasets)

    Returns
    -------
    h: ndarray (nybins, nxbins)
        Firing rate (Hz) in each bin, NaN for unvisited bins, nybins number
        of bins in y axis, nxbins number of bins in x axis. Image convention:
        columns go from min to max x, and rows go from max y (first row, top of
        the arena) to min y (last row), so plt.imshow(h) shows the arena upright
    binx: ndarray (nxbins +1,)
        bin limits of the ratemap on the x axis (increasing, matching the columns)
    biny: ndarray (nybins +1,)
        bin limits of the ratemap on the y axis (increasing, so row i of h spans
        biny[-(i + 2)] to biny[-(i + 1)])

    """
    samples = _prepare_spike_position_samples(time_array, spikes, x, y)
    binx, biny = _ratemap_bins(
        samples["x"], samples["y"], x_size, y_size, x_limits, y_limits
    )
    occupancy, spike_counts = _bin_occupancy_and_spikes(samples, binx, biny)
    h = _rate_from_counts(
        spike_counts, occupancy, binx, biny, filter_result, smoothing_sigma
    )
    return h, binx, biny


def _prepare_spike_position_samples(time_array, spikes, x, y):
    """Clean a trajectory and assign each spike to a position sample.

    Shared by get_2D_ratemap and OnlineRateMap so that both compute the same
    occupancy and spike positions.

    Returns
    -------
    samples: dict
        "t", "x", "y": valid position samples (finite time and position)
        "dt": time attributed to each sample (its sampling interval, 0 for
        recording gaps longer than 5 sampling intervals)
        "spike_times": spikes inside the recorded time range
        "spike_idx": index of the position sample nearest in time to each spike

    """
    time_array = np.ravel(np.asarray(time_array, dtype=float))
    spikes = np.ravel(np.asarray(spikes, dtype=float))
    x = np.ravel(np.asarray(x, dtype=float))
    y = np.ravel(np.asarray(y, dtype=float))

    # Keep samples with valid timestamps and positions
    valid = np.isfinite(time_array) & np.isfinite(x) & np.isfinite(y)
    time_array, x, y = time_array[valid], x[valid], y[valid]

    # Occupancy: time spent at each sample, using its sampling interval
    dt = np.diff(time_array, append=time_array[-1])
    dt[-1] = np.median(dt[:-1]) if len(dt) > 1 else 0.0
    # Ignore recording gaps (e.g. tracking loss) longer than 5 sampling intervals
    dt[dt > 5 * np.median(dt)] = 0.0

    # Position of each spike: nearest position sample in time
    spikes = spikes[(spikes >= time_array[0]) & (spikes <= time_array[-1])]
    idx = np.clip(np.searchsorted(time_array, spikes), 1, len(time_array) - 1)
    left_closer = (spikes - time_array[idx - 1]) < (time_array[idx] - spikes)
    idx = idx - left_closer

    return {
        "t": time_array,
        "x": x,
        "y": y,
        "dt": dt,
        "spike_times": spikes,
        "spike_idx": idx,
    }


def _ratemap_bins(x, y, x_size, y_size, x_limits=None, y_limits=None):
    """Bin edges in x and y; the trajectory range is used when limits are None."""
    if x_limits is None:
        x_limits = (np.min(x), np.max(x))
    if y_limits is None:
        y_limits = (np.min(y), np.max(y))
    binx = np.linspace(x_limits[0], x_limits[1], int(x_size) + 1)
    biny = np.linspace(y_limits[0], y_limits[1], int(y_size) + 1)
    return binx, biny


def _bin_occupancy_and_spikes(samples, binx, biny, sample_mask=None):
    """Occupancy time and spike counts per bin, shape (nxbins, nybins).

    sample_mask: optional boolean array over the position samples, to only use
    part of the recording (spikes are kept if their nearest sample is selected).
    """
    x, y, dt, idx = samples["x"], samples["y"], samples["dt"], samples["spike_idx"]
    if sample_mask is not None:
        idx = idx[sample_mask[idx]]
        x, y, dt = x[sample_mask], y[sample_mask], dt[sample_mask]
        x_spk, y_spk = samples["x"][idx], samples["y"][idx]
    else:
        x_spk, y_spk = x[idx], y[idx]
    occupancy, _, _ = np.histogram2d(x, y, bins=(binx, biny), weights=dt)
    spike_counts, _, _ = np.histogram2d(x_spk, y_spk, bins=(binx, biny))
    return occupancy, spike_counts


def _rate_from_counts(
    spike_counts, occupancy, binx, biny, filter_result, smoothing_sigma
):
    """Firing rate (Hz) from binned counts and occupancy, in image convention."""
    if filter_result:
        bin_width = (binx[1] - binx[0], biny[1] - biny[0])
        sigma_bins = (smoothing_sigma / bin_width[0], smoothing_sigma / bin_width[1])
        smoothed_counts = gaussian_filter(spike_counts, sigma=sigma_bins)
        smoothed_occupancy = gaussian_filter(occupancy, sigma=sigma_bins)
    else:
        smoothed_counts, smoothed_occupancy = spike_counts, occupancy

    with np.errstate(divide="ignore", invalid="ignore"):
        h = smoothed_counts / smoothed_occupancy
    h[occupancy == 0] = np.nan
    # Transpose so rows are y and columns are x, then flip rows so that the first
    # row is the top of the arena (max y), as expected by plt.imshow
    return h.T[::-1, :]


class OnlineRateMap(object):
    """Rate map of a recorded cell computed over a growing window of the recording.

    It uses exactly the same computation as get_2D_ratemap (and so as the
    tetrode_ratemap method of the experiment classes): occupancy-normalised firing
    rate in Hz, spikes placed at the nearest position sample in time, spike counts
    and occupancy smoothed with the same Gaussian kernel (in spatial units), NaN
    for unvisited bins, and the first row is the top of the arena (max y). With
    the window covering the whole recording, the result equals get_2D_ratemap.
    """

    def __init__(
        self,
        spikes,
        position,
        size=(100, 100),
        x_range=(-100, 100),
        y_range=(-100, 100),
        filter_result=True,
        smoothing_sigma=5.0,
    ):
        """Parameters
        ----------
        spikes : ndarray
            (n_spikes,) shaped array with times of spikes for a single cell
        position : ndarray
            (timestamps, 3) shaped array with timestamp in seconds (column 0),
            position in x (column 1) and position in y (column 2)
        size : tuple
            (nybins, nxbins), shape of the returned rate map (rows, columns)
        x_range : tuple
            (2,) shaped tuple with limits on x-dim, typically the arena limits
        y_range : tuple
            (2,) shaped tuple with limits on y-dim, typically the arena limits
        filter_result : bool
            If True, spike counts and occupancy are smoothed before dividing
        smoothing_sigma : float
            standard deviation of the Gaussian smoothing kernel, in the same
            spatial units as the positions (cm for the experimental datasets)

        """
        position = np.asarray(position, dtype=float)
        self.size = size
        self.x_range = x_range
        self.y_range = y_range
        self.filter_result = filter_result
        self.smoothing_sigma = smoothing_sigma
        self.spikes = spikes
        self.position = position
        self.samples = _prepare_spike_position_samples(
            position[:, 0], spikes, position[:, 1], position[:, 2]
        )
        self.x_pos_bins, self.y_pos_bins = _ratemap_bins(
            self.samples["x"], self.samples["y"], size[1], size[0], x_range, y_range
        )
        self.occupancy = np.zeros(size)
        self.spike_counts = np.zeros(size)
        self.ratemap = np.full(size, np.nan)
        self.last_t_init = 0
        self.last_t_end = 0

    def get_ratemap(self, t_end, t_init=0, interp_factor=None):
        """Rate map using the recording between t_init (included) and t_end
        (excluded).

        Parameters
        ----------
        t_end : float
            maximum time of recording to consider for the ratemap
        t_init : float
            starting time of recording to consider for the ratemap, default set to 0
        interp_factor : None
            Deprecated and ignored, kept for backwards compatibility

        Returns
        -------
        ratemap : ndarray (nybins, nxbins)
            Firing rate (Hz) for times between t_init and t_end, NaN where the
            animal has not been yet

        """
        t = self.samples["t"]
        mask = (t >= t_init) & (t < t_end)
        occupancy, spike_counts = _bin_occupancy_and_spikes(
            self.samples, self.x_pos_bins, self.y_pos_bins, sample_mask=mask
        )
        # Stored in image convention, like the returned rate map
        self.occupancy = occupancy.T[::-1, :]
        self.spike_counts = spike_counts.T[::-1, :]
        self.ratemap = _rate_from_counts(
            spike_counts,
            occupancy,
            self.x_pos_bins,
            self.y_pos_bins,
            self.filter_result,
            self.smoothing_sigma,
        )
        self.last_t_init = t_init
        self.last_t_end = t_end
        return self.ratemap

    def update_ratemap(self, dt, interp_factor=None):
        """Extend the current time window by dt seconds and return the rate map
        from the start of the window to the new end time.
        """
        return self.get_ratemap(t_end=self.last_t_end + dt, t_init=self.last_t_init)

    def get_spike_positions(self, t_end, t_init=0):
        """X and y positions of the spikes between t_init and t_end (the position
        sample nearest in time to each spike, as used for the rate map).
        """
        idx = self.samples["spike_idx"]
        # Same selection as the rate map: by the time of the assigned sample
        t_spk = self.samples["t"][idx]
        idx = idx[(t_spk >= t_init) & (t_spk < t_end)]
        return self.samples["x"][idx], self.samples["y"][idx]


def check_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def get_date_time():
    # datetime object containing current date and time
    now = datetime.now()
    dt_string = now.strftime("%d-%m-%Y_%H-%M-%S-%f")[:-3]
    now = str(dt_string)
    return now


def dict_to_json(dict, path):
    with open(path, "w") as outfile:
        json.dump(dict, outfile)


def load_json(path):
    with open(path, "r") as infile:
        dict = json.load(infile)
    return dict


def gaussian_function(x, mu, std):
    return np.exp(-((x - mu) ** 2) / (2 * std**2)) / (std * np.sqrt(2 * np.pi))

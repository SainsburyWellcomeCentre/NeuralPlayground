import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from neuralplayground.config import PLOT_CONFIG
from neuralplayground.utils import OnlineRateMap, gaussian_function

config_vars = PLOT_CONFIG.DEFAULT
plt.rc("font", size=config_vars.FONTSIZE)  # controls default text sizes
plt.rc("axes", titlesize=config_vars.AXES_TITLE)  # fontsize of the axes title
plt.rc("axes", labelsize=config_vars.AXES_LABEL)  # fontsize of the x and y labels
plt.rc("xtick", labelsize=config_vars.XTICK_LABEL)  # fontsize of the tick labels
plt.rc("ytick", labelsize=config_vars.YTICK_LABEL)  # fontsize of the tick labels
plt.rc("legend", fontsize=config_vars.LEGEND_FONTSIZE)  # legend fontsize
plt.rc("figure", titlesize=config_vars.FIGURE_TITLE)  # fontsize of the figure title
plt.rc("xtick", direction="out")
plt.rc("ytick", direction="out")
plt.rc("axes", labelpad=config_vars.LABELPAD)
plt.rc("patch", facecolor="None")
plt.rc("axes", facecolor="None")
plt.rc("axes", linewidth=1)
plt.rc("ytick.major", size=config_vars.AXIS_TICKSIZE)
plt.rc("xtick.major", width=1)
plt.rc("xtick.major", size=config_vars.AXIS_TICKSIZE)
plt.rc("ytick.major", width=1)


def make_plot_spike_train(time_array, spike_times, smoothness, ax):
    # put a gaussian kernel on the spike train
    """Plot a spike train with a gaussian kernel smoothing.

    Parameters
    ----------
    time_array: ndarray (n_samples,)
        Time array of the spike train, n_samples number of time steps recorded
    spike_times: ndarray (n_samples,)
        Spike times throughout the recording of the given session, n_samples number of
        time steps recorded
    smoothness: float
        Smoothness of the gaussian kernel to apply to the spike train
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        axis from subplot from matplotlib where the spike train will be plotted.

    Returns
    -------
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        Modified axis where the spike train is plotted

    """
    # Put a gaussian kernel on the spike train
    spike_train = np.zeros_like(time_array)
    for spike in spike_times:
        spike_train += gaussian_function(time_array, spike, smoothness)
    spike_train /= np.max(spike_train)  # Normalize the spike train
    # Plot the spike train
    config_vars = PLOT_CONFIG.DEFAULT
    ax.plot(time_array, spike_train, color="C0", lw=3)
    ax.set_xlabel("time (s)", fontsize=config_vars.AXES_LABEL)
    ax.set_ylabel("spike rate", fontsize=config_vars.AXES_LABEL)
    # Add a shaded region below the spike train
    ax.fill_between(
        time_array,
        0,
        spike_train,
        color="C0",
        alpha=0.4,
    )
    return ax


def make_plot_trajectories(arena_limits, x, y, ax, plot_every):
    """Parameters
    ----------
    x: ndarray (n_samples,)
        x position throughout recording of the given session
    y: ndarray (n_samples,)
        y position throughout recording of the given session
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        axis from subplot from matplotlib where the ratemap will be plotted.
    plot_every: int
        time steps skipped to make the plot to reduce cluttering

    Returns
    -------
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        Modified axis where the trajectory is plotted

    """
    # Plotting borders of the arena
    # PLOT_CONFIG.TRAJECTORY.TRAJECTORY_COLORMAP = "bla"
    config_vars = PLOT_CONFIG.TRAJECTORY

    ax.plot(
        [arena_limits[0, 0], arena_limits[0, 0]],
        [arena_limits[1, 0], arena_limits[1, 1]],
        config_vars.EXTERNAL_WALL_COLOR,
        lw=config_vars.EXTERNAL_WALL_THICKNESS,
    )
    ax.plot(
        [arena_limits[0, 1], arena_limits[0, 1]],
        [arena_limits[1, 0], arena_limits[1, 1]],
        config_vars.EXTERNAL_WALL_COLOR,
        lw=config_vars.EXTERNAL_WALL_THICKNESS,
    )
    ax.plot(
        [arena_limits[0, 0], arena_limits[0, 1]],
        [arena_limits[1, 1], arena_limits[1, 1]],
        config_vars.EXTERNAL_WALL_COLOR,
        lw=config_vars.EXTERNAL_WALL_THICKNESS,
    )
    ax.plot(
        [arena_limits[0, 0], arena_limits[0, 1]],
        [arena_limits[1, 0], arena_limits[1, 0]],
        config_vars.EXTERNAL_WALL_COLOR,
        lw=config_vars.EXTERNAL_WALL_THICKNESS,
    )
    cmap = mpl.colormaps.get_cmap(config_vars.TRAJECTORY_COLORMAP)
    norm = plt.Normalize(0, np.size(x))

    aux_x = []
    aux_y = []
    for i in range(len(x)):
        if i % plot_every == 0:
            if i + plot_every >= len(x):
                break
            x_ = [x[i], x[i + plot_every]]
            y_ = [y[i], y[i + plot_every]]
            aux_x.append(x[i])
            aux_y.append(y[i])
            sc = ax.plot(x_, y_, "-", color=cmap(norm(i)), alpha=0.6)

    # Setting plot labels
    ax.set_xlabel("width", fontsize=config_vars.LABEL_FONTSIZE)
    ax.set_ylabel("depth", fontsize=config_vars.LABEL_FONTSIZE)
    ax.set_title("position", fontsize=config_vars.TITLE_FONTSIZE)
    ax.grid(config_vars.GRID)

    sc = ax.scatter(
        aux_x,
        aux_y,
        c=np.arange(len(aux_x)),
        vmin=0,
        vmax=len(x),
        cmap=config_vars.TRAJECTORY_COLORMAP,
        alpha=0.6,
        s=0.1,
    )

    # Setting colorbar to show number of sampled (time steps) recorded
    cbar = plt.colorbar(sc, ax=ax, ticks=[0, len(x)])
    cbar.ax.tick_params(labelsize=config_vars.TICK_LABEL_FONTSIZE)
    cbar.ax.set_yticklabels([0, len(x)], fontsize=config_vars.COLORBAR_LABEL_FONTSIZE)
    lower_lim, upper_lim = np.amin(arena_limits), np.amax(arena_limits)
    ax.set_xlim([lower_lim, upper_lim])
    ax.set_ylim([lower_lim, upper_lim])
    return ax


def fill_nan_with_neighbours(h, sigma=1.0):
    """Fill NaN bins (e.g. locations not visited by the animal) with a
    Gaussian-weighted average of the surrounding valid bins, for display only.

    Parameters
    ----------
    h: ndarray (nybins, nxbins)
        Map with NaN values to fill
    sigma: float
        Width (in bins) of the Gaussian used to average neighbouring bins

    Returns
    -------
    filled: ndarray (nybins, nxbins)
        Copy of h where NaN values are replaced by values interpolated from nearby
        bins. Valid bins are left unchanged.

    """
    h = np.asarray(h, dtype=float)
    nan_mask = ~np.isfinite(h)
    if not nan_mask.any() or nan_mask.all():
        return h.copy()
    valid = (~nan_mask).astype(float)
    numerator = gaussian_filter(np.where(nan_mask, 0.0, h), sigma=sigma)
    denominator = gaussian_filter(valid, sigma=sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth_fill = numerator / denominator
    filled = h.copy()
    filled[nan_mask] = smooth_fill[nan_mask]
    # Large gaps with no valid bins nearby: use the nearest valid bin
    still_nan = ~np.isfinite(filled)
    if still_nan.any():
        nearest = distance_transform_edt(
            still_nan, return_distances=False, return_indices=True
        )
        filled = filled[tuple(nearest)]
    return filled


def make_plot_rate_map(h, ax, title, title_x, title_y, title_cbar, fill_nan=False):
    """Plot function with formating of ratemap plot.

    Parameters
    ----------
    h: ndarray (nybins, nxbins)
        Value to plot in each spatial bin (e.g. firing rate), NaN values are left
        blank. nybins number of bins in y axis, nxbins number of bins in x axis
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        axis from subplot from matplotlib where the ratemap will be plotted.
    title: str
        plot title, tetrode id by default when called
    title_y:  str
        y axis label, "depth" by default when called
    title_x: str
        x axis label, "width" by default when called
    title_cbar: str
        colorbar label, e.g. "Firing rate (Hz)"
    fill_nan: bool
        If True, NaN bins (e.g. unvisited locations) are filled with values from
        nearby bins for display. The input array is not modified.

    Returns
    -------
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        Modified axis where ratemap is plotted

    """
    # Formating ratemap plot
    config_vars = PLOT_CONFIG.RATEMAP
    if fill_nan:
        h = fill_nan_with_neighbours(h)
    sc = ax.imshow(h, cmap=config_vars.RATEMAP_COLORMAP)
    cbar = plt.colorbar(
        sc,
        ax=ax,
        ticks=[np.nanmin(h), np.nanmax(h)],
        orientation="horizontal",
        fraction=0.046,
    )
    cbar.ax.set_xlabel(title_cbar, fontsize=config_vars.COLORBAR_LABEL_FONTSIZE)
    cbar.ax.set_xticklabels(
        [np.round(np.nanmin(h), decimals=2), np.round(np.nanmax(h), decimals=2)],
        fontsize=config_vars.TICK_LABEL_FONTSIZE,
    )
    ax.set_title(title, fontsize=config_vars.TITLE_FONTSIZE)
    ax.set_ylabel(title_y, fontsize=config_vars.LABEL_FONTSIZE)
    ax.set_xlabel(title_x, fontsize=config_vars.LABEL_FONTSIZE)
    ax.grid(config_vars.GRID)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def render_mpl_table(data, ax=None, **kwargs):
    """https://stackoverflow.com/questions/19726663/how-to-save-the-pandas-dataframe-series-data-as-a-figure

    Render an image of a table contained in a pandas dataframe.

    Parameters
    ----------
    data : pandas.DataFrame
        DataFrame to render.

    col_width : float, optional
        Width of columns in table.

    row_height : float, optional
        Height of rows in table.

    font_size : int, optional
        Font size in table.

    bbox : list, optional
        Bounding box (coordinates) for the table.

    ax : matplotlib.axes._subplots.AxesSubplot, optional
        Axis to render table in.

    kwargs : dict, optional
        Dictionary of extra keyword arguments to pass to
        :meth:`matplotlib.table.Table`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the table.

    ax : matplotlib.axes._subplots.AxesSubplot
        Axis the table was rendered in.

    """
    config_vars = PLOT_CONFIG.TABLE
    if ax is None:
        size = (np.array(data.shape[::-1]) + np.array([0, 1])) * np.array(
            [config_vars.col_width, config_vars.row_height]
        )
        fig, ax = plt.subplots(figsize=size)
        ax.axis("off")
    ax.set_axis_off()
    mpl_table = ax.table(
        cellText=data.values,
        bbox=config_vars.BBOX,
        colLabels=data.columns,
        **kwargs,
        cellLoc="center",
    )
    mpl_table.auto_set_font_size(False)
    mpl_table.auto_set_column_width(col=list(range(len(data.columns))))
    mpl_table.set_fontsize(config_vars.TABLE_FONTSIZE)

    for k, cell in mpl_table._cells.items():
        cell.set_edgecolor(config_vars.EDGE_COLOR)
        if k[0] == 0 or k[1] < config_vars.HEADER_COLUMNS:
            cell.set_text_props(weight="bold", color=config_vars.TEXT_COLOR)
            cell.set_facecolor(config_vars.HEADER_COLOR)
        else:
            cell.set_facecolor(config_vars.ROW_COLOR[k[0] % len(config_vars.ROW_COLOR)])
    return ax.get_figure(), ax


def make_agent_comparison(
    envs,
    parameters,
    agents,
    exps=None,
    recording_index=None,
    tetrode_id=None,
    GridScorer=None,
    figsize=None,
    horizontal_axis_spacing=None,
    vertical_axis_spacing=None,
):
    """Plot function to compare agents in a given environment.

    Parameters
    ----------
    envs:
        Arena environment where the agent was trained and tested
    parameters:
        List of dictionaries with the parameters of the environment and agent
    agents:
        List of agents to compare
    exp:
        Objects of the class Experiment to compare with the agent
        If None, the experimental data is will be searched in the environment
    recording_index: int
        Index of the recording to plot
    tetrode_id:
        Tetrode id to plot, as in Hafting and Sargolini experiment classes
    GridScorer:
        Object of the class Gridscore (or custom gridscore routine) to compute the grid
        scores

    Returns
    -------
    ax: mpl.axes._subplots.AxesSubplot (matplotlib axis from subplots)
        Modified axis where the comparison is plotted

    """
    from neuralplayground.config import PLOT_CONFIG

    config_vars = PLOT_CONFIG.AGENT_COMPARISON
    if figsize is not None:
        config_vars.FIGSIZE = figsize
    if horizontal_axis_spacing is not None:
        config_vars.HORIZONTAL_AXIS_SPACING = horizontal_axis_spacing
    if vertical_axis_spacing is not None:
        config_vars.VERTICAL_AXIS_SPACING = vertical_axis_spacing

    exp_data = False
    for j, env in enumerate(envs):
        if hasattr(env, "show_data"):
            exp_data = True

    if exps is not None:
        if exp_data:
            f, ax = plt.subplots(
                5,
                len(agents) + len(envs) + len(exps),
                figsize=(
                    config_vars.FIGSIZE[0] * (len(agents) + 2),
                    config_vars.FIGSIZE[1],
                ),
            )
        else:
            f, ax = plt.subplots(
                3,
                len(agents) + len(envs) + len(exps),
                figsize=(
                    config_vars.FIGSIZE[0] * (len(agents) + 1),
                    config_vars.FIGSIZE[1],
                ),
            )
    else:
        if exp_data:
            f, ax = plt.subplots(
                5,
                len(agents) + len(envs),
                figsize=(
                    config_vars.FIGSIZE[0] * (len(agents) + 1),
                    config_vars.FIGSIZE[1],
                ),
            )
        else:
            f, ax = plt.subplots(
                3,
                len(agents) + len(envs),
                figsize=(
                    config_vars.FIGSIZE[0] * (len(agents) + 1),
                    config_vars.FIGSIZE[1],
                ),
            )

    plt.subplots_adjust(wspace=config_vars.HORIZONTAL_AXIS_SPACING)
    plt.subplots_adjust(hspace=config_vars.VERTICAL_AXIS_SPACING)

    for k, env in enumerate(envs):
        # render_mpl_table( pd.DataFrame([parameters[0]["env_params"]]),ax=ax[0, k],)
        ax[0, k].text(0, 1.1, env.environment_name, fontsize=config_vars.TEXT_FONTSIZE)
        ax[0, k].set_axis_off()
        for p, text in enumerate(parameters[k]["env_params"]):
            ax[0, k].text(0, 1, "Env param", fontsize=config_vars.TEXT_FONTSIZE)
            variable = parameters[k]["env_params"][text]
            ax[0, k].text(
                0,
                0.9 - ((p) * 0.1),
                text + ": " + str(variable),
                fontsize=config_vars.TEXT_FONTSIZE,
            )
            ax[0, k].set_axis_off()

        if hasattr(env, "plot_trajectory"):
            env.plot_trajectory(ax=ax[1, k])
        else:
            ax[1, k].text(0, 1, "No Trajectory map", fontsize=config_vars.TEXT_FONTSIZE)
            ax[1, k].set_axis_off()

        if hasattr(env, "show_data"):
            ax[2, k].set_axis_off()
            render_mpl_table(
                data=env.recording_list,
                ax=ax[2, k],
            )
            env.plot_recording_tetr(
                recording_index=recording_index, tetrode_id=tetrode_id, ax=ax[3][k]
            )
            r_out_im, x_bin, y_bin = env.tetrode_ratemap()
            GridScorer_SR = GridScorer(x_bin - 1)
            GridScorer_SR.plot_grid_score(
                r_out_im=r_out_im, plot=config_vars.PLOT_SAC_EXP, ax=ax[4][k]
            )

        if exp_data:
            ax[2][k].set_axis_off()
            ax[3][k].set_axis_off()
            ax[4][k].set_axis_off()
        else:
            ax[2][k].set_axis_off()

    for i, agent in enumerate(agents):
        ax[0][i + k + 1].set_axis_off()
        for j, text in enumerate(parameters[i]["agent_params"]):
            if j > 9:
                variable = parameters[i]["agent_params"][text]
                ax[0, i + k + 1].text(
                    0.6,
                    1 - ((j - 9) * 0.1),
                    text + ": " + str(variable),
                    fontsize=config_vars.TEXT_FONTSIZE,
                )
                ax[0, i + k + 1].set_axis_off()
            else:
                ax[0, i + k + 1].text(
                    0, 1, "Agent param", fontsize=config_vars.TEXT_FONTSIZE
                )
                variable = parameters[i]["agent_params"][text]
                ax[0, i + k + 1].text(
                    0,
                    0.9 - ((j) * 0.1),
                    text + ": " + str(variable),
                    fontsize=config_vars.TEXT_FONTSIZE,
                )
                ax[0, i + k + 1].set_axis_off()
        if hasattr(agent, "plot_rate_map"):
            agent.plot_rate_map(ax=ax[1][1 + i + k])
            GridScorer_SR = GridScorer(agent.resolution_width)
            GridScorer_SR.plot_grid_score(
                r_out_im=agent.get_rate_map_matrix(),
                plot=config_vars.PLOT_SAC_AGT,
                ax=ax[2, 1 + i + k],
            )
        else:
            ax[1, i + k + 1].text(
                0, 1, "No Rate map", fontsize=config_vars.TEXT_FONTSIZE
            )
            ax[1][i + k + 1].set_axis_off()
            ax[2][i + k + 1].set_axis_off()
            # render_mpl_table(data=pd.DataFrame([parameters[i]["agent_params"]]),
            # ax=ax[0, 1 + i + k])
        if exp_data:
            ax[3][1 + i + k].set_axis_off()
            ax[4][1 + i + k].set_axis_off()

    if exps is not None:
        for m, exp in enumerate(exps):
            if exp is not None:
                ax[0, i + k + m + 2].text(
                    0, 1.1, exp.experiment_name, fontsize=config_vars.FONTSIZE
                )
                render_mpl_table(exp.recording_list, ax=ax[0, i + k + m + 2])
                exp.plot_recording_tetr(
                    recording_index=recording_index,
                    tetrode_id=tetrode_id,
                    ax=ax[1][i + k + m + 2],
                )
                r_out_im, x_bin, y_bin = exp.tetrode_ratemap()
                GridScorer_SR = GridScorer(x_bin - 1)
                GridScorer_SR.plot_grid_score(
                    r_out_im=r_out_im,
                    plot=config_vars.PLOT_SAC_EXP,
                    ax=ax[2][i + k + m + 2],
                )
                if exp_data:
                    ax[3][i + k + m + 2].set_axis_off()
                    ax[4][i + k + m + 2].set_axis_off()
    return ax


def animate_ratemap_construction(
    time_array,
    spikes,
    x,
    y,
    arena_limits,
    bin_size: float = 2.0,
    t_max: float = None,
    n_frames: int = 80,
    interval: int = 100,
    smoothing_sigma: float = 5.0,
    figsize: tuple = (9, 4.2),
    dpi: int = 72,
    title: str = None,
):
    """Animation of a rate map being built from spikes as the animal moves.

    Left: the trajectory up to the current time, the animal's current position
    (black) and a red dot at the animal's position every time the neuron fires.
    Right: the rate map computed with the data up to the current time, with
    OnlineRateMap (same computation as get_2D_ratemap and tetrode_ratemap).

    Parameters
    ----------
    time_array: ndarray (n_samples,)
        timestamps in seconds of the position samples
    spikes: ndarray (n_spikes,)
        spike times in seconds
    x, y: ndarray (n_samples,)
        position of the animal at each timestamp
    arena_limits: ndarray (2, 2)
        [[x_min, x_max], [y_min, y_max]] limits of the arena
    bin_size: float
        bin size of the rate map, in the units of x and y
    t_max: float
        animate the recording up to this time in seconds, whole recording if None
    n_frames: int
        number of frames of the animation
    interval: int
        delay between frames in milliseconds
    smoothing_sigma: float
        width of the Gaussian smoothing of the rate map, in the units of x and y
    figsize: tuple
        figure size
    dpi: int
        resolution of the frames; lower values give a smaller animation
    title: str
        figure title

    Returns
    -------
    anim: matplotlib.animation.FuncAnimation
        To show it in a notebook: IPython.display.HTML(anim.to_jshtml())

    """
    from matplotlib import animation

    arena_limits = np.asarray(arena_limits, dtype=float)
    x_size = int((arena_limits[0, 1] - arena_limits[0, 0]) / bin_size)
    y_size = int((arena_limits[1, 1] - arena_limits[1, 0]) / bin_size)
    position = np.stack([np.ravel(time_array), np.ravel(x), np.ravel(y)], axis=1)
    online = OnlineRateMap(
        spikes,
        position,
        size=(y_size, x_size),
        x_range=tuple(arena_limits[0]),
        y_range=tuple(arena_limits[1]),
        smoothing_sigma=smoothing_sigma,
    )
    t_pos, x_pos, y_pos = online.samples["t"], online.samples["x"], online.samples["y"]
    t_start = t_pos[0]
    t_stop = t_pos[-1] if t_max is None else min(t_max, t_pos[-1])
    # End of the time window of each frame (window excludes its end, so the last
    # frame ends just after t_stop to include the last position sample)
    frame_times = np.linspace(t_start, t_stop, n_frames + 1)[1:]
    frame_times[-1] = np.nextafter(t_stop, np.inf)

    # Fixed colour scale: the final map of the animated period
    final_map = online.get_ratemap(t_end=frame_times[-1])
    vmax = np.nanmax(final_map) if np.isfinite(final_map).any() else 1.0

    fig, (ax_path, ax_map) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
    extent = (
        arena_limits[0, 0],
        arena_limits[0, 1],
        arena_limits[1, 0],
        arena_limits[1, 1],
    )
    for ax in (ax_path, ax_map):
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_xlabel("width")
    ax_path.set_ylabel("depth")
    ax_path.set_title("Trajectory and spikes")
    ax_map.set_title("Rate map so far")
    (path_line,) = ax_path.plot([], [], color="0.6", lw=0.6)
    spike_dots = ax_path.scatter([], [], s=8, color="red", zorder=3)
    (animal_dot,) = ax_path.plot([], [], "o", color="black", ms=6, zorder=4)
    spike_handle = mpl.lines.Line2D([], [], marker="o", ms=4, ls="", color="red")
    ax_path.legend(
        [spike_handle], ["spike"], loc="upper right", fontsize=8, framealpha=0.8
    )
    image = ax_map.imshow(
        np.full((y_size, x_size), np.nan), cmap="jet", vmin=0, vmax=vmax, extent=extent
    )
    fig.colorbar(image, ax=ax_map, label="Firing rate (Hz)", fraction=0.046)
    time_text = fig.suptitle("")
    plt.tight_layout()

    def update(frame):
        t_now = frame_times[frame]
        n = np.searchsorted(t_pos, t_now, side="right")
        path_line.set_data(x_pos[:n], y_pos[:n])
        animal_dot.set_data([x_pos[max(n - 1, 0)]], [y_pos[max(n - 1, 0)]])
        sx, sy = online.get_spike_positions(t_end=t_now, t_init=t_start)
        spike_dots.set_offsets(
            np.column_stack([sx, sy]) if len(sx) else np.empty((0, 2))
        )
        image.set_data(online.get_ratemap(t_end=t_now, t_init=t_start))
        prefix = f"{title}   " if title else ""
        time_text.set_text(f"{prefix}t = {t_now - t_start:.0f} s, {len(sx)} spikes")
        return path_line, animal_dot, spike_dots, image, time_text

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=interval, blit=False
    )
    plt.close(fig)  # avoid a duplicated static figure in notebooks
    return anim

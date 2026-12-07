# Comparison

* [1 Introduction](#1-Introduction)
* [2 Metrics Implemented](#2-Model-Implemented)
* [3 How to Contribute](#3-How-to-Contribute)


## 1. Introduction

This class includes a set of functions that will help when comparing various models against experimental data. More specifically these metrics will compare an agent's neural representations of the environment against other agents or experimental data. For the moment, two metrics are implemented: the grid score, through the `GridScorer` class, and the place cell score, through the `PlaceCellScorer` class.


## 2. Metrics-Implemented

  1. [GridScore](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/blob/main/neuralplayground/comparison/metrics.py)

     The `GridScorer` class quantifies how hexagonally periodic a 2D firing rate map is, which is the signature of grid cells:

     * **Spatial autocorrelogram (SAC)**: the rate map is correlated with shifted copies of itself (unvisited bins are ignored).
       For a grid cell, the SAC shows a central peak surrounded by six peaks arranged in a hexagon.
     * **Peak detection**: peaks in the SAC are found and segmented (watershed), and the six peaks closest to the centre are kept.
       From these, the grid **scale** (median distance of the six peaks to the centre) and **orientation**
       (angle of the first peak counter-clockwise from 3 o'clock) are computed.
     * **Gridness score**: the SAC is masked to a ring containing the six surrounding peaks (excluding the central peak),
       rotated in 30° steps, and correlated (Pearson's r) with the unrotated version. The score is
       $\text{gridscore} = \min(r_{60°}, r_{120°}) - \max(r_{30°}, r_{90°}, r_{150°})$.
       A hexagonal pattern matches itself at 60° and 120° rotations but not at 30°, 90° and 150°, giving a high positive score;
       non-periodic maps score near or below zero.

     `get_scores(rate_map)` returns the SAC and a dictionary with the grid score, scale, orientation, peak coordinates and rotational correlations,
     and `plot_grid_score(rate_map)` plots the SAC with its grid score.
     For an example of the use of the `GridScorer` class see [the Jupyter Notebook](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/blob/main/examples/comparisons_examples/comparison_examples_score.ipynb).

  2. [PlaceCellScore](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/blob/main/neuralplayground/comparison/place_cell_metrics.py)

     The `PlaceCellScorer` class quantifies how place-cell-like a 2D firing rate map is, using two complementary measures:

     * **Spatial information** (Skaggs et al., 1993): how many bits of information about the animal's location a single spike carries,
       $I = \sum_i p_i \frac{\lambda_i}{\bar{\lambda}} \log_2 \frac{\lambda_i}{\bar{\lambda}}$,
       where $p_i$ is the occupancy probability of bin $i$, $\lambda_i$ its firing rate and $\bar{\lambda}$ the mean firing rate.
       A cell firing uniformly everywhere scores 0, while a cell with a single compact field scores high (place cells typically ~1–4 bits/spike).
       If no occupancy map is given, uniform occupancy over visited bins is assumed.
     * **Place field detection**: bins with a firing rate above a fraction of the peak rate (`field_threshold_fraction`, default 0.2) are grouped into contiguous regions,
       and regions smaller than `min_bins_per_field` (default 9) are discarded. This gives the number of fields, their sizes, and the location of each field's peak.

     `get_scores(rate_map, occupancy_map=None)` returns all of these metrics in a dictionary, and `plot_place_fields(rate_map)` plots the rate map with the detected fields outlined.
     For an example of the use of the `PlaceCellScorer` class on experimental data and agents see [the Jupyter Notebook](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/blob/main/examples/comparisons_examples/place_cell_score_example.ipynb).

## 3. How-to-Contribute

  1. Create a file that indicates the appropriate reference to the metric.

  2. Create a class which implements the metric given neural representations.

  3. Create or add to [Examples](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/tree/main/examples/agent_examples) jupyter notebook for the new metric where you can compare models in a chosen environment with selected experimental data.

  4. Record your contribution

All contributions should be submitted through a pull request that we will later access.
Before sending a pull request, make sure you have the following:

1. Checked the Licensing frameworks.

2. Followed the [Style Guide](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/blob/main/documents/style_guide.md).

3. Implemented and ran [Test](https://github.com/SainsburyWellcomeCentre/NeuralPlayground/tree/main/tests).

4. Comment your work

All contributions to the repository are acknowledged through the all-contributors bot.

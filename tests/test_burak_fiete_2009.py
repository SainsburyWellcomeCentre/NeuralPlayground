import numpy as np
import pytest

from neuralplayground.agents import AgentCore, BurakFiete2009
from neuralplayground.arenas import Simple2D


@pytest.fixture(scope="module")
def agent():
    return BurakFiete2009(n=64, room_width=100, room_depth=100, time_step_size=0.02)


@pytest.fixture
def environment():
    return Simple2D(
        arena_x_limits=(-50, 50), arena_y_limits=(-50, 50), time_step_size=0.02
    )


def test_init_model(agent):
    assert isinstance(agent, AgentCore)
    assert isinstance(agent, BurakFiete2009)


def test_lattice_forms(agent):
    # the uniform state is unstable and a lattice of bumps forms
    assert agent.linear_gain() > 1.0
    s = agent.neural_response()
    assert s.shape == (64, 64)
    assert s.std() > 0.2 * s.max()
    assert 12.0 < agent.lattice_period() < 20.0


def test_printed_parameters_do_not_form_a_lattice():
    agent = BurakFiete2009(n=64, gamma_over_beta=1.05, form_pattern=False)
    assert agent.linear_gain() < 1.0


def test_velocity_response_is_linear(agent):
    flow = agent.velocity_response([0.25, 0.5], duration=1.0)
    assert flow[0, 0] > 1.0
    assert flow[1, 0] / flow[0, 0] == pytest.approx(2.0, rel=0.1)
    assert np.all(np.abs(flow[:, 1]) < 0.1 * np.abs(flow[:, 0]))


def test_agent_interaction(agent, environment):
    obs, state = environment.reset()
    n_steps = 50
    for _ in range(n_steps):
        action = agent.act(obs)
        agent.update()
        obs, state, reward = environment.step(action)
    history = agent.history()
    assert history["position"].shape == (n_steps, 2)
    assert history["displacement"].shape == (n_steps, 2)
    assert np.all(np.isfinite(agent.path_integration_error()))
    assert agent.get_ratemap_matrix(bin_size=10.0).shape == (10, 10)


def test_spiking_aperiodic_network(environment):
    agent = BurakFiete2009(
        n=64,
        periodic=False,
        spiking=True,
        cv_m=2,
        room_width=100,
        room_depth=100,
        time_step_size=0.02,
    )
    obs, state = environment.reset()
    for _ in range(10):
        obs, state, reward = environment.step(agent.act(obs))
    assert np.all(np.isfinite(agent.neural_response()))
    assert len(agent.history()["activity"]) == 10

"""The ycb-grasp entry's engine-free parts on the CPU: the state size per hand, the actor sized
from its weights, and the hand targets an action gives (the O6's shafts, or the O30's joints
through the demonstration's synergy)."""

import numpy as np
import pytest
import torch

from linker_sim_isaac import gallery

play = gallery.load("ycb-grasp")


def test_state_size_per_hand():
    assert play.state_dim(6) == play.STATE_DIM == 59
    assert play.state_dim(20) == 101
    assert set(play.HANDS) == {"o6", "o30"} and play.HANDS["o30"]["assembly"] == "lw_v0_o30"


@pytest.mark.parametrize("shafts", [6, 20])
def test_the_actor_is_sized_by_its_hand(tmp_path, shafts):
    actor = play.Actor(play.state_dim(shafts))
    demo = {"demo/hand": np.zeros((10, shafts)), "demo/settle_end": np.array(3)}
    path = tmp_path / "policy.npz"
    np.savez(path, **{k: v.numpy() for k, v in actor.state_dict().items()}, **demo)
    loaded, d = play.load_policy(path)
    assert loaded.state_dim == play.state_dim(shafts) and d["settle_end"] == 3
    obs = torch.zeros(2, play.state_dim(shafts) + 3 * play.POINTS)
    assert loaded(obs).shape == (2, 12)


def scene(shafts):
    """A GraspScene with only what hand_plan reads: a short demonstration, the joint ranges."""
    s = object.__new__(play.GraspScene)
    s.device = "cpu"
    s.demo = {"close_start": 2, "close_end": 6, "lift_start": 9}
    f64 = dict(dtype=torch.float64)
    s.demo_hand = torch.linspace(0, 0.5, 7, **f64)[:, None].expand(7, shafts).clone()
    s.lower = torch.zeros(7 + shafts, **f64)
    s.upper = torch.full((7 + shafts,), 1.2, **f64)
    s.synergy = None
    if shafts != 6:
        rng = np.random.default_rng(0)
        s.synergy = torch.tensor(rng.uniform(0, 1, (shafts, 6)), **f64)
        s.demo_hand_o6 = torch.linspace(0, 0.4, 7, **f64)[:, None].expand(7, 6).clone()
        s.o6_lower, s.o6_upper = torch.zeros(6, **f64), torch.full((6,), 0.6, **f64)
    return s


def test_o6_offsets_add_to_its_shafts_while_the_hand_closes():
    s = scene(6)
    hand = s.hand_plan(torch.full((1, 6), 0.3, dtype=torch.float64))
    assert hand.shape == (1, 9, 6)
    torch.testing.assert_close(hand[0, :3], s.demo_hand[:3])  # before closing: the demonstration
    torch.testing.assert_close(hand[0, 6:], (s.demo_hand[6] + 0.3).expand(3, 6))  # closed: + offsets


def test_o30_offsets_are_clipped_as_the_o6s_then_mapped_by_the_synergy():
    s = scene(20)
    offsets = torch.tensor([[0.5, -0.5, 0.1, 0.0, 0.3, 0.9]], dtype=torch.float64)
    hand = s.hand_plan(offsets)
    assert hand.shape == (1, 9, 20)
    base = s.demo_hand_o6[6]
    applied = torch.minimum(torch.maximum(base + offsets[0], s.o6_lower), s.o6_upper) - base
    expected = (s.demo_hand[6] + s.synergy @ applied).clamp(0, 1.2)
    torch.testing.assert_close(hand[0, -1], expected)
    torch.testing.assert_close(s.hand_plan(torch.zeros(1, 6, dtype=torch.float64))[0], s.demo_hand[[0, 1, 2, 3, 4, 5, 6, 6, 6]])

from __future__ import annotations

import numpy as np

from curiosity_agent.planner import next_action_from_step
from curiosity_agent.memory import KnowledgeMap
from curiosity_agent.diayn import DIAYNDiscriminator, DIAYNConfig
from curiosity_agent.rnd import RND
from curiosity_agent.utils import encode_state, seed_everything


def test_planner_actions() -> None:
    assert next_action_from_step((2, 2), (2, 1)) == 0
    assert next_action_from_step((2, 2), (2, 3)) == 1
    assert next_action_from_step((2, 2), (1, 2)) == 2
    assert next_action_from_step((2, 2), (3, 2)) == 3


def test_novelty_decay() -> None:
    km = KnowledgeMap(width=5, height=5)
    p = (1, 1)
    n1 = km.get_novelty(p)
    km.record_visit(p)
    n2 = km.get_novelty(p)
    km.record_visit(p)
    n3 = km.get_novelty(p)
    assert n1 >= n2 >= n3


def test_diayn_softmax() -> None:
    disc = DIAYNDiscriminator(input_dim=6, config=DIAYNConfig(num_skills=4))
    x = np.zeros((2, 6), dtype=np.float32)
    probs = disc._softmax(disc.net.predict(x))
    sums = probs.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5)


def test_rnd_error_decreases() -> None:
    seed_everything(0)
    rnd = RND(input_dim=6, hidden=32, lr=1e-3)
    v = np.array([0.1, 0.2, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    # Measure raw MSE before and after several training steps
    x = v[None, :]
    t0 = rnd.target.predict(x)
    p0 = rnd.predictor.predict(x)
    mse0 = float(np.mean((t0 - p0) ** 2))
    for _ in range(20):
        rnd.compute_bonus(v, train=True)
    t1 = rnd.target.predict(x)
    p1 = rnd.predictor.predict(x)
    mse1 = float(np.mean((t1 - p1) ** 2))
    assert mse1 < mse0


def test_frontier_cache_consistency() -> None:
    km = KnowledgeMap(width=4, height=4)
    km.record_visit((1, 1))
    f1 = set(km.frontier_cells())
    f2 = set(km.frontier_cells_cached())
    assert f1 == f2
    km.record_visit((1, 2))
    f3 = set(km.frontier_cells())
    f4 = set(km.frontier_cells_cached())
    assert f3 == f4


if __name__ == "__main__":
    # Simple runner
    tests = [
        test_planner_actions,
        test_novelty_decay,
        test_diayn_softmax,
        test_rnd_error_decreases,
        test_frontier_cache_consistency,
    ]
    passed = 0
    for t in tests:
        t()
        passed += 1
    print(f"Passed {passed}/{len(tests)} tests.")

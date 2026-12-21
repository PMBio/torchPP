"""HYPRO (torchpp/tpp/hypro.py): the contrastive loss against hand computations and a fixed-seed regression, a frozen
base, selection and resampling, save and load, and training through the trainer."""

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from helpers import create_model
from torchpp.tpp._fixed_count import make_generator
from torchpp.tpp.base_tpp import GenerativeTPP
from torchpp.tpp.hypro import Hypro
from torchpp.training import load_model, save_model
from torchpp.training.trainer import default_fit_config, fit
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


def _seq(times, types):
    return MVEventData(torch.tensor(times, dtype=torch.float64), torch.tensor(types))


def _periodic(n, D=4, gap=1.0):
    return _seq([gap * (i + 1) for i in range(n)], [i % D for i in range(n)])


def _batch1(seq):
    return BatchedMVEventData(mv_events=[seq])


class QueueBase(GenerativeTPP):
    """Base process stub: continuation ``i`` of a call is the ``i``-th queued ``(times, types)``, cycling."""

    def __init__(self, candidates, D=3):
        super().__init__(D=D, seed=0)
        self.cands, self.calls = candidates, 0

    def _generative_loss(self, ts):
        return torch.zeros(len(ts.time_points))

    def _history_mode(self):
        return "required"

    def _draw_events(self, history, start, rng):
        ct, cy = self.cands[self.calls % len(self.cands)]
        self.calls += 1
        return torch.tensor(ct, dtype=torch.float64), torch.tensor(cy), float("inf")


class NoisyPeriodicBase(GenerativeTPP):
    """Candidate generator for the periodic process: each event has the right type with probability 0.75, else a
    random one, and the gap is 1 plus noise."""

    def __init__(self, D=4):
        super().__init__(D=D, seed=0)

    def _generative_loss(self, ts):
        return torch.zeros(len(ts.time_points))

    def _history_mode(self):
        return "required"

    def _draw_events(self, history, start, rng):
        gen = make_generator(rng, "cpu")
        t0, y0 = float(history.time_points[-1]), int(history.event_types[-1])
        t, y = [], []
        for j in range(8):
            right = (y0 + 1 + j) % self.D
            wrong = int(torch.randint(self.D, (1,), generator=gen))
            y.append(right if float(torch.rand((), generator=gen)) < 0.75 else wrong)
            t0 += max(0.05, 1.0 + 0.25 * float(torch.randn((), generator=gen)))
            t.append(t0)
        return torch.tensor(t, dtype=torch.float64), torch.tensor(y), float("inf")


def _stub_energies(m, values):
    m._energy_values = lambda packed: torch.tensor(values[: len(packed)], dtype=torch.float32)


def test_loss_by_hand_for_two_candidates():
    cands = [([3.5, 4.0], [1, 2]), ([2.5, 5.0], [0, 0])]
    m = Hypro(base=QueueBase(cands), n_forecast=2, context=3, num_candidates=2, hidden_size=4, emb_dim=4,
              iet_scale=0.8, seed=0)
    seq = _seq([0.5, 1.0, 2.0, 3.0], [2, 0, 1, 2])  # K + 2 events: the single position is i = 1
    loss = m.loss(_batch1(seq))
    assert loss.shape == (1,)

    def energy(times, types, last):
        t, y = torch.tensor(times), torch.tensor(types)
        dt = torch.zeros_like(t)
        dt[1:] = (t[1:] - t[:-1]).clamp(min=0)
        x = torch.cat([torch.log1p(dt / 0.8)[:, None].float(), m.energy.emb(y)], -1)
        h = m.energy.rnn(x[None])[0][0, last]
        return m.energy.head(h).item()

    # context: events 0, 1 left-padded to 3 with the first event's time and the padding type 3
    ctx_t, ctx_y = [0.5, 0.5, 1.0], [3, 2, 0]
    e_pos = energy(ctx_t + [2.0, 3.0], ctx_y + [1, 2], 4)
    e_neg = [energy(ctx_t + c[0], ctx_y + c[1], 4) for c in cands]
    ls = lambda z: -math.log1p(math.exp(-z))  # noqa: E731  log sigmoid
    assert loss.item() == pytest.approx(-(ls(-e_pos) + sum(ls(e) for e in e_neg)), rel=1e-5)
    # the value of a standalone implementation of HoTPP's loss, same weights from seed 0 and the same inputs
    assert loss.item() == pytest.approx(1.952161431312561, rel=1e-5)


def test_loss_is_a_sum_over_sampled_positions_per_sequence():
    base = QueueBase([([30.5, 31.0], [1, 2])])
    m = Hypro(base=base, n_forecast=2, num_candidates=2, hidden_size=4, max_positions=None, seed=0)
    ts = BatchedMVEventData(mv_events=[_periodic(6, 3), _periodic(3, 3), _periodic(5, 3)])
    loss = m.loss(ts)  # positions i = 1 .. L - K - 1: 3, 0 and 2 positions
    assert loss.shape == (3,) and loss[1] == 0
    assert base.calls == (3 + 2) * 2  # num_candidates draws per position
    assert bool((loss[[0, 2]] > 0).all())

    def by_hand(seq, positions):
        total, K = 0.0, 2
        for i in positions:
            ct, cy = [30.5, 31.0], [1, 2]
            ctx_t, ctx_y = seq.time_points[: i + 1].tolist(), seq.event_types[: i + 1].tolist()
            e = m._energy_values([m._pack(torch.tensor(ctx_t, dtype=torch.float64), torch.tensor(ctx_y),
                                          torch.tensor(a, dtype=torch.float64), torch.tensor(b))
                                  for a, b in [(seq.time_points[i + 1: i + 1 + K].tolist(), seq.event_types[i + 1: i + 1 + K].tolist()),
                                               (ct, cy), (ct, cy)]])
            total += float(-(F.logsigmoid(-e[0]) + F.logsigmoid(e[1]) + F.logsigmoid(e[2])))
        return total

    with torch.no_grad():
        assert loss[0].item() == pytest.approx(by_hand(_periodic(6, 3), [1, 2, 3]), rel=1e-5)
        assert loss[2].item() == pytest.approx(by_hand(_periodic(5, 3), [1, 2]), rel=1e-5)
    m2 = Hypro(base=QueueBase([([30.5, 31.0], [1, 2])]), n_forecast=2, num_candidates=2, hidden_size=4,
               max_positions=1, seed=0)
    m2.loss(ts)
    assert m2.base.calls == 2 * 2


def test_base_is_frozen_in_the_state_dict_and_kept_in_eval_mode():
    base = create_model("const_exp_hawkes", d=3, seed=0)
    m = Hypro(base=base, n_forecast=2, num_candidates=2, hidden_size=4)
    assert not any(p.requires_grad for p in base.parameters())
    assert all(n.startswith("energy.") for n, p in m.named_parameters() if p.requires_grad)
    assert any(k.startswith("base.") for k in m.state_dict())
    m.train()
    assert m.training and not base.training
    m.eval().train()
    assert not base.training


def test_loss_gradient_reaches_only_the_energy_model():
    base = create_model("const_exp_hawkes", d=3, seed=0)
    m = Hypro(base=base, n_forecast=2, num_candidates=2, hidden_size=4, seed=0)
    m.loss(_batch1(_periodic(7, 3))).sum().backward()
    assert all(p.grad is not None for p in m.energy.parameters())
    assert all(p.grad is None for p in base.parameters())


def test_fit_trains_the_energy_model_and_leaves_the_base_unchanged():
    base = create_model("const_exp_hawkes", d=3, seed=0)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    m = Hypro(base=base, n_forecast=3, num_candidates=3, hidden_size=4, seed=0)
    energy_before = {k: v.clone() for k, v in m.energy.state_dict().items()}
    cfg = default_fit_config()
    cfg.training.num_steps, cfg.training.learning_rate, cfg.training.weight_decay = 3, 1e-2, 0.1
    cfg.batching.batch_size = 2
    seqs = [_periodic(8, 3), _periodic(9, 3)]
    fit(m, seqs, None, cfg, seed=0)
    assert all(torch.equal(before[k], v) for k, v in base.state_dict().items())
    assert any(not torch.equal(energy_before[k], v) for k, v in m.energy.state_dict().items())
    assert not base.training


def test_best_selection_returns_the_lowest_energy_candidate():
    cands = [([2.0, 3.0], [0, 1]), ([2.5, 3.5], [1, 1]), ([2.2, 9.0], [2, 0])]
    m = Hypro(base=QueueBase(cands), n_forecast=2, num_candidates=3, context=2, selection="best")
    hist = _seq([1.0, 1.5], [0, 1])
    _stub_energies(m, [0.3, -1.0, 2.0])
    out = m.sample(hist, rng=0)
    assert out.sequence.time_points[2:].tolist() == [2.5, 3.5] and out.sequence.event_types[2:].tolist() == [1, 1]
    assert [p.argmax().item() for p in out.mark_probs] == [1, 1]
    _stub_energies(m, [0.3, 1.0, -2.0])
    assert m.sample(hist, rng=0).sequence.time_points[2:].tolist() == pytest.approx([2.2, 9.0])


def test_resampling_follows_softmax_of_negative_energy():
    cands = [([2.0, 3.0], [0, 1]), ([2.5, 3.5], [1, 1]), ([2.2, 9.0], [2, 0])]
    m = Hypro(base=QueueBase(cands), n_forecast=2, num_candidates=3, context=2, selection="sample")
    energies = [0.0, math.log(5 / 3), math.log(5 / 2)]  # weights 0.5, 0.3, 0.2
    _stub_energies(m, energies)
    hist = _seq([1.0, 1.5], [0, 1])
    n = 4000
    first = [float(m.sample(hist, rng=i).sequence.time_points[2]) for i in range(n)]
    for time, p in ((2.0, 0.5), (2.5, 0.3), (2.2, 0.2)):
        freq = sum(abs(f - time) < 1e-9 for f in first) / n
        assert abs(freq - p) < 4 * math.sqrt(p * (1 - p) / n), (time, freq)
    # the same rng gives the same draw
    assert m.sample(hist, rng=11).sequence.time_points.tolist() == m.sample(hist, rng=11).sequence.time_points.tolist()


def test_perfect_energy_returns_the_ground_truth_continuation():
    seq = _periodic(12, 3)
    truth_t, truth_y = seq.time_points[6:9].tolist(), seq.event_types[6:9].tolist()
    cands = [([7.1, 8.0, 9.5], [2, 0, 0]), (truth_t, truth_y), ([7.0, 8.4, 9.0], [0, 1, 2])]
    m = Hypro(base=QueueBase(cands), n_forecast=3, num_candidates=3, context=3, selection="best")
    m._energy_values = lambda packed: torch.tensor([-5.0 if p[0][3:].tolist() == truth_t else 5.0 for p in packed])
    out = m.sample(MVEventData(seq.time_points[:6], seq.event_types[:6]), rng=0)
    assert out.sequence.time_points[6:].tolist() == truth_t and out.sequence.event_types[6:].tolist() == truth_y


def test_short_candidates_and_validation():
    m = Hypro(base=QueueBase([([2.0], [1])]), n_forecast=3, num_candidates=2, context=2, selection="best")
    out = m.sample(_seq([1.0, 1.5], [0, 1]), rng=0)
    assert len(out.sequence.time_points) == 3
    with pytest.raises(ValueError, match="at least 1"):
        Hypro(base=QueueBase([]), n_forecast=0)
    with pytest.raises(ValueError, match="selection"):
        Hypro(base=QueueBase([]), selection="x")
    with pytest.raises(TypeError, match="TemporalPointProcess"):
        Hypro(base=torch.nn.Linear(1, 1))
    with pytest.raises(ValueError, match="non-empty history"):
        m.sample(MVEventData(torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.long)))
    with pytest.raises(NotImplementedError, match="generative"):
        m.likelihood(_batch1(_periodic(5, 3)))


def test_training_improves_selection():
    torch.manual_seed(0)
    m = Hypro(base=NoisyPeriodicBase(), n_forecast=4, num_candidates=10, hidden_size=16, emb_dim=8, selection="best", seed=0)
    hist = _periodic(30)

    def accuracy():
        right = 0
        for i in range(60):
            out = m.sample(hist, rng=i)
            types = out.sequence.event_types[30:].tolist()
            right += sum(t == (29 + 1 + j) % 4 for j, t in enumerate(types))
        return right / (60 * 4)

    untrained = accuracy()
    cfg = default_fit_config()
    cfg.training.num_steps, cfg.training.learning_rate = 200, 2e-2
    cfg.batching.batch_size = 4
    fit(m, [_periodic(40) for _ in range(4)], None, cfg, seed=0)
    assert accuracy() > untrained + 0.03


def test_save_and_load_round_trip_records_the_base():
    base = create_model("const_exp_hawkes", d=3, seed=0)
    m = Hypro(base=base, n_forecast=2, num_candidates=2, hidden_size=4, selection="best", seed=0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hypro.pt"
        save_model(path, m)
        loaded = load_model(path)
    assert isinstance(loaded, Hypro) and loaded.selection == "best"
    for (ka, a), (kb, b) in zip(m.state_dict().items(), loaded.state_dict().items()):
        assert ka == kb and torch.equal(a, b)
    assert not any(p.requires_grad for p in loaded.base.parameters()) and not loaded.base.training
    hist = _periodic(6, 3)
    a, b = m.eval().sample(hist, rng=5), loaded.sample(hist, rng=5)
    assert a.sequence.time_points.tolist() == b.sequence.time_points.tolist()


def test_large_absolute_times_are_kept_exactly():
    shift = 1.0e8
    cands = [([shift + 2.0, shift + 3.0], [0, 1])]
    m = Hypro(base=QueueBase(cands), n_forecast=2, num_candidates=1, context=2, hidden_size=4, emb_dim=4, selection="best")
    h = MVEventData(torch.tensor([shift + 1.0, shift + 1.5], dtype=torch.float64), torch.tensor([0, 1]))
    assert m.sample(h, rng=0).sequence.time_points[2:].tolist() == [shift + 2.0, shift + 3.0]


@pytest.mark.parametrize("model_type,D", [("poisson", 1), ("const_exp_hawkes", 2)])
def test_real_base_is_shift_invariant_at_large_absolute_times(model_type, D):
    def run(offset):
        base = create_model(model_type, d=D, seed=0)
        m = Hypro(base=base, n_forecast=3, num_candidates=1, context=2, selection="best", seed=0)
        hist = MVEventData(torch.tensor([1.0, 2.5, 4.0], dtype=torch.float64) + offset, torch.tensor([0, 0, 0]) % D)
        return m.sample(hist, rng=5).sequence.time_points[3:].double().numpy()

    ref, far = run(0.0), run(1e8)
    assert len(ref) > 0 and len(far) == len(ref)
    assert (far - 1e8) == pytest.approx(ref, abs=1e-5)


def test_iet_scale_defaults_to_the_time_scale_of_the_base():
    base = create_model("const_exp_hawkes", d=3, seed=0)
    base.time_scale.fill_(2.5)
    assert Hypro(base=base, n_forecast=2).iet_scale == 2.5
    assert Hypro(base=base, n_forecast=2, iet_scale=4.0).iet_scale == 4.0


class _TObsBase(QueueBase):
    """Base that honours the observation end: its draws start after ``history.T_obs``; records the ones it saw."""

    def __init__(self, D=3):
        super().__init__([], D=D)
        self.seen = []

    def _draw_events(self, history, start, rng):
        self.seen.append(float(history.T_obs))
        t = float(history.T_obs)
        return torch.tensor([t + 0.5, t + 1.0], dtype=torch.float64), torch.tensor([0, 1]), float("inf")


def test_the_base_receives_the_cut_as_observation_end_and_no_redraw_is_needed():
    import warnings

    base = _TObsBase()
    m = Hypro(base=base, n_forecast=2, num_candidates=3, context=2, selection="best")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = m.sample(_seq([1.0, 1.5], [0, 1]), start=6.0, rng=0)
    assert base.seen == [6.0, 6.0, 6.0]
    assert out.sequence.time_points.tolist() == [1.0, 1.5, 6.5, 7.0]


def test_selection_is_validated_on_assignment():
    m = Hypro(base=QueueBase([([2.0], [1])]), n_forecast=1, num_candidates=1, context=1)
    m.selection = "best"
    assert m.selection == "best"
    with pytest.raises(ValueError, match="selection"):
        m.selection = "bset"
    assert m.selection == "best"


def test_redraw_fallback_for_a_base_that_ignores_the_cut():
    from torchpp.tpp.base_tpp import Sample

    base = QueueBase([([1.8, 2.0], [0, 1])])
    calls = []

    def sample(ts=None, num_steps=None, rng=None, **kwargs):  # ignores T_obs: the first draws start before the cut
        calls.append(1)
        new = torch.tensor([1.8, 2.0] if len(calls) <= 3 else [4.5, 5.0], dtype=torch.float64)
        t = torch.cat([ts.time_points, new])
        y = torch.cat([ts.event_types, torch.tensor([0, 1])])
        return Sample(MVEventData(t, y), t, [torch.ones(3)] * 2)

    base.sample = sample
    m = Hypro(base=base, n_forecast=2, num_candidates=1, context=2, selection="best")
    out = m.sample(_seq([1.0, 1.5], [0, 1]), start=3.0, rng=0)
    assert len(calls) == 4 and out.sequence.time_points.tolist() == [1.0, 1.5, 4.5, 5.0]

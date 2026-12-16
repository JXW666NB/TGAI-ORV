# -*- coding: utf-8 -*-
"""可观测性 CPU 单测：6σ 尖峰检测 / BPB / PPL / CLI 参数校验。"""
import math

import numpy as np
import pytest

from tgai_go.train import observability as OBS
from tgai_go.train import v3_pretrain as VP


def _pyt_ref_check(values, x, window, sigma):
    """PyTorch train_v3.Trainer.check_spike 的逐行复刻（返回 bool, z, mu, sd）。"""
    values.append(float(x))
    if len(values) > window:
        values.pop(0)
    if len(values) < 20:
        return False, None, None, None
    arr = np.asarray(values[:-1])
    mu, sd = float(arr.mean()), float(arr.std())
    if sd <= 1e-9:
        return False, None, mu, sd
    z = (float(x) - mu) / sd
    return bool(z > sigma), z, mu, sd


def test_spike_detector_matches_pytorch_reference():
    rng = np.random.default_rng(0)
    seq = [5.0 + 0.05 * i + float(rng.normal(0, 0.01)) for i in range(40)]
    seq[25] = 8.0          # 尖峰
    seq[30] = 3.0          # 下降不算尖峰
    det = OBS.SpikeDetector(window=32, sigma=6.0)
    ref_vals = []
    fired = []
    for i, x in enumerate(seq):
        got = det.check(x)
        want_spike, z, mu, sd = _pyt_ref_check(ref_vals, x, 32, 6.0)
        assert got["spike"] is want_spike, (i, got, want_spike)
        if z is None:
            assert got["z"] in (None, 0.0)
        else:
            assert got["z"] == pytest.approx(z, rel=0, abs=1e-14)
            assert got["mean"] == pytest.approx(mu, rel=0, abs=1e-14)
            assert got["std"] == pytest.approx(sd, rel=0, abs=1e-14)
        if got["spike"]:
            fired.append(i)
    assert 25 in fired


def test_spike_detector_window_and_zero_sd():
    det = OBS.SpikeDetector(window=4, sigma=0.0, min_window=3)
    # 前 2 个样本不检测；第 3 个样本开始（arr=前 2 个）
    assert det.check(1.0)["spike"] is False
    assert det.check(1.0)["spike"] is False
    r = det.check(1.0)                     # sd=0 → 不判尖峰
    assert r["spike"] is False and r["std"] == 0.0
    r = det.check(2.0)                     # sd=0（前值全 1），仍不判
    assert r["spike"] is False
    r = det.check(5.0)                     # 窗口已含 1,1,2 → sd>0, z>0 → 尖峰
    assert r["spike"] is True
    assert len(det.values) == 4
    det2 = OBS.SpikeDetector(window=100, sigma=6.0, min_window=20)
    for i in range(19):
        assert det2.check(0.001 * i)["spike"] is False


def test_bpb_ppl_metrics():
    loss = 2.0
    bpt = 4.7363
    bpb = OBS.bpb_from_loss(loss, bpt)
    assert bpb == pytest.approx(loss / (bpt * math.log(2.0)), rel=0, abs=1e-15)
    assert OBS.ppl_from_loss(loss) == pytest.approx(math.exp(loss), rel=0, abs=1e-12)
    m = OBS.val_metrics(loss, bpt)
    assert m["val"] == loss and m["bytes_per_token"] == bpt
    assert m["bpb"] == pytest.approx(bpb, rel=0, abs=1e-15)
    assert m["bpb_k"] == pytest.approx(bpt * math.log(2.0), rel=0, abs=1e-15)
    assert m["ppl"] == pytest.approx(math.exp(loss), rel=0, abs=1e-12)
    with pytest.raises(ValueError):
        OBS.bpb_from_loss(1.0, 0.0)


def test_cli_observability_args_and_validation():
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x"])
    assert a.val_every == 0 and a.val_batches == 32
    assert a.bytes_per_token == 3.5035
    assert a.spike_window == 128 and a.spike_sigma == 6.0
    assert a.on_spike == "warn" and a.val_data is None
    a2 = ap.parse_args(["--data", "x", "--val-data", "v", "--val-every", "1000",
                        "--val-batches", "32", "--bytes-per-token", "4.7363",
                        "--spike-window", "128", "--spike-sigma", "6.0",
                        "--on-spike", "abort"])
    assert a2.val_data == ["v"] and a2.val_every == 1000
    assert a2.bytes_per_token == 4.7363 and a2.on_spike == "abort"
    with pytest.raises(SystemExit, match="val-data"):
        VP.main(["--data", "x", "--val-every", "10"])
    with pytest.raises(SystemExit, match="bytes-per-token"):
        VP.main(["--data", "x", "--bytes-per-token", "0"])
    with pytest.raises(SystemExit, match="spike-window"):
        VP.main(["--data", "x", "--spike-window", "0"])
    with pytest.raises(SystemExit, match="spike-sigma"):
        VP.main(["--data", "x", "--spike-sigma", "-1"])


def test_packed_corpus_order_matches_pytorch_epoch_formula(tmp_path):
    """数据顺序对齐 PyTorch train_v3.PackedDataset.order(epoch)。"""
    seq, vocab = 16, 64
    ns = [2, 3]
    starts = [0, ns[0]]
    paths = []
    for si, n in enumerate(ns):
        ids = np.zeros((n, seq), np.int64)
        for k in range(n):
            ids[k, :] = starts[si] + k + 1
        p = tmp_path / ("part-%05d.npz" % si)
        np.savez(p, input_ids=ids, labels=ids.copy(), seg_id=np.zeros_like(ids))
        paths.append(str(p))
    pc = VP.PackedCorpus(sorted(paths), seq=seq, seed=43, vocab=vocab,
                         verbose=False)
    for epoch in (0, 999):
        rng = np.random.default_rng(43 + epoch * 100003)
        shard_order = rng.permutation(len(ns))
        expected = []
        for si in shard_order:
            local = rng.permutation(ns[int(si)])
            expected.extend((starts[int(si)] + local).tolist())
        pc.rewind(epoch=epoch)
        got = [int(x) - 1 for x in pc.take(len(expected))[0][:, 0]]
        assert got == expected, (epoch, got, expected)
        # window_order(epoch, rank) 必须等于 PyT 同一 rank 的 local permutation
        rng2 = np.random.default_rng(43 + epoch * 100003)
        so = rng2.permutation(len(ns))
        for rank, si in enumerate(so):
            local = rng2.permutation(ns[int(si)])
            assert pc.window_order(epoch, rank).tolist() == local.tolist()

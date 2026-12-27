import numpy as np
import pytest

from beep_locator import analysis, dsp
from beep_locator.sim import Room, SimDevice


def make_room(seed=1, n=5, noise=0.002, reflection_gain=0.35):
    rng = np.random.default_rng(seed)
    pts = [(0.3, 0.4), (4.6, 0.6), (4.2, 3.7), (0.5, 3.3), (2.4, 2.0), (2.5, 0.2)][:n]
    devices = []
    for k, (x, y) in enumerate(pts):
        devices.append(
            SimDevice(
                x=x,
                y=y,
                sr=[48000.0, 44100.0][k % 2],
                ppm=float(rng.uniform(-40, 40)),
                t0=float(rng.uniform(-50, 50)),
                in_latency=float(rng.uniform(0.005, 0.08)),
                out_latency=float(rng.uniform(0.005, 0.12)),
                noise=noise,
            )
        )
    return Room(devices=devices, seed=seed, reflection_gain=reflection_gain)


def coarse(room, k, true_time, rng, err=0.08):
    """What the server's network clock sync would give: ~frame +- err seconds."""
    d = room.devices[k]
    return float(d.frame_at(true_time + rng.uniform(-err, err)))


def run_calibration(room, rng, ids, start=10.0, gap=1.0):
    emitters = []
    for j, dev in enumerate(room.devices):
        t_sched = start + j * gap
        play_frame = coarse(room, j, t_sched, rng, 0.0)
        room.play(j, play_frame, dsp.chirp_for_slot(dev.sr, j))
        expected = {ids[i]: coarse(room, i, t_sched, rng) for i in range(len(ids))}
        expected[ids[j]] = play_frame
        emitters.append({"device_id": ids[j], "slot": j, "expected": expected})
    recs = []
    for i, dev in enumerate(room.devices):
        f0 = int(dev.frame_at(start - 0.5))
        n = int((len(room.devices) * gap + 1.5) * dev.sr)
        recs.append(analysis.Recording(ids[i], dev.sr, f0, room.record(i, f0, n)))
    return analysis.analyse_calibration(recs, emitters)


def true_distances(room):
    P = np.array([[d.x, d.y] for d in room.devices])
    return np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)), P


def test_chirp_detection_exact():
    sr = 48000
    ch = dsp.make_chirp(sr)
    x = np.zeros(sr)
    x[12345 : 12345 + len(ch)] += ch
    det = dsp.detect_chirp(x, ch, sr=sr)
    assert abs(det.index - 12345) < 0.2


def test_two_way_ranging_cancels_latency_and_offsets():
    rng = np.random.default_rng(3)
    room = make_room(seed=3)
    ids = [f"d{i}" for i in range(len(room.devices))]
    res = run_calibration(room, rng, ids)
    D = np.array([[np.nan if v is None else v for v in row] for row in res["distances"]])
    T, _ = true_distances(room)
    iu = np.triu_indices(len(ids), 1)
    err = np.abs(D[iu] - T[iu])
    assert np.isfinite(D[iu]).all()
    # sub-3cm despite random latencies of up to 200ms round trip and +-40ppm clocks
    assert err.max() < 0.03, err


def test_layout_recovers_geometry():
    rng = np.random.default_rng(5)
    room = make_room(seed=5)
    ids = [f"d{i}" for i in range(len(room.devices))]
    res = run_calibration(room, rng, ids)
    lay = analysis.layout_from_distances(ids, res["distances"])
    _, P = true_distances(room)
    aligned, _ = dsp.procrustes_align(np.array(lay["positions"]), P)
    assert np.abs(aligned - P).max() < 0.05


def test_layout_rejects_one_bad_pair():
    _, P = true_distances(make_room(n=6))
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    D[1, 3] = D[3, 1] = D[1, 3] + 1.5
    lay = dsp.fit_layout(D)
    assert [1, 3] in lay.excluded_pairs
    aligned, _ = dsp.procrustes_align(lay.positions, P)
    assert np.abs(aligned - P).max() < 0.01


def test_tdoa_exact():
    P = np.array([[0, 0], [4, 0], [4, 3], [0, 3.0]])
    src = np.array([1.2, 2.1])
    t = np.sqrt(((P - src) ** 2).sum(1)) / dsp.SPEED_OF_SOUND + 5.0
    r = dsp.locate_tdoa(P, t)
    assert abs(r.x - src[0]) < 1e-3 and abs(r.y - src[1]) < 1e-3


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_end_to_end_beep_location(seed):
    rng = np.random.default_rng(seed)
    room = make_room(seed=seed)
    ids = [f"d{i}" for i in range(len(room.devices))]
    cal = run_calibration(room, rng, ids)
    lay = analysis.layout_from_distances(ids, cal["distances"])
    # mystery beep somewhere in the room, 30s later
    src = (float(rng.uniform(0.8, 4.0)), float(rng.uniform(0.8, 3.0)))
    t_beep = 40.0
    room.emit_at(src[0], src[1], t_beep, dsp.make_beep(48000, 3150), 48000, gain=0.5)
    # sync chirp from device 0 ~1.2s later
    e = 0
    t_sync = t_beep + 1.2
    play = coarse(room, e, t_sync, rng, 0.0)
    room.play(e, play, dsp.chirp_for_slot(room.devices[e].sr, 0))
    sync = {"device_id": ids[e], "slot": 0, "expected": {ids[i]: coarse(room, i, t_sync, rng) for i in range(len(ids))}}
    sync["expected"][ids[e]] = play
    beep_expected = {ids[i]: coarse(room, i, t_beep, rng) for i in range(len(ids))}
    recs = []
    for i, dev in enumerate(room.devices):
        f0 = int(dev.frame_at(t_beep - 0.8))
        n = int(2.8 * dev.sr)
        recs.append(analysis.Recording(ids[i], dev.sr, f0, room.record(i, f0, n)))
    res = analysis.analyse_beep(recs, lay["positions_by_id"], sync, beep_expected)
    assert "estimate" in res, res
    assert abs(res["freq"] - 3150) < 30
    # compare in the true coordinate frame
    _, P = true_distances(room)
    _, transform = dsp.procrustes_align(np.array(lay["positions"]), P)
    est = transform(np.array([[res["estimate"]["x"], res["estimate"]["y"]]]))[0]
    err = float(np.hypot(est[0] - src[0], est[1] - src[1]))
    assert err < 0.2, (err, est, src)


def _rough_case(seed, n=4, err=0.8):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-3, 3, size=(n, 2))
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    X0 = P + rng.uniform(-err, err, size=P.shape)
    return P, D, X0


@pytest.mark.parametrize("seed", range(8))
def test_refine_layout_from_rough_placement(seed):
    P, D, X0 = _rough_case(seed)
    lay = dsp.refine_layout(D, X0)
    assert np.abs(lay.fitted - D).max() < 0.02
    assert lay.excluded_pairs == []
    # the result stays in the user's own frame: no alignment step, and no
    # device ends up further from the truth than the rough placement was
    assert np.abs(lay.positions - P).max() < 0.8


def test_refine_layout_usually_identifies_an_echo():
    # Five devices, placed by hand to within 30cm, one distance 1.1m too long.
    # Which distance is wrong is only decidable from the rough placement, so
    # this is statistical rather than guaranteed.
    hits = 0
    for seed in range(40):
        P, D, X0 = _rough_case(seed, n=5, err=0.3)
        D[0, 2] = D[2, 0] = D[0, 2] + 1.1
        lay = dsp.refine_layout(D, X0)
        if lay.excluded_pairs == [[0, 2]]:
            hits += 1
            true = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
            assert np.abs(lay.fitted - true).max() < 0.05
    assert hits >= 32


def test_refine_layout_keeps_unranged_device_where_placed():
    P, D, X0 = _rough_case(3)
    D[3, :] = D[:, 3] = np.nan
    D[3, 3] = 0
    lay = dsp.refine_layout(D, X0)
    assert np.allclose(lay.positions[3], X0[3], atol=1e-6)
    assert np.abs(lay.fitted[:3, :3] - D[:3, :3]).max() < 0.02


def test_suggested_listener_adds_the_missing_direction():
    from beep_locator import mystery

    # three listeners bunched on one side of a source: the useful fourth
    # is on the far side of it, not next to the others
    P = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.6]])
    src = np.array([0.5, 3.0])
    pts = src + np.array([[0, 0], [0.2, 0], [-0.2, 0], [0, 0.2], [0, -0.2]])
    w = np.full(len(pts), 0.2)
    s = mystery.suggest_listener(P, pts, w, margin=5.0)
    assert s is not None and s["gain"] > 0.3
    assert s["y"] > src[1]


def test_source_belief_peaks_at_the_source():
    from beep_locator import mystery

    P = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]])
    src = np.array([1.0, 2.0])
    T = np.sqrt(((P - src) ** 2).sum(1)) / dsp.SPEED_OF_SOUND + 5.0
    pts, w = mystery.source_belief([(P, T)], P)
    assert abs(w.sum() - 1) < 1e-9
    assert np.hypot(*(pts[np.argmax(w)] - src)) < 0.25


def _ref_analytic_envelope_fft(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x
    X = np.fft.fft(x)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1
        h[1 : n // 2] = 2
    else:
        h[0] = 1
        h[1 : (n + 1) // 2] = 2
    return np.abs(np.fft.ifft(X * h))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 16, 17, 1024, 4097, 44100, 48000])
def test_analytic_envelope_matches_full_fft_reference(n):
    rng = np.random.default_rng(100 + n)
    # Include DC offset and Nyquist alternating energy so DC/Nyquist zeroing is exercised.
    x = rng.standard_normal(n) + 1.5
    if n >= 2:
        x += 0.75 * ((-1.0) ** np.arange(n))
    got = dsp.analytic_envelope(x)
    ref = _ref_analytic_envelope_fft(x)
    assert got.shape == ref.shape
    if n > 0:
        assert np.max(np.abs(got - ref)) < 1e-12


@pytest.mark.parametrize("n", [1024, 1025, 48000])
def test_analytic_envelope_exact_cosine_amplitude(n):
    t = np.arange(n, dtype=np.float64)
    amp = 3.25
    # Integer number of cycles ensures exact discrete analytic signal |z[t]| == amp.
    x = amp * np.cos(2.0 * np.pi * 37.0 * t / n + 0.42)
    env = dsp.analytic_envelope(x)
    assert np.max(np.abs(env - amp)) < 1e-12


def test_analytic_envelope_does_not_overflow_or_underflow_extremes():
    x_big = np.array([1e200, 0.0, -1e200, 0.0])
    env_big = dsp.analytic_envelope(x_big)
    assert np.all(np.isfinite(env_big))
    assert np.allclose(env_big, 1e200, rtol=1e-12)

    x_small = np.array([1e-200, 0.0, -1e-200, 0.0])
    env_small = dsp.analytic_envelope(x_small)
    assert np.allclose(env_small, 1e-200, rtol=1e-12, atol=0.0)


def test_correlate_valid_matches_numpy_and_cache_is_mutation_safe():
    dsp._TEMPLATE_RFFT_CACHE.clear()
    rng = np.random.default_rng(2026)
    x = rng.standard_normal(4096)
    template = rng.standard_normal(257).copy()

    # First call populates cache; second call hits cache.
    c1 = dsp.correlate_valid(x, template)
    c2 = dsp.correlate_valid(x, template)
    ref1 = np.correlate(x, template, mode="valid")
    assert np.max(np.abs(c1 - ref1)) < 1e-11
    assert np.array_equal(c1, c2)
    assert len(dsp._TEMPLATE_RFFT_CACHE) == 1

    # Cached spectrum must be read-only.
    cached_spec = next(iter(dsp._TEMPLATE_RFFT_CACHE.values()))
    assert not cached_spec.flags.writeable

    # Mutate template in place: must NOT return stale cached correlation.
    template[0] += 5.0
    template[-1] -= 3.0
    c3 = dsp.correlate_valid(x, template)
    ref3 = np.correlate(x, template, mode="valid")
    assert np.max(np.abs(c3 - ref3)) < 1e-11
    assert not np.allclose(c3, c1)

    # Edge case: len(x) < len(template) returns empty array.
    assert len(dsp.correlate_valid(template[:10], template)) == 0


def test_template_rfft_cache_bounds_and_large_bypass():
    dsp._TEMPLATE_RFFT_CACHE.clear()
    rng = np.random.default_rng(77)
    x = rng.standard_normal(256)
    for k in range(dsp._TEMPLATE_RFFT_MAX_ENTRIES + 8):
        t = np.full(32, float(k + 1), dtype=np.float64)
        dsp.correlate_valid(x, t)
    assert len(dsp._TEMPLATE_RFFT_CACHE) == dsp._TEMPLATE_RFFT_MAX_ENTRIES

    # Templates longer than _TEMPLATE_RFFT_MAX_LEN skip caching.
    dsp._TEMPLATE_RFFT_CACHE.clear()
    big_t = np.zeros(dsp._TEMPLATE_RFFT_MAX_LEN + 1, dtype=np.float64)
    big_t[0] = 1.0
    out = dsp.correlate_valid(big_t, big_t)
    assert len(out) == 1 and abs(out[0] - 1.0) < 1e-12
    assert len(dsp._TEMPLATE_RFFT_CACHE) == 0


def test_detect_chirp_prime_and_windowed_lengths():
    sr = 48000
    ch = dsp.make_chirp(sr)  # len = 3840
    # Full 2s recording gives prime valid-correlation length 96000 - 3840 + 1 = 92161.
    x = np.zeros(2 * sr)
    offset = 24000
    x[offset : offset + len(ch)] += ch
    assert len(x) - len(ch) + 1 == 92161

    det_full = dsp.detect_chirp(x, ch, sr=sr)
    assert det_full is not None
    assert abs(det_full.index - offset) < 0.1
    assert abs(det_full.strongest_index - offset) < 0.1

    # Even 1s calibration window [lo, hi) = [10000, 58000) -> L = 48000.
    det_win = dsp.detect_chirp(x, ch, lo=10000, hi=58000, sr=sr)
    assert det_win is not None
    assert abs(det_win.index - offset) < 0.1
    assert abs(det_win.index - det_full.index) < 1e-3

    # Also verify _analytic_correlate_valid handles empty / short inputs and
    # matches zero-padded analytic envelope on signals with DC & Nyquist energy.
    assert len(dsp._analytic_correlate_valid(x[:10], ch)) == 0
    rng = np.random.default_rng(909)
    sig = rng.standard_normal(512) + 2.0 + 1.0 * ((-1.0) ** np.arange(512))
    tpl = rng.standard_normal(65) + 1.5 + 0.5 * ((-1.0) ** np.arange(65))
    n_pad = dsp._next_pow2(len(sig) + len(tpl))
    full_corr = np.fft.irfft(np.fft.rfft(sig, n_pad) * np.conj(np.fft.rfft(tpl, n_pad)), n_pad)
    ref_env = _ref_analytic_envelope_fft(full_corr)[: len(sig) - len(tpl) + 1]
    got_env = dsp._analytic_correlate_valid(sig, tpl)
    assert np.max(np.abs(got_env - ref_env)) < 1e-11


@pytest.mark.parametrize("n_extra", [0, 1])
def test_detect_onset_matches_bandpass_envelope_baseline(n_extra):
    sr = 48000.0
    rng = np.random.default_rng(314 + n_extra)
    beep = dsp.make_beep(sr, freq=3150.0)
    x = rng.normal(0.0, 0.002, int(2 * sr) + n_extra)
    offset = 36000
    x[offset : offset + len(beep)] += 0.5 * beep

    # Direct parity check of _bandpass_envelope vs analytic_envelope(bandpass(...))
    # for both even (n_extra=0) and odd (n_extra=1) lengths, including full passband
    # [0, sr/2] so DC, Nyquist, and top odd-length bins are all exercised.
    x_dc = x + 0.5 + 0.25 * ((-1.0) ** np.arange(len(x)))
    got_env = dsp._bandpass_envelope(x_dc, sr, 2400.0, 3900.0)
    ref_env = _ref_analytic_envelope_fft(dsp.bandpass(x_dc, sr, 2400.0, 3900.0))
    assert np.max(np.abs(got_env - ref_env)) < 1e-12
    x_small = rng.standard_normal(64 + n_extra) + 1.5 + 0.75 * ((-1.0) ** np.arange(64 + n_extra))
    got_full = dsp._bandpass_envelope(x_small, sr, 0.0, sr / 2.0)
    ref_full = _ref_analytic_envelope_fft(dsp.bandpass(x_small, sr, 0.0, sr / 2.0))
    assert np.max(np.abs(got_full - ref_full)) < 1e-12
    assert len(dsp._bandpass_envelope(np.zeros(0), sr, 2400.0, 3900.0)) == 0

    on_tonal = dsp.detect_onset(
        x, sr, f_center=3150.0, bandwidth=1500.0, smooth=0.001, above_floor_db=10.0
    )
    assert on_tonal is not None
    assert abs(on_tonal.index - offset) < 100  # within ~2ms of burst start
    assert on_tonal.freq == 3150.0

    on_broad = dsp.detect_onset(x, sr, f_center=None)
    assert on_broad is not None
    assert abs(on_broad.index - offset) < 150
    assert on_broad.freq is None


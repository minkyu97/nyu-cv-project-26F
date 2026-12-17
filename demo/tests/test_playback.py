"""The footage of a timeline (playback.py) on tiny synthetic videos: cutting, the box of every frame, H.264 encoding,
joining without a second encoding, the clip cache and its workers, and the mapping of video time to sightings, in
Python and in player.js (run with Node when it is installed)."""
import json
import os
import re
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np
import pytest
from conftest import make_index

import playback as pb
from vehicle_search import dataset

FPS = 10.0
SMALL = pb.Settings(width=96, height=54, crf=20)  # an output frame of the tests (16:9)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def level(f):
    """Grey level of frame f (1-based) of the synthetic videos: each frame is uniform, 8 levels apart."""
    return 8 * f


def write_video(path, frames, size=(96, 54)):
    """An MJPG AVI whose frame f (1-based) is uniform at level(f)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    for f in range(1, frames + 1):
        w.write(np.full((size[1], size[0], 3), level(f), np.uint8))
    w.release()
    return str(path)


def clip(path, first, last, size=(96, 54), boxes=None, sid="S05_c010_000001", time0=0.0):
    if boxes is None:
        boxes = [(f, 10, 8, 30, 20) for f in range(first, last + 1)]
    return pb.Clip(sid, "S05", "c010", str(path), first, last, FPS, time0 + (first - 1) / FPS, size[0], size[1],
                   np.asarray(boxes, np.float64))


def probe(path):
    """(codec, profile, pixel format, width x height, frame rate, duration in s) from the stream line of ffmpeg -i."""
    err = subprocess.run([pb.ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Video: (\w+) \((\w+)\).*?, (\w+)(?:\([^)]*\))?, (\d+x\d+).*?, ([\d.]+) fps", err)
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return (*m.groups(), int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]))


def decoded(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, img = cap.read()
        if not ok:
            return out
        out.append(img)


def atoms(path):
    """Top-level atoms of an MP4 in file order."""
    out, data = [], open(path, "rb").read()
    i = 0
    while i + 8 <= len(data):
        size = int.from_bytes(data[i:i + 4], "big")
        out.append(data[i + 4:i + 8].decode())
        i += size if size >= 8 else len(data)
    return out


@pytest.fixture
def video(tmp_path):
    return write_video(tmp_path / "v.avi", 30)


def test_read_frames_cuts_the_frame_range(video):
    """The frames first..last, in order, with the frame numbers of OpenCV (the numbers of the index's boxes)."""
    got = [(f, img.copy()) for f, img in pb.read_frames(video, 5, 9, FPS, (48, 27))]  # the image buffer is reused
    assert [f for f, _ in got] == [5, 6, 7, 8, 9] and got[0][1].shape == (27, 48, 3)
    assert all(abs(float(img.mean()) - level(f)) < 3 for f, img in got)
    cap = cv2.VideoCapture(video)  # the same frame as OpenCV's frame 12
    cap.set(cv2.CAP_PROP_POS_FRAMES, 11)
    ref = cv2.resize(cap.read()[1], (96, 54))
    (_, img), = pb.read_frames(video, 12, 12, FPS, (96, 54))
    assert np.abs(img.astype(int) - ref).mean() < 1.5
    assert [f for f, _ in pb.read_frames(video, 1, 2, FPS, (48, 27))] == [1, 2]  # from the first frame
    with pytest.raises(RuntimeError, match="stopped before frame 31"):
        list(pb.read_frames(video, 28, 35, FPS, (48, 27)))
    with pytest.raises(FileNotFoundError):
        pb.source_size(video + ".missing")
    assert pb.source_size(video) == (96, 54)


def test_track_interpolates_the_frames_without_a_box():
    boxes = [(10, 0, 0, 10, 10), (14, 40, 8, 20, 30), (12, 20, 4, 15, 20)]  # frame 11 and 13 missing, rows unordered
    t = pb.track(boxes, 10, 14)
    assert t.shape == (5, 4)
    assert t[0].tolist() == [0, 0, 10, 10] and t[2].tolist() == [20, 4, 15, 20] and t[4].tolist() == [40, 8, 20, 30]
    assert t[1].tolist() == [10, 2, 12.5, 15] and t[3].tolist() == [30, 6, 17.5, 25]


def test_placement_letterboxes_other_aspect_ratios():
    s = pb.Settings()
    assert pb.placement(1920, 1080, s) == (0.5, 0, 0, 960, 540)
    assert pb.placement(2560, 1920, s) == (0.28125, 120, 0, 720, 540)  # 4:3: bars left and right


def test_draw_box():
    img = np.zeros((40, 60, 3), np.uint8)
    pb.draw_box(img, (10, 10, 20, 10), (1, 2, 3), 2)
    assert img[10, 20].tolist() == [1, 2, 3] and img[20, 30].tolist() == [1, 2, 3]  # top and right edges
    assert img[15, 20].tolist() == [0, 0, 0] and img[5, 5].tolist() == [0, 0, 0]  # inside and outside


def test_encode_writes_h264_mp4_with_the_moov_atom_first(tmp_path):
    frames = [np.full((54, 96, 3), 10 * i, np.uint8) for i in range(12)]
    out = tmp_path / "c.mp4"
    seen = []
    assert pb.encode(iter(frames), str(out), FPS, SMALL, progress=seen.append) == 12
    assert seen == list(range(1, 13)) and not os.path.exists(f"{out}.part")
    codec, profile, pix, size, rate, dur = probe(out)
    assert (codec, profile, pix, size, float(rate)) == ("h264", "High", "yuv420p", "96x54", 10.0) and dur == pytest.approx(1.2)
    assert atoms(out).index("moov") < atoms(out).index("mdat")  # faststart: playable while it loads
    assert len(decoded(out)) == 12


def test_encode_leaves_no_file_on_failure_or_stop(tmp_path):
    out = tmp_path / "c.mp4"
    with pytest.raises(ValueError, match="frames must be 54 x 96"):
        pb.encode(iter([np.zeros((10, 10, 3), np.uint8)]), str(out), FPS, SMALL)
    stop = threading.Event()

    def frames():
        for i in range(10):
            if i == 3:
                stop.set()
            yield np.zeros((54, 96, 3), np.uint8)

    with pytest.raises(pb.Stopped):
        pb.encode(frames(), str(out), FPS, SMALL, stop=stop)
    assert os.listdir(tmp_path) == []


def test_make_clip_draws_the_box_and_keeps_the_bars_black(tmp_path):
    """A 4:3 source in a 16:9 clip: the box in the mark colour on every frame, the bars black even when the box touches
    the border of the source."""
    src = write_video(tmp_path / "v43.avi", 20, size=(192, 144))
    s = pb.Settings(width=256, height=144, crf=18)  # the source fills 192 x 144 at x 32..224
    boxes = [(f, 100, 40, 92, 60) for f in range(3, 11)]  # right edge on the right border of the source
    out = tmp_path / "c.mp4"
    assert pb.make_clip(clip(src, 3, 10, (192, 144), boxes), str(out), s) == 8
    frames = decoded(out)
    assert len(frames) == 8
    for img in frames:
        assert img[:, :28].max() < 30 and img[:, 230:].max() < 30  # bars (some ringing of the encoder allowed)
        b, g, r = img[40, 160].astype(int)  # top edge of the box
        assert r > 170 and 60 < g < 170 and b < 90  # orange (249, 115, 22)
    assert abs(float(frames[0][80:100, 60:90].mean()) - level(3)) < 4  # the frame itself, outside the box


def test_a_failed_encoding_ends_the_decoder(tmp_path, video, monkeypatch):
    """When the encoder fails, the ffmpeg that decodes the source is stopped too, and no file is left."""
    spawned = []

    def spawn(cmd, **kw):
        p = real(cmd, **kw)
        spawned.append(p)
        return p

    real = pb._spawn
    monkeypatch.setattr(pb, "_spawn", spawn)
    out = tmp_path / "c.mp4"
    with pytest.raises(RuntimeError, match="ffmpeg failed to encode") as failure:
        pb.make_clip(clip(video, 1, 30), str(out), pb.Settings(width=96, height=54, preset="no-such-preset"))
    # decoder and encoder ended while the exception (and its traceback) is still kept, as by the future of a failed job
    assert failure.value.__traceback__ is not None
    assert len(spawned) == 2 and all(p.poll() is not None for p in spawned)
    assert not os.path.exists(out) and not os.path.exists(f"{out}.part")


def test_join_copies_the_clips_without_encoding_again(tmp_path, video):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    pb.make_clip(clip(video, 2, 8), str(a), SMALL)
    pb.make_clip(clip(video, 15, 27), str(b), SMALL)
    out = pb.join([str(a), str(b)], str(tmp_path / "j.mp4"))
    codec, _, pix, size, _, dur = probe(out)
    assert (codec, pix, size) == ("h264", "yuv420p", "96x54") and dur == pytest.approx((7 + 13) / FPS, abs=1 / FPS)
    joined, parts = decoded(out), decoded(a) + decoded(b)
    assert len(joined) == 20 and all(np.array_equal(x, y) for x, y in zip(joined, parts))  # the same pictures, bit for bit
    assert atoms(out).index("moov") < atoms(out).index("mdat")
    assert sorted(os.listdir(tmp_path)) == ["a.mp4", "b.mp4", "j.mp4", "v.avi"]  # no list file or partial file left
    with pytest.raises(ValueError):
        pb.join([], str(tmp_path / "x.mp4"))


def test_clip_table_and_locate():
    clips = [clip("x", 11, 20, time0=100.0), clip("y", 1, 5, sid="S05_c011_000001", time0=50.0),
             clip("z", 31, 33, sid="S05_c012_000001", time0=200.0)]
    t = pb.clip_table(clips)
    assert [c["start"] for c in t] == [0.0, 1.0, 1.5] and [c["frames"] for c in t] == [10, 5, 3]
    assert [c["time"] for c in t] == [101.0, 50.0, 203.0] and [c["sid"] for c in t][1] == "S05_c011_000001"
    assert pb.locate(t, 0.0) == (0, 0, 101.0)
    assert pb.locate(t, 0.95) == (0, 9, pytest.approx(101.9))
    assert pb.locate(t, 1.0) == (1, 0, 50.0)  # the first frame of the next clip
    assert pb.locate(t, 0.9999) == (1, 0, 50.0)  # within a millisecond of it
    assert pb.locate(t, 1.27) == (1, 2, pytest.approx(50.2))
    assert pb.locate(t, 9.0) == (2, 2, pytest.approx(203.2))  # beyond the end: the last frame


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_player_js_maps_time_as_python_does():
    """vsLocate of player.js gives the same sighting, frame and synchronized time as playback.locate; vsClock formats
    as render.fmt_time; vsResume goes on in the same sighting, or at the next row of the previous video when the
    sighting on screen was removed."""
    from render import fmt_time
    src = open(os.path.join(HERE, "player.js")).read()
    funcs = "\n".join(re.search(rf"^const {n} = .*?^}};$", src, re.S | re.M)[0] for n in ("vsLocate", "vsClock", "vsResume"))
    clips = [clip("x", 11, 20, time0=100.0), clip("y", 1, 5, sid="S05_c011_000001", time0=150.0),
             clip("z", 31, 33, sid="S05_c012_000001", time0=200.0)]
    table = pb.clip_table(clips)
    times = [0.0, 0.05, 0.95, 0.9995, 1.0, 1.27, 1.49, 1.5, 1.79, 5.0]
    secs = [0, 0.04, 0.05, 59.95, 387.5, 3599.96, 36000.0, 4.25]
    # vsResume: the old video's rows x, y, g, h, z, u (g and h start at the same time; the rows put g first although its
    # sighting id is larger, as for an earlier end); the new video lacks g and u
    rows = {n: clip("v", f, f + 3, sid=sid, time0=t) for n, f, sid, t in (
        ("x", 1, "S05_c010_000001", 100.0), ("y", 11, "S05_c011_000001", 140.0), ("g", 21, "S05_c011_000009", 158.0),
        ("h", 31, "S05_c012_000005", 157.0), ("z", 41, "S05_c013_000001", 196.0), ("u", 51, "S05_c014_000001", 295.0))}
    old_t = pb.clip_table([rows[n] for n in "xyghzu"])
    new_t = pb.clip_table([rows[n] for n in "xyhz"])
    at = {"sid": rows["y"].sighting_id, "offset": 0.25}  # still there: the same offset in it
    gone = {"sid": rows["g"].sighting_id, "offset": 0.1}  # removed: h, the next row, not z
    last = {"sid": rows["u"].sighting_id, "offset": 0.0}  # removed, the last row: nothing follows
    js = (f"{funcs}\nconst table = {json.dumps(table)};\nconst old = {json.dumps(old_t)}, now = {json.dumps(new_t)};\n"
          f"console.log(JSON.stringify([{json.dumps(times)}.map((t) => vsLocate(table, t)), {json.dumps(secs)}.map(vsClock),"
          f"[{json.dumps(at)}, {json.dumps(gone)}, {json.dumps(last)}].map((a) => vsResume(now, a, old))]));")
    out = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)
    for t, r in zip(times, out[0]):
        k, f, sync = pb.locate(table, t)
        assert (r["k"], r["f"]) == (k, f) and r["time"] == pytest.approx(sync)
    assert out[1] == [fmt_time(x) for x in secs]
    assert out[2] == [pytest.approx(0.4 + 0.25), 0.8, None]  # y starts at 0.4 s, h at 0.8 s in the new video


def test_clip_of_a_sighting_of_the_index(tmp_path, idx):
    c = pb.clip_of(idx, 2, str(tmp_path))
    s = idx.sightings[2]
    assert (c.sighting_id, c.camera, c.first, c.last, c.frames, c.fps) == (s["sighting_id"], "c011", s["first_frame"],
                                                                           s["last_frame"], 12, 10.0)
    assert c.source == dataset.video_path(str(tmp_path), "S05", "c011") and c.time == pytest.approx(s["start_time"])
    assert c.boxes.shape == (12, 5) and c.duration == pytest.approx(1.2) and (c.width, c.height) == (1920, 1080)


def test_index_identity_follows_the_files(tmp_path):
    a = make_index(tmp_path / "a")
    b = make_index(tmp_path / "b")
    assert pb.index_identity(a.path) == pb.index_identity(b.path)
    z = np.load(os.path.join(b.path, "boxes.npz"))
    np.savez(os.path.join(b.path, "boxes.npz"), rows=z["rows"] + 1, offsets=z["offsets"])
    assert pb.index_identity(a.path) != pb.index_identity(b.path)


def wait_done(jobs, timeout=60):
    t = time.time()
    while not all(j.future.done() for j in jobs):
        assert time.time() - t < timeout
        time.sleep(0.02)


def test_maker_keeps_each_clip_once(tmp_path, video):
    """A clip is made once per sighting and settings; playing again needs nothing; a changed timeline only needs its new
    clips, and its video is joined from the kept ones."""
    d = tmp_path / "cache"
    d.mkdir()
    m = pb.Maker(str(d), "idx", SMALL, workers=2)
    a, b, c = clip(video, 1, 6, sid="A"), clip(video, 8, 12, sid="B"), clip(video, 20, 25, sid="C")
    jobs = m.request([a, b])
    assert len(jobs) == 2
    wait_done(jobs)
    m.release(jobs)
    assert m.made == 2 and [m.state(x) for x in (a, b)] == [("ready", 6), ("ready", 5)] and m.state(c) == ("none", 0)
    p = m.video([a, b])
    assert m.video([a, b]) == p == m.joined([a, b]) and m.joins == 1 and len(decoded(p)) == 11
    assert m.request([a, b]) == [] and m.made == 2  # kept: nothing to make
    jobs = m.request([a, c])  # a sighting removed and one added: only the new clip
    assert [j.clip.sighting_id for j in jobs] == ["C"]
    wait_done(jobs)
    m.release(jobs)
    assert m.made == 3 and m.joined([a, c]) is None and len(decoded(m.video([a, c]))) == 12
    other = pb.Maker(str(d), "idx", pb.Settings(width=96, height=54, crf=30), workers=1)  # other settings: other keys
    assert other.key(a) != m.key(a) and len(other.request([a])) == 1
    assert pb.Maker(str(d), "other index", SMALL).key(a) != m.key(a)
    with pytest.raises(ValueError, match="not made yet: B"):
        pb.Maker(str(tmp_path), "x", SMALL).video([b])
    other.close()
    m.close()


def test_maker_runs_bounded_workers_and_cancels_queued_clips(tmp_path, video):
    gate, running, peak = threading.Event(), [], []

    def make(c, path, settings, stop, progress):
        running.append(c.sighting_id)
        peak.append(len(running))
        progress(1)
        gate.wait(10)
        open(path, "wb").close()
        running.remove(c.sighting_id)

    m = pb.Maker(str(tmp_path), "idx", SMALL, workers=2, make=make)
    cs = [clip(video, i, i + 1, sid=f"S{i}") for i in range(1, 5)]
    jobs = m.request(cs)
    t = time.time()
    while len(running) < 2 and time.time() - t < 5:
        time.sleep(0.01)
    assert [m.state(c)[0] for c in cs] == ["preparing", "preparing", "waiting", "waiting"] and m.state(cs[0]) == ("preparing", 1)
    second = m.request(cs[3:])  # another session waits for the last clip too
    m.release(jobs)  # the first session stops: its queued clip nobody else waits for is cancelled
    assert [m.state(c)[0] for c in cs] == ["preparing", "preparing", "none", "waiting"]
    gate.set()
    wait_done(jobs[:2] + second)
    assert [m.state(c)[0] for c in cs] == ["ready", "ready", "none", "ready"] and max(peak) == 2
    m.close()


def test_maker_reports_a_failed_clip_and_tries_again(tmp_path):
    m = pb.Maker(str(tmp_path), "idx", SMALL, workers=1)
    c = clip(tmp_path / "missing.avi", 1, 3)
    jobs = m.request([c])
    wait_done(jobs)
    assert m.state(c)[0] == "failed" and "video not found" in m.error(c) and "--dataset" in m.error(c)
    again = m.request([c])  # a new request tries again
    assert again[0] is not jobs[0]
    wait_done(again)
    m.close()


def test_close_stops_the_encoding(tmp_path, video):
    """At shutdown a clip being encoded is stopped and leaves no file; the maker takes no more work."""
    def slow(c, path, settings, stop, progress):
        def frames():
            for _ in range(500):
                time.sleep(0.01)
                yield np.zeros((54, 96, 3), np.uint8)
        return pb.encode(frames(), path, FPS, settings, stop, progress)

    d = tmp_path / "cache"
    d.mkdir()
    m = pb.Maker(str(d), "idx", SMALL, workers=1, make=slow)
    c = clip(video, 1, 20)
    jobs = m.request([c])
    t = time.time()
    while m.state(c)[1] < 3 and time.time() - t < 5:  # a few frames encoded
        time.sleep(0.01)
    m.close()
    wait_done(jobs, timeout=5)
    assert isinstance(jobs[0].future.exception(), pb.Stopped) and os.listdir(d) == []
    with pytest.raises(RuntimeError):
        m.request([clip(video, 1, 5)])

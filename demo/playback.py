"""Footage of a timeline for playback in the browser, without Gradio and without a model.

The first time a timeline is played, the frames of each sighting (its frame range: as long as the vehicle is in view)
are cut from the video of its camera, scaled into the output frame, the tracked box is drawn on them, and they are
encoded as one H.264 MP4 per sighting (a clip). The clips are joined in the order of the timeline into one video,
with the streams copied (no second encoding). Clips and joined videos are kept in one directory, keyed by the identity
of the index, the sighting and the encoding settings, so that playing again starts at once and a changed timeline only
needs its new clips.

  Settings                                   output size, quality and box; tag() is part of every key
  index_identity(path)                       digest of the files of an index that the clips depend on
  clip_of(index, row, dataset_root)          the Clip of a sighting: video file, frame range, boxes, frame rate, times
  read_frames(path, first, last)             BGR frames first..last (1-based) of a video, decoded in order
  track(boxes, first, last)                  the box of every frame of a sighting; frames without one interpolated
  placement(width, height, settings)         scale and offset of a source frame in the output frame
  draw_box(image, box, color, thickness)
  encode(frames, path, fps, settings)        H.264 MP4 (yuv420p, faststart) through the ffmpeg of imageio-ffmpeg
  make_clip(clip, path, settings)            the steps above for one sighting
  join(paths, path)                          clips -> one MP4, streams copied
  clip_table(clips)                          where each sighting is in the joined video (for the browser)
  Maker                                      the kept clips and a bounded pool of workers shared by all sessions
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction

import cv2
import numpy as np

from vehicle_search import config, dataset

MARK = (249, 115, 22)  # RGB of --vs-mark (tokens.css), the colour of the vehicle box in light and dark mode
NICE = 10  # niceness of the encoding threads and of ffmpeg (POSIX): searches keep the CPU first


@dataclass(frozen=True)
class Settings:
    """Encoding of the clips. 960 x 540 at CRF 26 (x264 preset veryfast) for 1920 x 1080 sources at 10 fps: sharp at the
    size of the player, a few hundred kB per sighting (demo/README.md, Section 5)."""
    width: int = 960               # output frame (px); a source of another aspect ratio is letterboxed
    height: int = 540
    crf: int = 26                  # x264 constant rate factor: lower is better and larger
    preset: str = "veryfast"       # x264 speed preset
    keyframe_seconds: float = 2.0  # at most this far apart, for seeking within a sighting
    box_color: tuple = MARK        # RGB of the drawn box
    box_width: int = 2             # line width of the box in the output frame (px)
    threads: int = 2               # x264 threads per clip

    def tag(self):
        """The settings as text, part of the key of every clip and video."""
        c = "".join(f"{v:02x}" for v in self.box_color)
        return (f"{self.width}x{self.height}-crf{self.crf}-{self.preset}-k{self.keyframe_seconds:g}-box{c}w{self.box_width}"
                f"-t{self.threads}")


@dataclass(frozen=True)
class Clip:
    """One sighting's footage: its frame range in the video of its camera, with the box of every frame."""
    sighting_id: str
    scenario: str
    camera: str
    source: str                    # video file of the camera
    first: int                     # 1-based frame range of the sighting
    last: int
    fps: float
    time: float                    # synchronized time of the first frame (s)
    width: int                     # frame size of the source (px)
    height: int
    boxes: np.ndarray = field(compare=False, hash=False, repr=False)  # rows (frame, x, y, w, h) of the tracklet

    @property
    def frames(self):
        return self.last - self.first + 1

    @property
    def duration(self):
        """Length of the clip (s): one frame interval per frame."""
        return self.frames / self.fps


def index_identity(path):
    """Digest of the files of an index that its clips depend on (manifest, sightings, boxes): a rebuilt index gets new
    keys."""
    h = hashlib.sha256()
    for name in ("manifest.json", "sightings.json", "boxes.npz"):
        with open(os.path.join(path, name), "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:16]


def clip_of(index, row, dataset_root=None):
    """The Clip of sighting `row` of an index. dataset_root: the CityFlowV2 root (default: the repository's dataset/)."""
    s = index.sightings[row]
    cam = next(c for c in index.manifest["cameras"] if (c["scenario"], c["camera"]) == (s["scenario"], s["camera"]))
    root = dataset_root or config.project_path(config.DEFAULTS["paths"]["dataset"])
    first, fps = int(s["first_frame"]), float(cam["fps"])
    return Clip(s["sighting_id"], s["scenario"], s["camera"], dataset.video_path(root, s["scenario"], s["camera"]), first,
                int(s["last_frame"]), fps, dataset.sync_time(first, fps, cam["time_offset"]), int(cam["width"]),
                int(cam["height"]), np.asarray(index.boxes(row))[:, :5].astype(np.float64))


def source_size(path):
    """(width, height) of the frames of a video; FileNotFoundError if it cannot be opened."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"video not found at {path}; set the dataset root to the CityFlowV2 root "
                                "(AICity22_Track1_MTMC_Tracking)")
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def _read_exact(stream, buf):
    view, n = memoryview(buf), 0
    while n < len(view):
        k = stream.readinto(view[n:])
        if not k:
            return False
        n += k
    return True


def read_frames(path, first, last, fps, size):
    """Frames first..last (1-based, inclusive) of a video, decoded and scaled to size = (w, h) by ffmpeg (area
    interpolation) -> iterator of (frame number, BGR image [h, w, 3]); the image is a buffer reused for every frame.
    The frame numbers are those of OpenCV and of the index: the decoding starts half a frame before frame `first`
    (an exact seek, from the preceding keyframe). Raises if the video ends early."""
    w, h = size
    with tempfile.TemporaryFile() as err:
        p = _spawn([ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1",
                    "-ss", f"{max(0.0, (first - 1.5) / fps):.6f}", "-i", path, "-frames:v", str(last - first + 1),
                    "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
                   stdout=subprocess.PIPE, stderr=err)
        img = np.empty((h, w, 3), np.uint8)
        try:
            for f in range(first, last + 1):
                if not _read_exact(p.stdout, img):
                    p.wait()
                    if p.returncode:
                        raise _fail(p, err, f"decode {path}")
                    raise RuntimeError(f"decoding of {path} stopped before frame {f}")
                yield f, img
        finally:
            p.kill()
            p.wait()
            p.stdout.close()


def track(boxes, first, last):
    """The box (x, y, w, h) of every frame first..last -> float array [last - first + 1, 4]. boxes: rows (frame, x, y, w,
    h) of the tracklet; a frame without a box (the tracker lost the vehicle for a moment) gets the box interpolated
    linearly between its neighbours."""
    b = np.asarray(boxes, np.float64)
    order = np.argsort(b[:, 0], kind="stable")
    b = b[order]
    f = np.arange(first, last + 1, dtype=np.float64)
    return np.stack([np.interp(f, b[:, 0], b[:, i]) for i in range(1, 5)], axis=1)


def placement(width, height, settings):
    """Where a width x height source frame lands in the output frame -> (scale, x0, y0, w, h): scaled to fit, centred
    (letterboxed when the aspect ratios differ)."""
    s = min(settings.width / width, settings.height / height)
    w, h = min(settings.width, round(width * s)), min(settings.height, round(height * s))
    return s, (settings.width - w) // 2, (settings.height - h) // 2, w, h


def draw_box(image, box, color, thickness=2):
    """Draw a box (x, y, w, h, in pixels of `image`) in place; color in the channel order of the image."""
    x, y, w, h = box
    cv2.rectangle(image, (round(x), round(y)), (round(x + w), round(y + h)), tuple(int(c) for c in color), thickness)
    return image


def ffmpeg():
    """The ffmpeg binary of imageio-ffmpeg (built with libx264)."""
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _rate(fps):
    return str(Fraction(fps).limit_denominator(1001))


def _spawn(cmd, **kw):
    """ffmpeg at a lower priority than the server, so that searches keep the CPU first."""
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    p = subprocess.Popen(cmd, **kw)
    if hasattr(os, "setpriority"):
        try:
            os.setpriority(os.PRIO_PROCESS, p.pid, NICE)
        except OSError:
            pass
    return p


class Stopped(Exception):
    """The encoding was stopped (the server is shutting down)."""


def _fail(p, err, what):
    err.seek(0)
    msg = err.read().decode(errors="replace").strip().splitlines()
    return RuntimeError(f"ffmpeg failed to {what} (exit code {p.returncode}): {msg[-1] if msg else 'no message'}")


def encode(frames, path, fps, settings, stop=None, progress=None):
    """Encode BGR frames of settings.width x settings.height as H.264 MP4 (High profile, yuv420p, moov atom first) at
    `fps` -> number of frames. The file appears complete or not at all (written under another name, then renamed).
    stop: threading.Event that aborts the encoding (Stopped); progress(n): called with the number of frames written."""
    gop = max(1, round(settings.keyframe_seconds * fps))
    tmp = f"{path}.part"
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{settings.width}x{settings.height}", "-framerate", _rate(fps), "-i", "pipe:0", "-an",
           "-c:v", "libx264", "-preset", settings.preset, "-crf", str(settings.crf), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-g", str(gop), "-bf", "0", "-threads", str(settings.threads),
           "-movflags", "+faststart", "-f", "mp4", tmp]
    n = 0
    with tempfile.TemporaryFile() as err:
        p = _spawn(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
        try:
            for img in frames:
                if stop is not None and stop.is_set():
                    raise Stopped(path)
                if img.shape != (settings.height, settings.width, 3) or img.dtype != np.uint8:
                    raise ValueError(f"frames must be {settings.height} x {settings.width} x 3 uint8, got {img.shape} {img.dtype}")
                try:
                    p.stdin.write(np.ascontiguousarray(img).data)
                except BrokenPipeError:
                    p.wait()
                    raise _fail(p, err, "encode") from None
                n += 1
                if progress is not None:
                    progress(n)
            p.stdin.close()
            if p.wait() != 0:
                raise _fail(p, err, "encode")
            if n == 0:
                raise ValueError("no frames to encode")
            os.replace(tmp, path)
        except BaseException:
            p.kill()
            p.wait()
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
    return n


def make_clip(clip, path, settings, stop=None, progress=None):
    """Cut the footage of a sighting from its video, draw its box on every frame and encode it as a clip at `path`
    -> number of frames."""
    size = source_size(clip.source)
    if size != (clip.width, clip.height):
        raise ValueError(f"{clip.source} has frames of {size[0]} x {size[1]} px, the index was built from {clip.width} x "
                         f"{clip.height} px; wrong dataset root?")
    scale, x0, y0, w, h = placement(clip.width, clip.height, settings)
    boxes = track(clip.boxes, clip.first, clip.last)
    color = tuple(reversed(settings.box_color))  # BGR
    canvas = np.zeros((settings.height, settings.width, 3), np.uint8)

    source = read_frames(clip.source, clip.first, clip.last, clip.fps, (w, h))

    def frames():
        for i, (_, img) in enumerate(source):
            draw_box(img, boxes[i] * scale, color, settings.box_width)  # on the scaled image: never on the bars
            canvas[y0:y0 + h, x0:x0 + w] = img
            yield canvas

    try:
        return encode(frames(), path, clip.fps, settings, stop, progress)
    finally:
        source.close()  # the decoding ffmpeg ends also when the encoding failed or was stopped


def join(paths, path):
    """Join clips of the same encoding settings into one MP4 at `path`, in order, with the streams copied (the clips
    are not encoded again); moov atom first. The file appears complete or not at all."""
    if not paths:
        raise ValueError("no clips to join")
    tmp, listing = f"{path}.part", f"{path}.txt"
    with open(listing, "w") as f:
        for p in paths:
            f.write("file '" + os.path.abspath(p).replace("'", "'\\''") + "'\n")
    try:
        with tempfile.TemporaryFile() as err:
            p = _spawn([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing,
                        "-c", "copy", "-movflags", "+faststart", "-f", "mp4", tmp], stdout=subprocess.DEVNULL, stderr=err)
            if p.wait() != 0:
                raise _fail(p, err, "join the clips")
        os.replace(tmp, path)
    finally:
        for x in (tmp, listing):
            if os.path.exists(x):
                os.remove(x)
    return path


def clip_table(clips):
    """Where each sighting is in the video of the clips joined in this order -> [dict(sid, scenario, camera, start,
    frames, fps, time)]: start is the time (s) of its first frame in the video, time the synchronized time of that frame.
    The frame on screen at video time t >= start of clip k (the last such clip) is frame floor((t - start) * fps) of it,
    at the synchronized time time + that frame / fps (player.js)."""
    out, t = [], Fraction(0)
    for c in clips:
        out.append(dict(sid=c.sighting_id, scenario=c.scenario, camera=c.camera, start=round(float(t), 6), frames=c.frames,
                        fps=c.fps, time=round(c.time, 6)))
        t += Fraction(c.frames) / Fraction(c.fps).limit_denominator(1001)
    return out


def locate(table, t):
    """The sighting on screen at time t (s) of a joined video -> (index in the table, frame of the clip from 0, its
    synchronized time). The same mapping as vsLocate in player.js."""
    k = 0
    for i, c in enumerate(table):
        if c["start"] <= t + 1e-3:
            k = i
    c = table[k]
    f = min(c["frames"] - 1, max(0, int((t - c["start"]) * c["fps"] + 1e-3)))
    return k, f, c["time"] + f / c["fps"]


@dataclass(eq=False)
class Job:
    """One clip being made (or waiting for a worker)."""
    clip: Clip
    path: str
    future: object = None
    done: int = 0                  # frames encoded so far
    waiters: int = 0               # preparations that wait for it


class Maker:
    """Clips and joined videos of one index, kept in `directory` (the server's temporary directory) for the life of the
    server, and a pool of `workers` threads shared by all sessions that make the missing clips, in parallel across
    sightings.

      request(clips) -> [Job]      the jobs of the clips that are not kept yet (made in the background)
      release(jobs)                a preparation no longer waits for them: queued jobs nobody waits for are cancelled
      state(clip) -> (status, frames done)   "ready", "preparing", "waiting", "failed" or "none"
      error(clip)                  why the clip could not be made, or None
      video(clips) -> path         the joined video of kept clips (joined once, then kept)
      joined(clips) -> path        the joined video if it is kept, else None
      close()                      stop all work (at shutdown)
    """

    def __init__(self, directory, index_id, settings=Settings(), workers=2, make=make_clip):
        self.dir, self.index_id, self.settings, self.make = directory, index_id, settings, make
        os.makedirs(directory, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip", initializer=self._lower_priority)
        self.lock, self.join_lock, self.stop = threading.Lock(), threading.Lock(), threading.Event()
        self.jobs = {}                 # key -> Job, while queued, running or failed
        self.made, self.joins = 0, 0   # clips encoded and videos joined by this maker

    @staticmethod
    def _lower_priority():
        # Linux: the niceness of a thread (and of the ffmpeg it starts); elsewhere ffmpeg alone is lowered (_spawn)
        if sys.platform.startswith("linux"):
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), NICE)
            except OSError:
                pass

    def key(self, clip):
        k = json.dumps([self.index_id, clip.sighting_id, clip.source, clip.first, clip.last, self.settings.tag()])
        return hashlib.sha256(k.encode()).hexdigest()[:20]

    def path(self, clip):
        return os.path.join(self.dir, f"clip-{self.key(clip)}.mp4")

    def ready(self, clip):
        return os.path.isfile(self.path(clip))

    def _run(self, job):
        self.make(job.clip, job.path, self.settings, self.stop, lambda n: setattr(job, "done", n))
        with self.lock:
            self.made += 1
            if self.jobs.get(self.key(job.clip)) is job:
                del self.jobs[self.key(job.clip)]

    def request(self, clips):
        """Jobs of the clips that are not kept yet, submitted when new (or after a failure); each counts one waiter more
        until release()."""
        out = []
        with self.lock:
            for c in clips:
                if self.ready(c):
                    continue
                k = self.key(c)
                job = self.jobs.get(k)
                if job is None or job.future.cancelled() or (job.future.done() and job.future.exception() is not None):
                    job = self.jobs[k] = Job(c, self.path(c))
                    job.future = self.pool.submit(self._run, job)
                job.waiters += 1
                out.append(job)
        return out

    def release(self, jobs):
        """The caller no longer waits for these jobs. A job nobody waits for is cancelled if it has not started; a clip
        that is being encoded is finished and kept."""
        with self.lock:
            for job in jobs:
                job.waiters -= 1
                if job.waiters <= 0 and job.future.cancel() and self.jobs.get(self.key(job.clip)) is job:
                    del self.jobs[self.key(job.clip)]

    def state(self, clip):
        """(status, frames done) of a clip: "ready" (kept), "preparing", "waiting" (queued), "failed" or "none"."""
        if self.ready(clip):
            return "ready", clip.frames
        job = self.jobs.get(self.key(clip))
        if job is None or job.future.cancelled():
            return "none", 0
        if job.future.done():
            return ("failed", job.done) if job.future.exception() is not None else ("ready", clip.frames)
        return ("preparing" if job.future.running() else "waiting"), job.done

    def error(self, clip):
        job = self.jobs.get(self.key(clip))
        e = job.future.exception() if job is not None and job.future.done() and not job.future.cancelled() else None
        if e is None:
            return None
        return f"{e} (option --dataset of the demo)" if isinstance(e, FileNotFoundError) else str(e)

    def video_key(self, clips):
        return hashlib.sha256(" ".join(self.key(c) for c in clips).encode()).hexdigest()[:20]

    def joined(self, clips):
        p = os.path.join(self.dir, f"timeline-{self.video_key(clips)}.mp4")
        return p if os.path.isfile(p) else None

    def video(self, clips):
        """The joined video of the clips (all kept), made once and then kept -> path."""
        missing = [c.sighting_id for c in clips if not self.ready(c)]
        if missing:
            raise ValueError(f"clips not made yet: {', '.join(missing)}")
        p = os.path.join(self.dir, f"timeline-{self.video_key(clips)}.mp4")
        with self.join_lock:
            if not os.path.isfile(p):
                join([self.path(c) for c in clips], p)
                self.joins += 1
        return p

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)

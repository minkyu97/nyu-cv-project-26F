// Playback of the timeline in the browser: the body of js_on_load of the Timeline tab, after the click handler of app.py
// (the same scope: element, watch). .vs-player[data-clips] carries the clip table of its video (playback.clip_table):
// for each sighting in the order of the rows, its start in the video (s), frames, frame rate and the synchronized time
// of its first frame. Every animation frame, the time of the video is mapped to the sighting on screen and the
// synchronized time of its frame, and the label on the frame, the position, the progress bar, "Now playing", the
// outlined block, the tinted row and the playhead follow it. No request goes to the server; seeking, pausing and rate
// changes need no handling of their own, since the time is read again every frame.

// sighting on screen at time t of the video: index k in the table, frame f of its clip (from 0), its synchronized time
const vsLocate = (clips, t) => {
  let k = 0;
  for (let i = 1; i < clips.length; i++) if (clips[i].start <= t + 1e-3) k = i;
  const c = clips[k];
  const f = Math.min(c.frames - 1, Math.max(0, Math.floor((t - c.start) * c.fps + 1e-3)));
  return {k, f, time: c.time + f / c.fps};
};
// synchronized time as hh:mm:ss.s (fmt_time of render.py, which rounds halves to even like Python)
const vsClock = (x) => {
  const f = Math.floor(x * 10), d = x * 10 - f, p = (v, n) => String(v).padStart(n, '0');
  const t = d > 0.5 || (d === 0.5 && f % 2 === 1) ? f + 1 : f;
  return `${p(Math.floor(t / 36000), 2)}:${p(Math.floor(t / 600) % 60, 2)}:${p(((t % 600) / 10).toFixed(1), 4)}`;
};
// time in a new video (clips) at which to go on from position `at` of the previous one (old, in the order of the rows
// as they were): the same sighting at the same offset; if it left the timeline (removed), the start of the first
// sighting after it in the previous order that is still there; null if none follows
const vsResume = (clips, at, old) => {
  const same = clips.find((c) => c.sid === at.sid);
  if (same) return same.start + Math.min(at.offset, (same.frames - 1) / same.fps);
  for (const o of old.slice(old.findIndex((c) => c.sid === at.sid) + 1)) {
    const next = clips.find((c) => c.sid === o.sid);
    if (next) return next.start;
  }
  return null;
};

// video: the element played; key: its video; at: the position on screen, kept while a changed timeline is prepared;
// pending: a new video has not reached that position yet (until then `at` is kept); loads: counts the videos adopted
const pl = {video: null, key: null, clips: [], want: false, rate: 1, at: null, shown: null, raf: 0, pending: false, loads: 0};
const vsSet = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };

const vsAdopt = () => {
  if (!element.querySelector('.vs-player-card')) {  // not played (any more): start afresh next time
    Object.assign(pl, {video: null, key: null, clips: [], want: false, rate: 1, at: null, shown: null, pending: false});
    return;
  }
  const p = element.querySelector('.vs-player[data-clips]');
  const v = p && p.querySelector('video.vs-video');
  if (!v) return;  // being prepared: keep the position
  const clips = JSON.parse(p.dataset.clips);
  if (v !== pl.video || v.dataset.key !== pl.key) {  // a new video, or the element was rebuilt
    const resume = pl.at ? vsResume(clips, pl.at, pl.clips) : 0, load = ++pl.loads;
    if (pl.key === null) pl.want = true;  // the first video since Play timeline starts by itself
    if (resume === null) pl.want = false;  // the sighting removed was the last one: stop at the end
    Object.assign(pl, {video: v, key: v.dataset.key, clips, shown: null, pending: true});
    v.onended = () => { pl.want = false; };
    v.onerror = () => { if (load === pl.loads) pl.pending = false; };
    const go = () => {
      if (load !== pl.loads) return;  // a newer video was adopted meanwhile
      pl.pending = false;
      v.defaultPlaybackRate = v.playbackRate = pl.rate;
      const last = clips[clips.length - 1];
      const t = resume === null ? last.start + (last.frames - 1) / last.fps : resume;
      if (Math.abs(v.currentTime - t) > 1e-3) v.currentTime = t;  // no seek at the start of a new video
      if (pl.want) v.play().catch(() => { pl.want = false; });
    };
    if (v.readyState >= 1) go(); else v.addEventListener('loadedmetadata', go, {once: true});
  }
  pl.clips = clips;
};

const vsUpdate = (force) => {
  const v = pl.video, p = element.querySelector('.vs-player[data-clips]');
  if (!v || !p || !v.isConnected || !pl.clips.length || pl.pending) return;
  const at = vsLocate(pl.clips, v.currentTime), c = pl.clips[at.k], n = pl.clips.length;
  pl.at = {sid: c.sid, offset: Math.max(0, v.currentTime - c.start)};
  const shown = `${at.k}:${at.f}:${v.paused}`;
  if (!force && shown === pl.shown) return;  // nothing to write
  pl.shown = shown;
  const q = (s) => p.querySelector(s), last = (c.frames - 1) / c.fps;
  vsSet(q('.vs-screen-camera'), `Camera ${c.camera}`);
  vsSet(q('.vs-screen-time'), vsClock(at.time));
  vsSet(q('.vs-player-pos'), `Sighting ${at.k + 1} of ${n}`);
  vsSet(q('.vs-player-time'), `${(at.f / c.fps).toFixed(1)} s / ${last.toFixed(1)} s`);
  q('.vs-progress-fill').style.width = `${c.frames > 1 ? 100 * at.f / (c.frames - 1) : 100}%`;
  p.classList.toggle('is-paused', v.paused);
  q('[data-player=prev]').disabled = at.k === 0;
  q('[data-player=next]').disabled = at.k === n - 1;
  const speed = q('.vs-speed');
  if (speed && Number(speed.value) !== pl.rate) speed.value = String(pl.rate);
  element.querySelectorAll('.vs-now').forEach((e) => e.classList.toggle('is-current', Number(e.dataset.now) === at.k));
  element.querySelectorAll('.vs-block[data-sid], .vs-row[data-sid]').forEach((e) => e.classList.toggle('is-playing', e.dataset.sid === c.sid));
  element.querySelectorAll('.vs-chart').forEach((ch) => {
    const h = ch.querySelector('.vs-playhead');
    if (!h) return;
    const [a, b] = ch.dataset.axis.split(':').map(Number), on = ch.dataset.scenario === c.scenario;
    h.hidden = !on;
    if (on) {
      h.style.setProperty('--vs-at', String(Math.min(1, Math.max(0, (at.time - a) / (b - a)))));
      vsSet(h.firstElementChild, vsClock(at.time));
    }
  });
};

const vsLoop = () => {
  pl.raf = 0;
  vsUpdate(false);
  if (pl.video && pl.video.isConnected) pl.raf = requestAnimationFrame(vsLoop);
};
const vsJump = (k) => {
  pl.video.currentTime = pl.clips[k].start;
  if (pl.want && pl.video.paused) pl.video.play().catch(() => {});
};

// the controls of the player; a block or a row jumps to its sighting instead of opening it (capture: before the click
// handler of app.py, which would send the click to the server)
element.addEventListener('click', (e) => {
  const v = pl.video;
  if (!v || !v.isConnected) return;
  const b = e.target.closest('[data-player]');
  const target = e.target.closest('.vs-block[data-sid]') ||
    (!e.target.closest('[data-action]:not([data-action=open])') && e.target.closest('.vs-row[data-sid]'));
  if (b) {
    e.stopPropagation();
    if (b.disabled) return;
    const at = vsLocate(pl.clips, v.currentTime), c = pl.clips[at.k], act = b.dataset.player;
    if (act === 'toggle') {
      pl.want = v.paused || v.ended;
      if (pl.want) v.play().catch(() => { pl.want = false; }); else v.pause();
    } else if (act === 'prev' || act === 'next') {
      vsJump(Math.min(pl.clips.length - 1, Math.max(0, at.k + (act === 'next' ? 1 : -1))));
    } else if (act === 'seek') {
      const r = b.getBoundingClientRect(), x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
      v.currentTime = c.start + Math.round(x * (c.frames - 1)) / c.fps;
    }
  } else if (target) {
    const k = pl.clips.findIndex((c) => c.sid === target.dataset.sid);
    if (k < 0) return;
    e.stopPropagation();
    vsJump(k);
  } else return;
  vsUpdate(true);
}, true);
element.addEventListener('change', (e) => {
  if (!e.target.matches('.vs-speed') || !pl.video) return;
  pl.rate = Number(e.target.value);
  pl.video.defaultPlaybackRate = pl.video.playbackRate = pl.rate;
});
watch('value', () => {
  vsAdopt();
  vsUpdate(true);
  if (pl.video && !pl.raf) pl.raf = requestAnimationFrame(vsLoop);
});

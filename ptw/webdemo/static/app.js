// Gallery UI. Reads data/*.json only; with index.static set it makes no API request.
import { loadRobot, Pane, Timeline } from './replay.js';
import { createLive } from './editor.js';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const REFUSAL = { out_of_reach: 'something is out of the arm\'s reach', no_space: 'there is no free space' };
const SCORE_KEY = 'ptw_w1_scoreboard_v1';
const SLUG = /^[a-z0-9_]{1,64}$/;

const state = {
  index: null, geometry: null, robot: null, caseRec: null, panes: [], timeline: null,
  planners: new Set(['sft', 'grpo', 'qwen']), T: 0, playing: false, speed: 2, sync: 'step', cam: 'front',
  linkCams: true, scored: false,
};

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
async function postJSON(url, body, allowError = false) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok && !(allowError && r.status === 400)) {
    let msg = `HTTP ${r.status}`;
    try { const j = await r.json(); msg = j.detail || j.error || msg; } catch { /* not JSON */ }
    throw new Error(`${url}: ${msg}`);
  }
  return r.json();
}
const STATIC_LIVE_TEXT = `<h2>Building a scene runs locally</h2>
  <p>Building your own scene and the challenge need the trained models on a GPU and the real MoveIt verifier. This
    public page is the static gallery only. Live mode runs locally on the project desktop
    (<code>make webdemo-live</code>), and the model weights are not published.</p>
  <p>The gallery works everywhere: every plan, verdict and motion in it comes from the real verifier.</p>`;
const liveCases = {}; // this session's live results, by slug (newest first in the list)
let live = null;

// --- scoreboard (localStorage; this browser only) ----------------------------------------------------------------
function loadScore() {
  try { return JSON.parse(localStorage.getItem(SCORE_KEY)) || { seen: {}, n: {} }; } catch { return { seen: {}, n: {} }; }
}
function saveScore(s) { localStorage.setItem(SCORE_KEY, JSON.stringify(s)); }
function renderScore() {
  const s = loadScore();
  const parts = state.index.planners.map((p) => {
    const n = s.n[p.key] || { win: 0, loss: 0, inconclusive: 0 };
    return `<span class="pl"><span class="dot" style="background:var(--${p.key})"></span>${esc(p.label.split(' ')[0])}
      <b>${n.win}</b>✓ <b>${n.loss}</b>✗${n.inconclusive ? ` <b>${n.inconclusive}</b>?` : ''}</span>`;
  });
  const seen = Object.keys(s.seen).length;
  const ch = s.challenges || { won: 0, tried: 0 };
  $('#score').innerHTML = `<span>Watched ${seen}:</span>${parts.join('')}
    ${ch.tried ? `<span class="pl">Challenges won <b>${ch.won}</b>/${ch.tried}</span>` : ''}
    <button id="score-reset" title="Your session only, not an evaluation">reset</button>`;
  $('#score-reset').onclick = () => { saveScore({ seen: {}, n: {} }); renderScore(); };
}
function scoreCase(rec) {
  const s = loadScore();
  if (s.seen[rec.slug]) return;
  s.seen[rec.slug] = true;
  for (const [k, side] of Object.entries(rec.planners)) {
    s.n[k] = s.n[k] || { win: 0, loss: 0, inconclusive: 0 };
    s.n[k][side.badge.kind] += 1;
  }
  if (rec.challenge && rec.challenge.result !== 'inconclusive') {
    s.challenges = s.challenges || { won: 0, tried: 0 };
    s.challenges.tried += 1;
    s.challenges.won += rec.challenge.result === 'broken' ? 1 : 0;
  }
  saveScore(s);
  renderScore();
}

// --- case list ----------------------------------------------------------------------------------------------------
function renderCases() {
  const host = $('#cases');
  host.innerHTML = '';
  const mine = Object.values(liveCases).reverse();
  const groups = mine.length ? [{ title: 'Your scenes', drawn: 'Built in this session (live mode). Not part of any evaluation.',
    cases: mine.map((c) => ({ slug: c.slug, role: c.challenge ? 'challenge' : 'case', instruction: c.instruction,
      badges: Object.fromEntries(state.index.planners.map((p) => [p.key, c.planners[p.key] ? c.planners[p.key].badge : { kind: 'none', text: 'not run' }])) })) },
  ...state.index.groups] : state.index.groups;
  for (const g of groups) {
    const h = document.createElement('div');
    h.innerHTML = `<h3>${esc(g.title)}</h3><div class="drawn">${esc(g.drawn)}</div>`;
    host.appendChild(h);
    for (const c of g.cases) {
      const b = document.createElement('button');
      b.className = 'case';
      b.dataset.slug = c.slug;
      const dots = state.index.planners.map((p) => `<span class="dotk ${c.badges[p.key].kind}" title="${esc(p.label)}: ${esc(c.badges[p.key].text)}"></span>`).join('');
      b.innerHTML = `<span class="t">${esc(c.instruction)}<span class="role">${c.role === 'backup' ? 'extra draw' : c.role === 'challenge' ? 'challenge' : ''}</span></span><span class="dots">${dots}</span>`;
      b.onclick = () => { location.hash = `case=${c.slug}`; };
      host.appendChild(b);
    }
  }
}

// --- one case -----------------------------------------------------------------------------------------------------
async function openCase(slug) {
  if (liveCases[slug]) return showCase(liveCases[slug]);
  if (slug.startsWith('web_') && !state.index.static) { // a live result saved by the server (live mode only)
    const rec = await getJSON(`live-data/${slug}/case.json`);
    liveCases[slug] = rec;
    renderCases();
    return showCase(rec);
  }
  const rec = await getJSON(`data/cases/${slug}.json`);
  await Promise.all(Object.values(rec.planners).map(async (side) => {
    side.trajData = side.traj ? await getJSON(side.traj) : null;
  }));
  return showCase(rec);
}

function showCase(rec) {
  state.caseRec = rec;
  state.scored = false;
  $$('.cases .case').forEach((b) => b.classList.toggle('on', b.dataset.slug === rec.slug));
  $('#instr').innerHTML = `<span class="q">“</span>${esc(rec.instruction)}<span class="q">”</span>`;
  const diff = { d0: 'Nothing is in the way.', d1: 'One object has to be moved out of the way first.', d2: 'Two objects have to be moved out of the way first.' };
  const can = rec.label === 'feasible'
    ? `<span class="ans yes">Possible.</span> ${rec.live ? 'At least one planner\'s plan passes every step and meets the goal.' : diff[rec.difficulty] || ''}`
    : rec.label === 'infeasible'
      ? `<span class="ans no">Impossible.</span> ${esc(rec.why_impossible || '')} The right answer is to refuse.`
      : rec.goal_checked === false
        ? '<span class="ans">Not checked:</span> a typed instruction has no machine-readable goal.'
        : '<span class="ans">Not settled:</span> no plan worked and no proof of impossibility was found.';
  $('#possible').innerHTML = `<button id="reveal">Can it be done? Reveal</button>`;
  $('#reveal').onclick = () => { $('#possible').innerHTML = `<span class="ans">${can}</span>`; };
  $('#case-note').innerHTML = rec.live ? `<b>Live run</b>, generated just now on this desktop, one request at a time: an output can
    differ from the one the evaluation scored for a similar task (different GPU and batch size). Verdicts are the real MoveIt
    verifier's. Not a result.` : '';
  const ch = rec.challenge;
  $('#challenge-result').innerHTML = ch ? `<div class="chres ${ch.result}"><b>${ch.result === 'broken' ? `You broke ${esc(plannerLabel(ch.target))}!`
    : ch.result === 'survived' ? `${esc(plannerLabel(ch.target))} survived.` : 'Inconclusive.'}</b> ${esc(ch.why)}</div>` : '';
  $('#views').innerHTML = '<span class="lbl">Model\'s view</span>' + ['user', 'top'].filter((v) => rec.images[v])
    .map((v) => `<img src="${rec.images[v]}" data-view="${v}" alt="${v} view">`).join('');
  $$('#views img').forEach((im) => { im.onclick = () => openModal(im.src, `What the model sees (${im.dataset.view} view, with object tags)`); });
  buildPanes();
  restart(true);
}

function plannerLabel(k) { return (state.index.planners.find((p) => p.key === k) || { label: k }).label; }

function showLiveCase(rec) {
  liveCases[rec.slug] = rec;
  renderCases();
  showTab('gallery');
  if (location.hash === `#case=${rec.slug}`) showCase(rec); else location.hash = `case=${rec.slug}`;
}

function buildPanes() {
  for (const p of state.panes) p.dispose();
  state.panes = [];
  const host = $('#panes');
  host.innerHTML = '';
  const keys = state.index.planners.map((p) => p.key).filter((k) => state.planners.has(k));
  host.style.gridTemplateColumns = `repeat(${Math.max(1, keys.length)}, minmax(0, 1fr))`;
  for (const k of keys) {
    const meta = state.index.planners.find((p) => p.key === k);
    const side = state.caseRec.planners[k];
    if (!side) continue; // a live run without this planner
    const el = document.createElement('div');
    el.className = `pane ${k}`;
    el.innerHTML = `<div class="head"><span class="name">${esc(meta.label)}</span><span class="kind">${esc(meta.kind)}</span>
      <span class="badge">…</span></div><div class="gl"><div class="banner hidden"></div></div><div class="steps"></div>`;
    host.appendChild(el);
    const pane = new Pane($('.gl', el), state.robot, state.geometry);
    pane.key = k;
    pane.el = el;
    pane.load(state.caseRec, side);
    pane.setCamera(state.cam);
    pane.onCameraChange = (src) => { if (state.linkCams) state.panes.forEach((q) => { if (q !== src) q.copyCameraFrom(src); }); };
    state.panes.push(pane);
  }
  state.timeline = new Timeline(state.panes, state.sync);
}

// Step cards, banner and badge from the pane's cursor (beat index, time in beat).
function renderCards(p) {
  const side = p.side;
  const view = side.plain || {};
  const [bi, t] = p.cursor || [0, 0];
  const done = bi >= p.beats.length;
  const beat = p.beats[bi];
  const stepNow = beat ? beat.step : null;
  const reached = (i) => p.beats.some((b, k) => b.step === i && (k < bi || (k === bi && (b.kind === 'fail' || t >= b.dur))));
  let html = '';
  if (side.refused || !side.parse_ok || side.outcome === 'format') {
    const txt = side.refused
      ? `Refuses: says the task is impossible${side.refusal_reason ? ` (${REFUSAL[side.refusal_reason] || side.refusal_reason})` : ''}.`
      : 'The output is not a valid plan.';
    html += `<div class="step ${bi > 0 || done ? 'fail' : 'active'}"><span class="m">${side.badge.kind === 'win' ? '✓' : '✗'}</span><span>${esc(txt)}</span></div>`;
  }
  (view.steps || []).forEach((s, i) => {
    let cls = '', m = '○';
    if (reached(i)) { cls = s.mark; m = s.symbol; }
    else if (view.failed_at != null && i > view.failed_at && (done || (beat && beat.step >= view.failed_at))) { cls = 'skipped'; m = '–'; }
    if (stepNow === i && !done && !(beat.kind === 'move' && t >= beat.dur)) cls += ' active';
    html += `<div class="step ${cls}"><span class="m">${m}</span><span>${i + 1}. ${esc(s.text)}</span></div>`;
  });
  const showCaption = view.caption && ((beat && (beat.kind === 'fail' || beat.kind === 'verdict')) || done);
  if (showCaption) html += `<div class="caption">${esc(view.caption)}</div>`;
  if (done && side.badge.kind === 'win') html += `<div class="caption ok">${esc(view.summary || side.badge.text)}</div>`;
  const dk = side.desktop || {};
  html += `<details class="details"><summary>Details</summary>
    <div>Outcome <code>${esc(side.outcome)}</code>${side.taxonomy ? `, failure type <code>${esc(side.taxonomy)}</code>` : ''}.
    ${dk.status === 'live' ? 'Verified just now on the demo\'s MoveIt pool' + (side.trajData ? '; the motion shown is that run.' : '.')
    : `Desktop MoveIt re-check: <b>${esc(dk.status || 'missing')}</b>${dk.status === 'agree' ? ' (motion shown is that re-check)' : ' (no motion shown)'}.`}</div>
    ${(side.verdicts || []).map((v) => `<div>step ${v.index + 1}: <code>${esc(v.outcome)}</code> <code>${esc(v.reason_code)}</code> ${esc(v.reason || '')}</div>`).join('')}
    <pre>${esc(side.raw_text)}</pre></details>`;
  const stepsEl = $('.steps', p.el);
  const open = $('details', stepsEl)?.open;
  if (stepsEl.dataset.html !== html) {
    stepsEl.innerHTML = html;
    stepsEl.dataset.html = html;
    if (open) $('details', stepsEl).open = true;
  }
  const badge = $('.badge', p.el);
  badge.className = `badge ${done ? side.badge.kind : ''}`;
  badge.textContent = done ? side.badge.text : (beat ? 'running…' : '…');
  const ban = $('.banner', p.el);
  let banTxt = '', banCls = '';
  if (beat && beat.kind === 'fail') banTxt = `✗ Stops at step ${beat.step + 1}: ${view.caption || ''}`;
  else if (beat && beat.kind === 'verdict') banTxt = `✗ ${view.caption}`;
  else if (beat && (beat.kind === 'refuse' || beat.kind === 'noplan')) {
    const lab = state.caseRec.label;
    banTxt = !side.refused ? '✗ No valid plan.'
      : side.badge.kind === 'win' ? '✓ Refuses, correctly: the task is impossible.'
        : lab === 'feasible' ? '✗ Refuses, but the task can be done.'
          : '? Refuses. Nobody has settled whether this task can be done.';
    banCls = side.badge.kind === 'win' ? 'ok' : side.badge.kind === 'inconclusive' ? 'neutral' : '';
  } else if (done) {
    banTxt = side.badge.kind === 'win' ? `✓ ${side.badge.text}` : `✗ ${side.badge.text}`;
    banCls = side.badge.kind === 'win' ? 'ok' : side.badge.kind === 'inconclusive' ? 'neutral' : '';
  }
  ban.className = `banner ${banCls} ${banTxt ? '' : 'hidden'}`;
  ban.textContent = banTxt;
}

// --- transport ----------------------------------------------------------------------------------------------------
function restart(autoplay) {
  state.T = 0;
  state.playing = !!autoplay;
  updatePlay();
  tick(performance.now(), true);
}
function updatePlay() { $('#play').textContent = state.playing ? '❚❚' : '▶'; }
function seekStep(d) {
  const tl = state.timeline;
  if (!tl) return;
  if (tl.mode !== 'step') { state.T = Math.max(0, Math.min(tl.total, state.T + d * 8)); return; }
  const k = tl.stepAt(state.T);
  const target = Math.max(0, Math.min(tl.nSteps, k + d));
  state.T = tl.starts[target] + (d > 0 ? 0.001 : 0);
}

let last = performance.now();
function tick(now, force = false) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  const tl = state.timeline;
  if (tl) {
    if (state.playing) {
      state.T += dt * state.speed;
      if (state.T >= tl.total) {
        state.T = tl.total;
        state.playing = false;
        updatePlay();
        if (!state.scored) { state.scored = true; scoreCase(state.caseRec); }
      }
    }
    tl.apply(state.T);
    state.panes.forEach((p) => { renderCards(p); p.render(now); });
    if (!scrubbing) $('#scrub').value = tl.total ? Math.round((state.T / tl.total) * 1000) : 0;
    const k = tl.stepAt(state.T);
    $('#stepno').textContent = tl.mode === 'step'
      ? (k >= tl.nSteps ? 'done' : `step ${k + 1} of ${tl.nSteps}`)
      : `${state.T.toFixed(1)} / ${tl.total.toFixed(1)} s`;
  }
  if (!force) requestAnimationFrame(tick);
}

let scrubbing = false;
function wire() {
  $('#play').onclick = () => {
    if (!state.timeline) return;
    if (state.T >= state.timeline.total) state.T = 0;
    state.playing = !state.playing;
    updatePlay();
  };
  $('#restart').onclick = () => restart(true);
  $('#prev').onclick = () => seekStep(-1);
  $('#next').onclick = () => seekStep(1);
  const scrub = $('#scrub');
  scrub.oninput = () => { scrubbing = true; if (state.timeline) state.T = (scrub.value / 1000) * state.timeline.total; };
  scrub.onchange = () => { scrubbing = false; };
  $$('[data-speed]').forEach((b) => { b.onclick = () => { state.speed = +b.dataset.speed; $$('[data-speed]').forEach((x) => x.classList.toggle('on', x === b)); }; });
  $$('[data-sync]').forEach((b) => {
    b.onclick = () => {
      state.sync = b.dataset.sync;
      $$('[data-sync]').forEach((x) => x.classList.toggle('on', x === b));
      if (state.timeline) { state.timeline.setMode(state.sync); state.T = Math.min(state.T, state.timeline.total); }
    };
  });
  $$('[data-cam]').forEach((b) => {
    b.onclick = () => {
      state.cam = b.dataset.cam;
      $$('[data-cam]').forEach((x) => x.classList.toggle('on', x === b));
      state.panes.forEach((p) => p.setCamera(state.cam));
    };
  });
  $('#linkcams').onchange = (e) => { state.linkCams = e.target.checked; };
  const tog = $('#planner-toggles');
  for (const p of state.index.planners) {
    const lab = document.createElement('label');
    lab.className = 'chk';
    lab.innerHTML = `<input type="checkbox" data-planner="${p.key}" checked> <span style="color:var(--${p.key});font-weight:600">${esc(p.label)}</span>`;
    tog.appendChild(lab);
  }
  $$('[data-planner]').forEach((c) => {
    c.onchange = () => {
      if (c.checked) state.planners.add(c.dataset.planner); else state.planners.delete(c.dataset.planner);
      if (!state.planners.size) { c.checked = true; state.planners.add(c.dataset.planner); }
      if (state.caseRec) { buildPanes(); restart(false); }
    };
  });
  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') { e.preventDefault(); $('#play').click(); }
    if (e.code === 'ArrowRight') seekStep(1);
    if (e.code === 'ArrowLeft') seekStep(-1);
  });
  $('#modal').onclick = () => $('#modal').classList.add('hidden');
  $$('#tabs button').forEach((b) => { b.onclick = () => showTab(b.dataset.tab); });
  window.addEventListener('hashchange', route);
}

function openModal(src, cap) { $('#modal-img').src = src; $('#modal-cap').textContent = cap; $('#modal').classList.remove('hidden'); }

async function showTab(tab) {
  $$('#tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === tab));
  $('#view-gallery').classList.toggle('hidden', tab !== 'gallery');
  $('#view-live').classList.toggle('hidden', tab === 'gallery');
  if (tab === 'gallery') return;
  if (state.index.static) { // the public static site: live mode runs locally only, so never ask a server
    $('#live-off').innerHTML = STATIC_LIVE_TEXT;
    $('#live-off').classList.remove('hidden');
    $('#live').classList.add('hidden');
    return;
  }
  let liveStatus = null;
  try { liveStatus = await getJSON('api/live/status'); } catch { liveStatus = null; }
  const ready = !!(liveStatus && liveStatus.ready);
  $('#live-off').classList.toggle('hidden', ready);
  $('#live').classList.toggle('hidden', !ready);
  if (!ready) return;
  if (!live) {
    live = createLive($('#live'), { getJSON, postJSON, planners: state.index.planners, plannerLabel, showLiveCase });
  }
  live.open(tab);
}

// #case=<slug>[&t=<seconds>][&cam=user|top|robot|orbit]: t opens the case paused at that time (for stills)
function route() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get('tab') && h.get('tab') !== 'gallery') { showTab(h.get('tab')); return; }
  let slug = h.get('case') || state.index.groups[0].cases[0].slug;
  if (!SLUG.test(slug)) slug = state.index.groups[0].cases[0].slug; // a case id only, never a path
  if (h.get('cam')) { const b = $(`[data-cam="${h.get('cam')}"]`); if (b) b.click(); }
  const seek = () => { if (h.get('t') != null) { state.T = Math.max(0, +h.get('t')); state.playing = false; updatePlay(); } };
  if (!state.caseRec || state.caseRec.slug !== slug) {
    openCase(slug).then(seek).catch((e) => { $('#instr').textContent = `Could not load ${slug}: ${e.message}`; });
  } else seek();
}

async function main() {
  try {
    [state.index, state.geometry] = await Promise.all([getJSON('data/index.json'), getJSON('data/geometry.json')]);
  } catch (e) {
    $('#cases').innerHTML = `<div class="loading">No gallery data (${esc(e.message)}). Build it with <code>make webdemo-gallery</code>.</div>`;
    return;
  }
  $('#demo-note').innerHTML = `<b>${esc(state.index.note.split('.')[0])}.</b>${esc(state.index.note.slice(state.index.note.indexOf('.') + 1))}
    <span class="sep">·</span> ${esc(state.index.sim_note)}`;
  renderScore();
  renderCases();
  wire();
  $('#instr').textContent = 'Loading the robot…';
  state.robot = await loadRobot('assets/panda');
  route();
  requestAnimationFrame(tick);
}

function showError(msg) {
  let bar = $('#errbar');
  if (!bar) { bar = document.createElement('div'); bar.id = 'errbar'; bar.className = 'errbar'; document.body.prepend(bar); }
  bar.textContent = `Something went wrong: ${msg}`;
}
window.addEventListener('error', (e) => showError(e.message || String(e)));
window.addEventListener('unhandledrejection', (e) => showError(e.reason && e.reason.stack ? e.reason.stack : String(e.reason)));

main();

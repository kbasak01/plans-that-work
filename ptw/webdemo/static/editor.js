// Live-mode scene editor and goal builder (local server only; not used by the static site).
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const CSS_COLORS = {
  red: '#db1414', green: '#149e2e', blue: '#1a47eb', yellow: '#fadb14', orange: '#ff7a00', purple: '#8c26bf',
  white: '#f7f7f7', black: '#101010',
};
const FIXTURE_FILL = { tray: '#8a5a33', laptop: '#94a0b3' };
const SUPPORTS = new Set(['block', 'box', 'plate', 'tray', 'bowl']); // what an object can be dropped onto
const REL = [
  ['on', 'on top of'], ['in', 'inside'], ['nested', 'nested in (bowls)'], ['at', 'at region'],
  ['left_of', 'left of'], ['right_of', 'right of'], ['in_front_of', 'in front of'], ['behind', 'behind'],
];
const REGIONS = [['left', 'the left side'], ['center', 'the middle'], ['right', 'the right side'], ['user_edge', 'the near edge']];
const S = 520; // px per metre in the editor
const X0 = -0.66, Y1 = 0.97; // view: x in [-0.66, 0.66], y in [-0.05, 0.97] (robot at the top)
const SCENE_KEY = 'ptw_w1_live_scene_v1';
// The verifier's role table (ptw/core/roles.py), only to offer sensible targets; the server checks it again.
const ON_RECEIVERS = { block: ['block'], plate: ['block', 'cup', 'bowl'] };
const TRAY_ITEMS = ['block', 'cup', 'bowl', 'plate'];
const BOWL_ORDER = { small: 0, medium: 1, large: 2 };
function fits(pred, obj, tgt) {
  if (!obj) return true;
  if (pred === 'on') return (ON_RECEIVERS[tgt.category] || []).includes(obj.category);
  if (pred === 'in' || pred === 'nested') {
    if (tgt.category === 'tray') return pred === 'in' && TRAY_ITEMS.includes(obj.category);
    return tgt.category === 'bowl' && obj.category === 'bowl' && BOWL_ORDER[obj.size] < BOWL_ORDER[tgt.size];
  }
  return true;
}

const toPx = (x, y) => [(x - X0) * S, (Y1 - y) * S];
const toM = (px, py) => [px / S + X0, Y1 - py / S];

export function createLive(host, api) {
  const st = {
    cat: null, scene: loadScene(), sel: null, problems: [], valid: false, normalized: null, goalRows: [],
    useGoal: true, typed: '', instr: '', instrErr: '', planners: new Set(['sft', 'grpo', 'qwen']), mode: 'build',
    target: 'grpo', running: false, status: null,
  };

  function loadScene() {
    try { return JSON.parse(localStorage.getItem(SCENE_KEY)) || { objects: [], fixtures: [] }; } catch { return { objects: [], fixtures: [] }; }
  }
  function saveScene() { localStorage.setItem(SCENE_KEY, JSON.stringify(st.scene)); }
  const items = () => [...st.scene.fixtures.map((f) => ({ ...f, fixture: true })), ...st.scene.objects];
  const find = (id) => st.scene.objects.find((o) => o.id === id) || st.scene.fixtures.find((f) => f.id === id);
  const dims = (o) => (st.cat.objects.find((d) => d.category === o.category && d.size === (o.size || 'default')) || {}).dims || {};
  const label = (o) => `${o.size && o.size !== 'default' ? `${o.size} ` : ''}${o.color ? `${o.color} ` : ''}${o.category}`;

  // --- layout -----------------------------------------------------------------------------------------------------
  host.innerHTML = `
  <div class="live-grid">
    <div class="ed-col">
      <div class="ed-bar">
        <select id="ed-cat"></select><select id="ed-size"></select><select id="ed-color"></select>
        <button id="ed-add">Add</button>
        <span class="sep"></span>
        <button id="ed-random" title="A random scene from the dataset's scene sampler">🎲 Random scene</button>
        <button id="ed-clear">Clear</button>
        <span class="sep"></span>
        <button id="ed-rot" title="Rotate the selected object by 45° (R or mouse wheel)" disabled>⟳ 45°</button>
        <button id="ed-del" title="Remove the selected object (Del)" disabled>Remove</button>
      </div>
      <svg id="ed" width="${Math.round(1.32 * S)}" height="${Math.round(1.02 * S)}"></svg>
      <div class="ed-hint">Drag to move · wheel or R rotates · drop onto a block, box, plate, tray or bowl to stack · Del removes · the robot is at the top, you are at the bottom</div>
      <div class="ed-problems" id="ed-problems"></div>
    </div>
    <div class="task-col">
      <div class="challenge-box hidden" id="challenge-box">
        <h3>Challenge: build a task that breaks a planner</h3>
        <p>Pick a planner and make a scene and goal it gets wrong. It only counts if the verifier settles the task:
          the task is <b>possible</b> (another planner's plan proves it) and your target fails or refuses, or it is
          <b>provably impossible</b> and your target tries anyway.</p>
        <label>Target <select id="ch-target"></select></label>
      </div>
      <h3>Instruction</h3>
      <div class="seg"><label><input type="radio" name="imode" value="goal" checked> Build a goal</label>
        <label id="typed-opt"><input type="radio" name="imode" value="typed"> Type it</label></div>
      <div id="goal-ui">
        <div id="goal-rows"></div>
        <button id="goal-add">+ add a goal</button>
      </div>
      <textarea id="typed" class="hidden" rows="2" maxlength="300" placeholder="e.g. Put the red block in the tray."></textarea>
      <div class="instr-out" id="instr-out"></div>
      <h3>Planners</h3>
      <div id="live-planners"></div>
      <div class="run-row"><button id="run" class="primary">Run</button><span id="run-hint"></span></div>
      <div class="views-live" id="views-live"></div>
      <ol class="log" id="log"></ol>
    </div>
  </div>`;

  // --- catalog ------------------------------------------------------------------------------------------------------
  async function init() {
    st.cat = await api.getJSON('api/live/catalog');
    const cats = [...new Set(st.cat.objects.map((o) => o.category))];
    $('#ed-cat', host).innerHTML = cats.map((c) => `<option>${c}</option>`).join('');
    $('#ed-color', host).innerHTML = st.cat.colors.map((c) => `<option>${c}</option>`).join('');
    const sizes = () => {
      const c = $('#ed-cat', host).value;
      const ss = st.cat.objects.filter((o) => o.category === c);
      $('#ed-size', host).innerHTML = ss.map((o) => `<option>${o.size}</option>`).join('');
      $('#ed-color', host).disabled = !ss[0].movable;
    };
    $('#ed-cat', host).onchange = sizes;
    sizes();
    $('#ch-target', host).innerHTML = api.planners.map((p) => `<option value="${p.key}" ${p.key === st.target ? 'selected' : ''}>${esc(p.label)}</option>`).join('');
    $('#ch-target', host).onchange = (e) => { st.target = e.target.value; st.planners.add(st.target); renderPlanners(); };
    renderPlanners();
    wire();
    if (!st.scene.objects.length) await randomScene();
    else { draw(); schedule(); }
  }

  function renderPlanners() {
    $('#live-planners', host).innerHTML = api.planners.map((p) => `<label class="chk"><input type="checkbox" data-lp="${p.key}" ${st.planners.has(p.key) ? 'checked' : ''}>
      <span style="color:var(--${p.key});font-weight:600">${esc(p.label)}</span></label>`).join(' ');
    host.querySelectorAll('[data-lp]').forEach((c) => {
      c.onchange = () => { if (c.checked) st.planners.add(c.dataset.lp); else st.planners.delete(c.dataset.lp); if (!st.planners.size) { c.checked = true; st.planners.add(c.dataset.lp); } };
    });
  }

  // --- drawing ------------------------------------------------------------------------------------------------------
  function shapeSvg(o) {
    const d = dims(o);
    const [px, py] = toPx(o.pose.x, o.pose.y);
    const fill = o.fixture ? FIXTURE_FILL[o.category] : CSS_COLORS[o.color] || '#999';
    const stroke = o.id === st.sel ? '#2457c5' : '#2228';
    const sw = o.id === st.sel ? 3 : 1;
    const stacked = o.support && o.support !== 'table';
    const dash = stacked ? 'stroke-dasharray="4 2"' : '';
    let body = '';
    if (d.size) {
      const [w, h] = [d.size[0] * S, d.size[1] * S];
      body = `<rect x="${-w / 2}" y="${-h / 2}" width="${w}" height="${h}" rx="2" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" ${dash}/>`;
    } else if (d.outer) {
      const [w, h] = [d.outer[0] * S, d.outer[1] * S], [iw, ih] = [d.inner[0] * S, d.inner[1] * S];
      body = `<rect x="${-w / 2}" y="${-h / 2}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>
        <rect x="${-iw / 2}" y="${-ih / 2}" width="${iw}" height="${ih}" fill="#a87447"/>`;
    } else if (d.radius) {
      const r = d.radius * S;
      body = `<circle r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" ${dash}/>`;
      if (o.category === 'bowl') body += `<circle r="${r * 0.82}" fill="none" stroke="#0005" stroke-width="2"/>`;
      if (o.category === 'cup') body += `<circle r="${r * 0.75}" fill="none" stroke="#0004" stroke-width="1.5"/>`;
    }
    const tc = ['white', 'yellow'].includes(o.color) || o.category === 'laptop' ? '#222' : '#fff';
    const tag = `<text y="4" text-anchor="middle" font-size="10" fill="${tc}" style="pointer-events:none">${esc(o.id.replace('_', ' '))}</text>`;
    return `<g class="obj" data-id="${o.id}" transform="translate(${px},${py})"><g transform="rotate(${-(o.pose.yaw || 0)})">${body}</g>${tag}</g>`;
  }

  function draw() {
    const svg = $('#ed', host);
    const tb = st.cat.geometry.table_bounds;
    const [tx0, ty0] = toPx(tb.x_min, tb.y_max), [tx1, ty1] = toPx(tb.x_max, tb.y_min);
    const rb = st.cat.geometry.robot_base;
    const [rx, ry] = toPx(rb.x, rb.y);
    const regs = Object.entries(st.cat.geometry.regions).map(([n, [x0, x1, y0, y1]]) => {
      const [a, b] = toPx(x0, y1), [c, d] = toPx(x1, y0);
      return `<rect x="${a}" y="${b}" width="${c - a}" height="${d - b}" fill="none" stroke="#0002" stroke-dasharray="5 4"/>
        <text x="${a + 4}" y="${d - 4}" font-size="10" fill="#0005">${n.replace('_', ' ')}</text>`;
    }).join('');
    // draw lower objects first (by support depth) so stacked ones are on top
    const depth = (o) => { let k = 0, s = o.support; while (s && s !== 'table' && k < 9) { k++; s = (find(s) || {}).support; } return k; };
    const all = items().sort((a, b) => (a.fixture ? -1 : depth(a) + 1) - (b.fixture ? -1 : depth(b) + 1));
    svg.innerHTML = `<rect x="${tx0}" y="${ty0}" width="${tx1 - tx0}" height="${ty1 - ty0}" fill="#c5ad89" rx="4"/>${regs}
      <circle cx="${rx}" cy="${ry}" r="${0.08 * S}" fill="#777"/><text x="${rx}" y="${ry + 4}" text-anchor="middle" font-size="11" fill="#fff">robot</text>
      <text x="${(tx0 + tx1) / 2}" y="${ty1 + 16}" text-anchor="middle" font-size="11" fill="#666">you (the user) are here</text>
      ${all.map(shapeSvg).join('')}`;
    $('#ed-rot', host).disabled = $('#ed-del', host).disabled = !st.sel;
    renderGoalRows();
  }

  // --- editing ------------------------------------------------------------------------------------------------------
  function nextId(cat) {
    const used = new Set(items().map((o) => o.id));
    for (let n = 1; ; n++) if (!used.has(`${cat}_${n}`)) return `${cat}_${n}`;
  }
  function children(id) { return st.scene.objects.filter((o) => o.support === id); }
  function moveTree(id, dx, dy) {
    const o = find(id);
    o.pose.x += dx; o.pose.y += dy;
    for (const c of children(id)) moveTree(c.id, dx, dy);
  }
  function under(px, py, exclude) {
    const [x, y] = toM(px, py);
    const desc = new Set();
    const mark = (id) => { desc.add(id); children(id).forEach((c) => mark(c.id)); };
    mark(exclude);
    const hits = items().filter((o) => !desc.has(o.id) && SUPPORTS.has(o.category)).filter((o) => {
      const d = dims(o);
      const r = d.radius || Math.max(...(d.size || d.outer || [0, 0]).slice(0, 2)) / 2;
      return Math.hypot(o.pose.x - x, o.pose.y - y) <= r;
    });
    return hits.sort((a, b) => (b.support !== 'table') - (a.support !== 'table'))[0] || null;
  }
  function edited() { saveScene(); draw(); schedule(); }

  function wire() {
    const svg = $('#ed', host);
    let drag = null;
    svg.addEventListener('pointerdown', (e) => {
      const g = e.target.closest('.obj');
      st.sel = g ? g.dataset.id : null;
      if (g) { drag = { id: g.dataset.id, last: [e.offsetX, e.offsetY], moved: false }; svg.setPointerCapture(e.pointerId); }
      draw();
    });
    svg.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const [x0, y0] = toM(...drag.last), [x1, y1] = toM(e.offsetX, e.offsetY);
      drag.last = [e.offsetX, e.offsetY];
      drag.moved = true;
      const o = find(drag.id);
      if (o.support && o.support !== 'table') o.support = 'table'; // lifted off its support
      moveTree(drag.id, x1 - x0, y1 - y0);
      draw();
    });
    svg.addEventListener('pointerup', (e) => {
      if (!drag) return;
      const o = find(drag.id);
      if (drag.moved && o && !o.fixture) {
        const t = under(e.offsetX, e.offsetY, o.id);
        if (t) { const dx = t.pose.x - o.pose.x, dy = t.pose.y - o.pose.y; o.support = t.id; moveTree(o.id, dx, dy); }
      }
      drag = null;
      if (o) edited();
    });
    svg.addEventListener('wheel', (e) => { if (!st.sel) return; e.preventDefault(); rotate(e.deltaY > 0 ? 45 : -45); }, { passive: false });
    document.addEventListener('keydown', (e) => {
      if (host.closest('.hidden') || ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
      if (e.key === 'r' || e.key === 'R') rotate(45);
      if (e.key === 'Delete' || e.key === 'Backspace') remove();
    });
    $('#ed-rot', host).onclick = () => rotate(45);
    $('#ed-del', host).onclick = remove;
    $('#ed-add', host).onclick = () => {
      const c = $('#ed-cat', host).value, size = $('#ed-size', host).value;
      const spec = st.cat.objects.find((o) => o.category === c && o.size === size);
      const o = { id: nextId(c), category: c, pose: { x: 0, y: 0.35, yaw: 0 } };
      if (spec.movable) { Object.assign(o, { size, color: $('#ed-color', host).value, support: 'table' }); st.scene.objects.push(o); }
      else st.scene.fixtures.push(o);
      st.sel = o.id;
      edited();
    };
    $('#ed-random', host).onclick = randomScene;
    $('#ed-clear', host).onclick = () => { st.scene = { objects: [], fixtures: [] }; st.sel = null; st.goalRows = []; edited(); };
    host.querySelectorAll('[name=imode]').forEach((r) => {
      r.onchange = () => {
        st.useGoal = host.querySelector('[name=imode]:checked').value === 'goal';
        $('#goal-ui', host).classList.toggle('hidden', !st.useGoal);
        $('#typed', host).classList.toggle('hidden', st.useGoal);
        updateInstr();
      };
    });
    $('#typed', host).oninput = (e) => { st.typed = e.target.value; updateInstr(); };
    $('#goal-add', host).onclick = () => { st.goalRows.push({ pred: 'on', a: '', b: '' }); renderGoalRows(); updateInstr(); };
    $('#run', host).onclick = run;
  }

  function rotate(d) { const o = find(st.sel); if (!o) return; o.pose.yaw = (((o.pose.yaw || 0) + d) % 360 + 360) % 360; edited(); }
  function remove() {
    if (!st.sel) return;
    const kill = new Set();
    const mark = (id) => { kill.add(id); children(id).forEach((c) => mark(c.id)); };
    mark(st.sel);
    st.scene.objects = st.scene.objects.filter((o) => !kill.has(o.id));
    st.scene.fixtures = st.scene.fixtures.filter((o) => !kill.has(o.id));
    st.goalRows = st.goalRows.filter((g) => !kill.has(g.a) && !kill.has(g.b));
    st.sel = null;
    edited();
  }

  async function randomScene() {
    $('#ed-problems', host).innerHTML = '<span class="muted">Sampling a scene…</span>';
    try {
      const r = await api.postJSON('api/live/random', {});
      st.scene = { objects: r.scene.objects, fixtures: r.scene.fixtures };
      st.sel = null;
      st.goalRows = [];
      edited();
    } catch (e) { $('#ed-problems', host).textContent = `Could not sample a scene: ${e.message}`; }
  }

  // --- validation (server, debounced) -------------------------------------------------------------------------------
  let timer = null, seq = 0;
  function schedule() { clearTimeout(timer); timer = setTimeout(validate, 350); }
  async function validate() {
    const my = ++seq;
    try {
      const r = await api.postJSON('api/live/validate', { scene: st.scene });
      if (my !== seq) return;
      st.problems = r.problems; st.valid = !r.problems.length; st.normalized = r.scene;
    } catch (e) { st.problems = [e.message]; st.valid = false; }
    const pb = $('#ed-problems', host);
    pb.innerHTML = st.valid ? `<span class="ok">✓ A valid scene: ${st.scene.objects.length} objects.</span>`
      : `<b>Fix the scene first:</b><ul>${st.problems.map((p) => `<li>${esc(p)}</li>`).join('')}</ul>`;
    updateInstr();
  }

  // --- goal builder -------------------------------------------------------------------------------------------------
  function renderGoalRows() {
    const objs = st.scene.objects;
    const targets = (pred, a) => (pred === 'at' ? REGIONS.map(([v, t]) => [v, t])
      : items().filter((o) => fits(pred, find(a), o)).map((o) => [o.id, `${label(o)} (${o.id.replace('_', ' ')})`]));
    $('#goal-rows', host).innerHTML = st.goalRows.map((g, i) => `<div class="goal-row" data-i="${i}">
      <select data-k="a"><option value="">object…</option>${objs.map((o) => `<option value="${o.id}" ${o.id === g.a ? 'selected' : ''}>${esc(label(o))} (${o.id.replace('_', ' ')})</option>`).join('')}</select>
      <select data-k="pred">${REL.map(([v, t]) => `<option value="${v}" ${v === g.pred ? 'selected' : ''}>${t}</option>`).join('')}</select>
      <select data-k="b"><option value="">${g.pred === 'at' ? 'region…' : 'object…'}</option>${targets(g.pred, g.a).filter(([v]) => v !== g.a).map(([v, t]) => `<option value="${v}" ${v === g.b ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select>
      <button data-k="x" title="Remove">×</button></div>`).join('');
    $('#goal-rows', host).querySelectorAll('.goal-row').forEach((row) => {
      const g = st.goalRows[+row.dataset.i];
      row.querySelectorAll('select').forEach((s) => {
        s.onchange = () => { g[s.dataset.k] = s.value; if (s.dataset.k === 'pred') g.b = ''; renderGoalRows(); updateInstr(); };
      });
      row.querySelector('[data-k=x]').onclick = () => { st.goalRows.splice(+row.dataset.i, 1); renderGoalRows(); updateInstr(); };
    });
  }
  function goal() {
    const rows = st.goalRows.filter((g) => g.a && g.b);
    return rows.length ? { predicates: rows.map((g) => ({ pred: g.pred, args: [g.a, g.b] })) } : null;
  }

  let iseq = 0;
  async function updateInstr() {
    const out = $('#instr-out', host);
    st.instr = ''; st.instrErr = '';
    if (!st.useGoal) {
      st.instr = st.typed.trim();
      out.innerHTML = st.instr ? `<span class="muted">A typed instruction has no machine-readable goal: each step is verified, but whether the goal is met is not checked.</span>` : '';
      return refreshRun();
    }
    const g = goal();
    if (!g) { out.innerHTML = '<span class="muted">Add a goal: pick an object, a relation and a target.</span>'; return refreshRun(); }
    const my = ++iseq;
    try {
      const r = await api.postJSON('api/live/instruction', { scene: st.scene, goal: g }, true);
      if (my !== iseq) return;
      if (r.error) { st.instrErr = r.error; out.innerHTML = `<span class="err">${esc(r.error)}</span>`; }
      else { st.instr = r.text; out.innerHTML = `The planners will read: <b>“${esc(r.text)}”</b>`; }
    } catch (e) { st.instrErr = e.message; out.textContent = e.message; }
    refreshRun();
  }
  function refreshRun() {
    const ok = st.valid && st.instr && !st.instrErr && !st.running;
    $('#run', host).disabled = !ok;
    $('#run-hint', host).textContent = st.running ? 'running…' : !st.valid ? 'fix the scene first' : !st.instr ? 'add an instruction' : '';
  }

  // --- run ----------------------------------------------------------------------------------------------------------
  function logLine(html, cls = '') { const li = document.createElement('li'); li.className = cls; li.innerHTML = html; $('#log', host).appendChild(li); li.scrollIntoView({ block: 'nearest' }); }
  function run() {
    st.running = true;
    refreshRun();
    $('#log', host).innerHTML = '';
    $('#views-live', host).innerHTML = '';
    const planners = [...st.planners];
    if (st.mode === 'challenge' && !planners.includes(st.target)) planners.push(st.target);
    const req = { scene: st.scene, planners, goal: st.useGoal ? goal() : null, instruction: st.useGoal ? null : st.instr };
    if (st.mode === 'challenge') req.challenge = st.target;
    const ws = new WebSocket(new URL('api/live/run', location.href.replace(/^http/, 'ws')));
    ws.onopen = () => ws.send(JSON.stringify(req));
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type === 'status') logLine(esc(m.text));
      else if (m.type === 'images') $('#views-live', host).innerHTML = '<span class="lbl">What the planners see</span>' + Object.values(m.images).map((u) => `<img src="${u}" alt="">`).join('');
      else if (m.type === 'output') logLine(`<span style="color:var(--${m.planner});font-weight:600">${esc(api.plannerLabel(m.planner))}</span> answered: <code>${esc(m.raw_text)}</code>`, 'out');
      else if (m.type === 'verdicts') logLine(`${esc(api.plannerLabel(m.planner))}: ${m.verdicts.map(([o]) => (o === 'pass' ? '✓' : o === 'unresolved' ? '?' : '✗')).join(' ') || 'no steps'}`);
      else if (m.type === 'error') logLine(`<b>Error:</b> ${esc(m.text)}`, 'err');
      else if (m.type === 'result') { logLine('<b>Done.</b> Opening the replay…', 'ok'); api.showLiveCase(m.case); }
    };
    ws.onclose = () => { st.running = false; refreshRun(); };
    ws.onerror = () => logLine('The connection to the demo server failed.', 'err');
  }

  return {
    async open(mode) {
      st.mode = mode;
      $('#challenge-box', host).classList.toggle('hidden', mode !== 'challenge');
      $('#typed-opt', host).classList.toggle('hidden', mode === 'challenge');
      if (mode === 'challenge' && !st.useGoal) { host.querySelector('[name=imode][value=goal]').click(); }
      if (!st.cat) await init();
      updateInstr();
    },
  };
}

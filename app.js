// Architecture explorer: generic viewer for hierarchical model data (data/<model>.js).
// The viewer knows nothing model-specific: every node, layout and fact comes from the data files,
// which build_data.py generates and checks against the local checkpoints.
{
'use strict';

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const CW = 246, CH = 106, BW = 186, BH = 66, PW = 156, PH = 34;
const REDUCED = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
const STORE = 'archx.v1';
const KIND = { model: 'model', encoder: 'encoder', dit: 'transformer', group: 'repeated blocks', block: 'block', attention: 'attention',
  mlp: 'MLP', norm: 'norm', mod: 'modulation', linear: 'linear', qkv: 'projection', embed: 'embedding', op: 'operation', slice: 'weight slice', quad: 'attention region' };
const STATUS = { W: 'Checked in weights', C: 'Checked in code', I: 'Inferred' };
const STATUS_LONG = {
  W: 'Module path and shape read from the safetensors headers of the local checkpoint.',
  C: 'Behaviour read in diffusers 0.43.0 / transformers 5.25.0 source; no weights involved.',
  I: 'Not checked in code or weights for this build.' };

// ------------------------------------------------------------------------------------------------
// data access
// ------------------------------------------------------------------------------------------------
const MODELS = {};
const ORDER = Object.keys(window.ARCH_MODELS || {}).sort((a, b) => (a < b ? -1 : 1));
for (const k of ORDER) {
  const m = window.ARCH_MODELS[k];
  m.byId = new Map();
  m.syn = new Map();
  for (const n of m.nodes) { m.byId.set(n.id, n); n.kids = []; }
  for (const n of m.nodes) {
    if (n.parent) m.byId.get(n.parent).kids.push(n.id);
    for (const f of ['desc', 'facts', 'note']) if (typeof n[f] === 'number') n[f] = m.texts[n[f]];
  }
  MODELS[k] = m;
}

function node(m, id) {
  if (!id) return null;
  const n = m.byId.get(id);
  if (n) return n;
  if (m.syn.has(id)) return m.syn.get(id);
  const mm = /^(.*)\/h(\d+)$/.exec(id);
  if (!mm) return null;
  const p = m.byId.get(mm[1]);
  const k = +mm[2];
  if (!p || !p.heads || p.kids.length || k >= p.heads.n) return null;
  const { d, axis } = p.heads;
  const base = p.slice ? p.slice.range[0] : 0;
  const r = [base + k * d, base + (k + 1) * d];
  let orig = null;
  if (p.orig) {
    const o0 = (p.orig.rows || p.orig.cols || [0])[0];
    orig = { key: p.orig.key, [axis ? 'cols' : 'rows']: [o0 + k * d, o0 + (k + 1) * d] };
  }
  const h = {
    id, parent: p.id, title: `Head ${k}`, kind: p.kind, code: axis ? `[:, ${r[0]}:${r[1]}]` : `[${r[0]}:${r[1]}]`,
    module: p.module, slice: { axis, range: r }, status: 'W', stream: p.stream, orig, synthetic: true, kids: [], headOf: p.id,
    desc: axis
      ? `Columns ${r[0]}–${r[1] - 1} of the weight: the part of this output projection that reads head ${k} (${d} dims). The bias is shared by all heads.`
      : `Rows ${r[0]}–${r[1] - 1} of the weight and bias: the part of this projection that produces head ${k} (${d} dims).`,
  };
  m.syn.set(id, h);
  return h;
}
function kids(m, n) {
  if (!n) return [];
  if (n.kids.length) return n.kids;
  if (n.heads && !n.synthetic) return Array.from({ length: n.heads.n }, (_, k) => `${n.id}/h${k}`);
  return [];
}
function path(m, id) {
  const out = [];
  for (let n = node(m, id); n; n = node(m, n.parent)) out.unshift(n);
  return out;
}
const isAnc = (a, b) => b === a || b.startsWith(a + '/'); // a is b or an ancestor of b
const keyOf = id => id.slice(id.lastIndexOf('/') + 1);
const cssEsc = s => (window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/["\\]/g, '\\$&'));
function letter(m, n) {
  const c = n.synthetic ? node(m, n.headOf).code : n.code;
  const mm = /^(?:to_|add_)?([qkv])(?:_proj)?$/.exec(c || '');
  return n.kind === 'qkv' && mm ? mm[1].toUpperCase() : null;
}
function fmtN(x) {
  if (x >= 1e9) return (x / 1e9).toFixed(2) + 'B';
  if (x >= 1e6) return (x / 1e6).toFixed(1) + 'M';
  if (x >= 1e3) return (x / 1e3).toFixed(1) + 'K';
  return String(x);
}
function sliceStr(sl) {
  if (!sl) return '';
  const [a, b] = sl.range;
  return sl.axis ? `[:, ${a}:${b}]` : `[${a}:${b}]`;
}
function moduleStr(n) {
  if (!n.module) return '';
  const i = n.module.indexOf('.');
  const comp = i < 0 ? n.module : n.module.slice(0, i);
  const rest = i < 0 ? '' : n.module.slice(i + 1);
  return { comp, rest, weight: n.slice ? `${n.module}.weight${sliceStr(n.slice)}` : '' };
}
function origStr(m, n) {
  const o = n.orig;
  if (!o) return '';
  const pre = (m.origFile && m.origFile[1]) || '';
  if (o.whole) return `${pre}${o.key}.*`;
  if (o.tensor) return `${pre}${o.key}`;
  const r = o.rows ? `[${o.rows[0]}:${o.rows[1]}]` : o.cols ? `[:, ${o.cols[0]}:${o.cols[1]}]` : '';
  return `${pre}${o.key}.weight${r}` + (o.rows ? ` (+ .bias${r})` : '');
}
function crumbTitle(n) { return n.title; }

// ------------------------------------------------------------------------------------------------
// state
// ------------------------------------------------------------------------------------------------
const st = { model: ORDER[0], per: {}, research: [], groups: [], mode: 'detail', expanded: {} };
for (const k of ORDER) { st.per[k] = { view: MODELS[k].root, sel: MODELS[k].root }; st.expanded[k] = new Map(); }
const M = () => MODELS[st.model];
const P = () => st.per[st.model];

function save() {
  const data = { model: st.model, per: st.per, research: st.research, groups: st.groups };
  try { localStorage.setItem(STORE, JSON.stringify(data)); } catch (e) { /* storage may be unavailable */ }
}
function load(extra) {
  let d = {};
  try { d = JSON.parse(localStorage.getItem(STORE) || '{}') || {}; } catch (e) { d = {}; }
  if (extra && typeof extra === 'object' && extra.per) d = extra;
  if (d.per) for (const k of ORDER) {
    const p = d.per[k];
    if (p && node(MODELS[k], p.view) && node(MODELS[k], p.sel)) st.per[k] = { view: p.view, sel: p.sel };
  }
  if (Array.isArray(d.research)) st.research = d.research.filter(r => MODELS[r.model] && node(MODELS[r.model], r.id));
  if (Array.isArray(d.groups)) st.groups = d.groups.filter(g => MODELS[g.model] && node(MODELS[g.model], g.base) && Array.isArray(g.layers));
  if (d.model && MODELS[d.model]) st.model = d.model;
  const h = location.hash.slice(1);
  if (MODELS[h]) st.model = h;
}

// ------------------------------------------------------------------------------------------------
// research targets
// ------------------------------------------------------------------------------------------------
const uid = (model, id) => `${model}:${id}`;
const isMarked = (model, id) => st.research.some(r => r.model === model && r.id === id);
function entry(model, id) {
  const m = MODELS[model], n = node(m, id), ms = moduleStr(n);
  const parentMod = n.module ? null : path(m, id).reverse().find(x => x.module);
  return {
    uid: uid(model, id), model, modelTitle: m.title, id, title: n.title,
    path: path(m, id).slice(1).map(crumbTitle).join(' > '),
    component: n.module ? ms.comp : (parentMod ? moduleStr(parentMod).comp : null),
    module: n.module ? ms.rest : null,
    weight_slice: n.slice ? ms.weight : null,
    op_inside: n.module ? null : (parentMod ? moduleStr(parentMod).rest : null),
    original: origStr(m, n) || null,
    shape: n.shape || null, kind: n.kind, status: n.status,
    region: n.region ? { query_rows: n.region.q, key_cols: n.region.k } : null,
  };
}
function toggleMark(model, id) {
  const i = st.research.findIndex(r => r.model === model && r.id === id);
  if (i >= 0) st.research.splice(i, 1);
  else st.research.push({ model, id, added: Date.now() });
  save();
  refreshMarks();
  renderResearch();
  renderDetail();
  renderTree();
  renderCtx();
}

// ------------------------------------------------------------------------------------------------
// layer groups: the same part in many blocks
// ------------------------------------------------------------------------------------------------
// The layer axis of a selection: every block of its repeated group, or for a DiT block all DiT block
// groups in order (FLUX: double 0-18 then single 19-56). rel is the path of the part inside a block.
function layerAxis(m, id) {
  const a = path(m, id).slice().reverse().find(n => { const par = node(m, n.parent); return par && par.kind === 'group' && kids(m, par).length > 1; });
  if (!a) return null;
  const G = node(m, a.parent), par = node(m, G.parent);
  let groups = [G];
  if (par && par.kind === 'dit') groups = kids(m, par).map(k => node(m, k)).filter(n => n.kind === 'group' && kids(m, n).length > 1);
  let start = 0;
  const segs = groups.map(g => { const b = kids(m, g); const sg = { gid: g.id, title: g.title, code: g.code, start, blocks: b }; start += b.length; return sg; });
  return { rel: id.slice(a.id.length), segs, n: start, layers: segs.flatMap(sg => sg.blocks) };
}
const layerTarget = (m, ax, i) => { const id = ax.layers[i] + ax.rel; return node(m, id) ? id : null; };
function groupTargets(g) {
  const m = MODELS[g.model], ax = layerAxis(m, g.base);
  return ax ? g.layers.map(i => layerTarget(m, ax, i)).filter(Boolean) : [];
}
function rangeStr(list) {
  const a = [...list].sort((x, y) => x - y), out = [];
  for (let i = 0; i < a.length; i++) {
    let j = i;
    while (j + 1 < a.length && a[j + 1] === a[j] + 1) j++;
    out.push(j > i ? `${a[i]}–${a[j]}` : `${a[i]}`);
    i = j;
  }
  return out.join(', ');
}
// "0-9, 15, 38-" -> indices (open ends run to the edge); null if unreadable
function parseRange(txt, n) {
  const out = new Set();
  for (const part of txt.split(/[,\s]+/).filter(Boolean)) {
    const mm = part.match(/^(\d*)[-–:](\d*)$/) || part.match(/^(\d+)$/);
    if (!mm || (mm[1] === '' && mm[2] === '')) return null;
    const single = mm.length === 2;
    const lo = mm[1] === '' ? 0 : +mm[1], hi = single ? lo : (mm[2] === '' ? n - 1 : +mm[2]);
    if (lo > hi || hi >= n) return null;
    for (let i = lo; i <= hi; i++) out.add(i);
  }
  return out;
}
const inGroups = (model, id) => st.groups.filter(g => g.model === model && groupTargets(g).includes(id));
function groupEntry(g) {
  const m = MODELS[g.model], ax = layerAxis(m, g.base), n = node(m, g.base);
  const ts = groupTargets(g).map(id => entry(g.model, id));
  return {
    name: g.name, model: g.model, part: n.title, explorer_part: ax.rel.replace(/^\//, '').replace(/\//g, '.') || '(whole block)',
    layers: g.layers.filter(i => layerTarget(m, ax, i)).sort((a, b) => a - b),
    layer_axis: ax.segs.map(sg => `${sg.code} ${sg.start}-${sg.start + sg.blocks.length - 1}`).join(', '),
    component: ts[0]?.component ?? null,
    modules: ts.map(e => e.module || e.op_inside),
    op_inside: ts.some(e => !e.module),
    weight_slice: ts.some(e => e.weight_slice) ? ts.map(e => e.weight_slice) : null,
    region: ts[0]?.region ?? null,
    targets: ts,
  };
}
function afterGroupsChange() { save(); refreshMarks(); renderResearch(); renderDetail(); renderCtx(); }

// ---- layer picker dialog ----
let dlg = null;   // { model, base, ax, on:Set, gid, name, auto }
function openGroup(model, base, gid) {
  const m = MODELS[model], ax = layerAxis(m, base);
  if (!ax) return;
  const g = gid && st.groups.find(x => x.gid === gid);
  let on;
  if (g) on = new Set(g.layers);
  else { on = new Set(); ax.layers.forEach((_, i) => { if (layerTarget(m, ax, i) === base) on.add(i); }); }
  dlg = { model, base, ax, on, gid: g ? g.gid : null, name: g ? g.name : '', auto: !g, back: document.activeElement };
  closePop();
  let el = $('.gdlg');
  if (!el) {
    el = document.createElement('div');
    el.className = 'gdlg';
    el.innerHTML = '<div class="gbox" role="dialog" aria-modal="true" aria-labelledby="gtitle"></div>';
    document.body.appendChild(el);
    el.addEventListener('click', onGroupClick);
    el.addEventListener('pointerdown', onGroupDown);
    el.addEventListener('input', e => { if (e.target.id === 'gname') { dlg.name = e.target.value; dlg.auto = false; } });
    el.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.key === 'Escape') closeGroup();
      else if (e.key === 'Enter' && e.target.id === 'grange') { applyRange(); e.preventDefault(); }
    });
  }
  renderGroup(true);
}
function closeGroup() { const back = dlg?.back; $('.gdlg')?.remove(); dlg = null; back?.focus?.(); }
function autoName() {
  const n = node(MODELS[dlg.model], dlg.base), L = [...dlg.on];
  return `${n.code} ${L.length ? rangeStr(L) : 'none'}`;
}
function renderGroup(first) {
  const m = MODELS[dlg.model], { ax, on } = dlg, n = node(m, dlg.base);
  if (dlg.auto) dlg.name = autoName();
  const avail = ax.layers.map((_, i) => !!layerTarget(m, ax, i));
  const nAvail = avail.filter(Boolean).length;
  // titles of the part in each block group (the same path can mean different things, e.g. FLUX to_q)
  const titles = ax.segs.map(sg => [sg, [...new Set(sg.blocks.map(b => node(m, b + ax.rel)).filter(Boolean).map(x => x.title))]]).filter(([, t]) => t.length);
  const differ = new Set(titles.flatMap(([, t]) => t)).size > 1;
  let h = `<div class="ghead"><div><h2 id="gtitle">Select layers</h2><div class="gsub">${esc(m.title)} · <b>${esc(n.title)}</b> <code>${esc(ax.rel.replace(/^\//, '') || '(whole block)')}</code> in every block</div></div>` +
    `<button class="gx" data-g="close" aria-label="Close">×</button></div>`;
  h += '<div class="gquick"><button data-g="all">All</button><button data-g="none">None</button>' +
    `<span class="gsep"></span><label>N <input id="gn" type="number" min="1" max="${ax.n}" value="${Math.min(10, ax.n)}"></label>` +
    '<button data-g="first">First N</button><button data-g="last">Last N</button>' +
    `<span class="gsep"></span><label>Range <input id="grange" placeholder="e.g. 0-9, 15, 38-" size="15"></label><button data-g="range">Apply</button></div>`;
  h += '<div class="gstrip">' + ax.segs.map(sg => {
    const cells = sg.blocks.map((b, j) => {
      const i = sg.start + j, ok = avail[i];
      return `<button class="gc${on.has(i) ? ' on' : ''}${ok ? '' : ' na'}" data-li="${i}" ${ok ? '' : 'disabled'} title="layer ${i}: ${esc(node(m, b).title)}${ok ? '' : ' (no such part here)'}" aria-pressed="${on.has(i)}" aria-label="layer ${i}"></button>`;
    }).join('');
    const nums = sg.blocks.map((_, j) => { const i = sg.start + j; const L = sg.blocks.length; return `<span>${j === 0 || j === L - 1 || (i % 5 === 0 && j > 1 && j < L - 2) ? i : ''}</span>`; }).join('');
    const cols = `grid-template-columns:repeat(${sg.blocks.length},minmax(0,1fr))`;
    return `<div class="gseg" style="flex:${sg.blocks.length}"><div class="glab">${esc(sg.title)} <span>${sg.start}–${sg.start + sg.blocks.length - 1}</span></div>` +
      `<div class="gcells" style="${cols}">${cells}</div><div class="gnums" style="${cols}">${nums}</div></div>`;
  }).join('') + '</div>';
  h += `<p class="ghint">Click or drag across the cells.${nAvail < ax.n ? ` This part exists in ${nAvail} of ${ax.n} layers; the others are greyed out.` : ''}</p>`;
  if (differ) h += `<div class="note">The same path is a different part in each block group: ${titles.map(([sg, t]) => `${esc(sg.title)}: ${esc(t.join(' / '))}`).join('; ')}.</div>`;
  const ids = [...on].sort((a, b) => a - b).map(i => layerTarget(m, ax, i)).filter(Boolean);
  const mods = ids.map(id => { const e = entry(dlg.model, id); return e.weight_slice || e.module || (e.op_inside + ' (op inside)'); });
  h += `<div class="gsum"><div><b>${ids.length} layer${ids.length === 1 ? '' : 's'}</b>${ids.length ? ': ' + esc(rangeStr(on)) : ''}</div>` +
    (mods.length ? `<code>${esc(mods.slice(0, 3).join('\n'))}${mods.length > 3 ? `\n… ${mods.length - 3} more` : ''}</code>` : '') + '</div>';
  const others = st.groups.filter(g => g.model === dlg.model && g.gid !== dlg.gid);
  if (others.length) {
    h += `<h3>Other groups in ${esc(m.title)}</h3><div class="gothers">` + others.map(g => `<div class="grow"><span title="${esc(g.name)}">${esc(g.name)}</span>${groupStrip(g)}</div>`).join('') + '</div>';
  }
  h += `<div class="gfoot"><label>Name <input id="gname" value="${esc(dlg.name)}" maxlength="60"></label><span class="gsp"></span>` +
    (dlg.gid ? '<button data-g="delete" class="gdel">Delete group</button>' : '') +
    `<button data-g="close">Cancel</button><button class="primary" data-g="save" ${ids.length ? '' : 'disabled'}>${dlg.gid ? 'Save changes' : 'Add group to research targets'}</button></div>`;
  const box = $('.gdlg .gbox');
  const keep = document.activeElement && box.contains(document.activeElement) ? document.activeElement : null;
  const keepSel = keep && (keep.id ? '#' + keep.id : keep.dataset.li ? `.gc[data-li="${keep.dataset.li}"]` : keep.dataset.g ? `[data-g="${keep.dataset.g}"]` : null);
  const gnVal = $('#gn')?.value, rgVal = $('#grange')?.value;
  box.innerHTML = h;
  if (gnVal) $('#gn').value = gnVal;
  if (rgVal) $('#grange').value = rgVal;
  if (first) box.querySelector('.gc:not(.na)')?.focus();
  else if (keepSel) box.querySelector(keepSel)?.focus();
}
function setLayers(set) { const m = MODELS[dlg.model]; dlg.on = new Set([...set].filter(i => layerTarget(m, dlg.ax, i))); renderGroup(); }
function applyRange() {
  const v = $('#grange').value, r = parseRange(v, dlg.ax.n);
  if (!r) { toast(`Could not read "${v}". Use e.g. 0-9, 15, 38-`); return; }
  setLayers(r);
}
function onGroupClick(e) {
  if (e.target === e.currentTarget) { closeGroup(); return; }
  const c = e.target.closest('.gc');
  if (c && e.detail === 0) {   // keyboard (Space/Enter) on a cell; pointer clicks are handled in onGroupDown
    const i = +c.dataset.li;
    if (dlg.on.has(i)) dlg.on.delete(i); else dlg.on.add(i);
    renderGroup();
    return;
  }
  const b = e.target.closest('[data-g]');
  if (!b) return;
  const ax = dlg.ax, N = Math.max(1, Math.min(ax.n, +($('#gn').value || 1)));
  const all = ax.layers.map((_, i) => i).filter(i => layerTarget(MODELS[dlg.model], ax, i));
  const act = b.dataset.g;
  if (act === 'close') closeGroup();
  else if (act === 'all') setLayers(all);
  else if (act === 'none') setLayers([]);
  else if (act === 'first') setLayers(all.slice(0, N));
  else if (act === 'last') setLayers(all.slice(-N));
  else if (act === 'range') applyRange();
  else if (act === 'delete') { st.groups = st.groups.filter(g => g.gid !== dlg.gid); closeGroup(); afterGroupsChange(); toast('Group deleted'); }
  else if (act === 'save') {
    const name = $('#gname').value.trim() || autoName();
    const rec = { gid: dlg.gid || 'g' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5), model: dlg.model, base: dlg.base, name, layers: [...dlg.on].sort((a, c2) => a - c2) };
    const i = st.groups.findIndex(g => g.gid === rec.gid);
    if (i >= 0) st.groups[i] = rec; else st.groups.push(rec);
    closeGroup(); afterGroupsChange(); toast(`Group "${name}": ${rec.layers.length} layers`);
  }
}
let paint = null;
function onGroupDown(e) {
  const c = e.target.closest('.gc');
  if (!c || c.disabled) return;
  e.preventDefault();
  c.focus();
  const i = +c.dataset.li;
  paint = { val: !dlg.on.has(i), seen: new Set() };
  paintAt(i);
  const move = ev => { const t = document.elementFromPoint?.(ev.clientX, ev.clientY)?.closest?.('.gc'); if (t && !t.disabled) paintAt(+t.dataset.li); };
  const upH = () => { paint = null; removeEventListener('pointermove', move); removeEventListener('pointerup', upH); removeEventListener('pointercancel', upH); renderGroup(); };
  addEventListener('pointermove', move);
  addEventListener('pointerup', upH);
  addEventListener('pointercancel', upH);
}
function paintAt(i) {
  if (!paint || paint.seen.has(i)) return;
  paint.seen.add(i);
  if (paint.val) dlg.on.add(i); else dlg.on.delete(i);
  const c = $(`.gdlg .gc[data-li="${i}"]`);
  c?.classList.toggle('on', paint.val);
  c?.setAttribute('aria-pressed', paint.val);
}
function groupStrip(g) {
  const m = MODELS[g.model], ax = layerAxis(m, g.base);
  if (!ax) return '';
  const on = new Set(g.layers);
  return `<span class="gmini" style="grid-template-columns:repeat(${ax.n},minmax(0,1fr))" role="img" aria-label="layers ${esc(rangeStr(g.layers))}">` +
    ax.layers.map((_, i) => `<i class="${on.has(i) ? 'on' : ''}${ax.segs.some(sg => sg.start === i && i) ? ' cut' : ''}"></i>`).join('') + '</span>';
}

// ------------------------------------------------------------------------------------------------
// layout
// ------------------------------------------------------------------------------------------------
// proportional split of the score matrix; a small band is drawn at least minF wide so it can be clicked
function matrixGeom(mx, x0, y0, W, H, minF) {
  const tot = mx.parts.reduce((a, p) => a + p.n, 0);
  const raw = mx.parts.map(p => p.n / tot);
  let fr = raw;
  if (fr.length > 1) { fr = fr.map(f => Math.max(f, minF)); const t = fr.reduce((a, b) => a + b, 0); fr = fr.map(f => f / t); }
  const xs = [], ys = [];
  let ax = x0, ay = y0;
  fr.forEach(f => { xs.push([ax, W * f]); ax += W * f; ys.push([ay, H * f]); ay += H * f; });
  const idx = Object.fromEntries(mx.parts.map((p, i) => [p.name, i]));
  const cells = Object.entries(mx.cells).map(([code, [qn, kn]]) => {
    const r = idx[qn], c = idx[kn];
    return { code, x: xs[c][0], y: ys[r][0], w: xs[c][1], h: ys[r][1], dead: mx.parts[r].dead };
  });
  return { xs, ys, cells, clamped: raw.some((f, i) => Math.abs(f - fr[i]) > 0.005), raw, tot };
}
const MX = { x: 150, y: 78, w: 560, h: 430 };
function layoutOf(m, view) {
  const ids = kids(m, view);
  const L = view.layout && m.layouts[view.layout];
  const items = new Map();
  const edges = [];
  const frames = [];
  const put = (key, id, c, r, w = 1, h = 1) => {
    const x = c * CW, y = r * CH;
    items.set(key, { key, id, x, y, w: BW + (w - 1) * CW, h: BH + (h - 1) * CH, port: false });
  };
  if (L) {
    let maxR = 0;
    const loose = [];
    if (L.matrix) {
      const g = matrixGeom(L.matrix, MX.x, MX.y, MX.w, MX.h, 0.2);
      for (const c of g.cells) {
        const id = `${view.id}/${c.code}`;
        if (ids.includes(id)) items.set(c.code, { key: c.code, id, x: c.x, y: c.y, w: c.w, h: c.h, cell: true, dead: c.dead });
      }
      frames.push({ matrix: L.matrix, g, x: MX.x - 150, y: MX.y - 76, x2: MX.x + MX.w + 10, y2: MX.y + MX.h + 46 });
    }
    for (const id of ids) {
      if (items.has(keyOf(id))) continue;
      const p = L.place[keyOf(id)];
      if (p) { put(keyOf(id), id, p[0], p[1], p[2], p[3]); maxR = Math.max(maxR, p[1] + (p[3] || 1) - 1); } else loose.push(id);
    }
    loose.forEach((id, i) => put(keyOf(id), id, i % 6, maxR + 1.3 + Math.floor(i / 6)));
    for (const [k, p] of Object.entries(L.ports || {})) {
      items.set('@' + k, { key: '@' + k, port: true, label: p[0], x: p[1] * CW + (BW - PW) / 2, y: p[2] * CH + (BH - PH) / 2, w: PW, h: PH });
    }
    for (const e of L.edges || []) if (items.has(e[0]) && items.has(e[1])) edges.push({ a: e[0], b: e[1], label: e[2] || '', style: e[3] || 'main' });
    for (const f of L.frames || []) {
      frames.push({ label: f[0], x: f[1] * CW - 18, y: f[2] * CH - 30, x2: f[3] * CW + BW + 18, y2: f[4] * CH + BH + 14 });
    }
  } else {
    const n = ids.length;
    const cols = view.heads ? (n > 32 ? 8 : n > 12 ? 6 : Math.min(n, 4)) : Math.min(n, n <= 4 ? 4 : 5);
    const chain = view.layout === 'chain';
    ids.forEach((id, i) => {
      let r = Math.floor(i / cols), c = i % cols;
      if (chain && r % 2) c = cols - 1 - c;
      put(keyOf(id), id, c, r);
      if (chain && i) edges.push({ a: keyOf(ids[i - 1]), b: keyOf(id), label: '', style: 'main' });
    });
  }
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const it of items.values()) { x0 = Math.min(x0, it.x); y0 = Math.min(y0, it.y); x1 = Math.max(x1, it.x + it.w); y1 = Math.max(y1, it.y + it.h); }
  for (const f of frames) { x0 = Math.min(x0, f.x); y0 = Math.min(y0, f.y); x1 = Math.max(x1, f.x2); y1 = Math.max(y1, f.y2); }
  if (!items.size) { x0 = 0; y0 = 0; x1 = BW; y1 = BH; }
  return { items, edges, frames, bounds: { x: x0 - 40, y: y0 - 40, w: x1 - x0 + 80, h: y1 - y0 + 90 } };
}

function routeEdges(lay) {
  // choose sides, then spread anchors that share a side
  const sides = new Map();
  const push = (key, side, e, end, other) => {
    const k = key + '|' + side;
    if (!sides.has(k)) sides.set(k, []);
    sides.get(k).push({ e, end, other });
  };
  for (const e of lay.edges) {
    const A = lay.items.get(e.a), B = lay.items.get(e.b);
    let sa, sb;
    const sameRow = Math.abs((A.y + A.h / 2) - (B.y + B.h / 2)) < 12;
    if (e.style === 'loop') { sa = 'b'; sb = 'b'; }
    else if (B.x >= A.x + A.w - 6) { sa = 'r'; sb = 'l'; }
    else if (B.x + B.w <= A.x + 6) { if (sameRow) { sa = 'l'; sb = 'r'; } else { sa = 'b'; sb = 't'; } }
    else if (B.y > A.y) { sa = 'b'; sb = 't'; } else { sa = 't'; sb = 'b'; }
    e.sa = sa; e.sb = sb;
    push(e.a, sa, e, 'a', B);
    push(e.b, sb, e, 'b', A);
  }
  for (const [k, list] of sides) {
    const [key, side] = k.split('|');
    const it = lay.items.get(key);
    const vert = side === 'l' || side === 'r';
    list.sort((p, q) => vert ? (p.other.y + p.other.h / 2) - (q.other.y + q.other.h / 2) : (p.other.x + p.other.w / 2) - (q.other.x + q.other.w / 2));
    const span = (vert ? it.h : it.w) * 0.6;
    const step = list.length > 1 ? Math.min(14, span / (list.length - 1)) : 0;
    list.forEach((p, i) => {
      const off = (i - (list.length - 1) / 2) * step;
      const pt = side === 'r' ? [it.x + it.w, it.y + it.h / 2 + off] : side === 'l' ? [it.x, it.y + it.h / 2 + off]
        : side === 'b' ? [it.x + it.w / 2 + off, it.y + it.h] : [it.x + it.w / 2 + off, it.y];
      p.e[p.end === 'a' ? 'pa' : 'pb'] = pt;
    });
  }
  for (const e of lay.edges) {
    const [ax, ay] = e.pa, [bx, by] = e.pb;
    const dx = Math.max(36, Math.abs(bx - ax) / 2), dy = Math.max(30, Math.abs(by - ay) / 2);
    const c1 = e.sa === 'r' ? [ax + dx, ay] : e.sa === 'l' ? [ax - dx, ay] : e.sa === 'b' ? [ax, ay + (e.sb === 'b' ? 70 : dy)] : [ax, ay - dy];
    const c2 = e.sb === 'l' ? [bx - dx, by] : e.sb === 'r' ? [bx + dx, by] : e.sb === 't' ? [bx, by - dy] : [bx, by + 70];
    e.d = `M${ax},${ay} C${c1[0]},${c1[1]} ${c2[0]},${c2[1]} ${bx},${by}`;
    const t = 0.5, u = 1 - t;
    e.mx = u * u * u * ax + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t * t * t * bx;
    e.my = u * u * u * ay + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t * t * t * by;
  }
}

// ------------------------------------------------------------------------------------------------
// canvas rendering
// ------------------------------------------------------------------------------------------------
const svg = $('#svg');
let cur = null;           // { viewId, lay }
let vb = { x: 0, y: 0, w: 1000, h: 600 };
let userZoomed = false;
let anim = 0;

function fitBox(b) {
  const r = svg.getBoundingClientRect();
  const W = r.width || 800, H = r.height || 500;
  const s = Math.max(b.w / W, b.h / H);
  const w = W * s, h = H * s;
  return { x: b.x - (w - b.w) / 2, y: b.y - (h - b.h) / 2, w, h };
}
// initial view: fit everything if that stays readable, else zoom to a readable scale around the selection
function readableBox(lay) {
  const full = fitBox(lay.bounds);
  const r = svg.getBoundingClientRect();
  const W = r.width || 800, H = r.height || 500;
  const atRoot = cur && cur.viewId === M().root;
  const minS = W < 520 ? 0.62 : atRoot ? 0.6 : 0.8;
  if (W / full.w >= minS) return full;
  const w = W / minS, h = H / minS, b = lay.bounds;
  const sel = P().sel;
  const it = [...lay.items.values()].find(i => !i.port && i.id && isAnc(i.id, sel));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const cx = it ? it.x + it.w / 2 : b.x + w / 2;
  const cy = it ? it.y + it.h / 2 : b.y + b.h / 2;
  return { x: b.w > w ? clamp(cx - w / 2, b.x, b.x + b.w - w) : b.x + b.w / 2 - w / 2,
           y: b.h > h ? clamp(cy - h / 2, b.y, b.y + b.h - h) : b.y + b.h / 2 - h / 2, w, h };
}
function applyVB() { svg.setAttribute('viewBox', `${vb.x} ${vb.y} ${vb.w} ${vb.h}`); }
function animateVB(to, ms, done) {
  cancelAnimationFrame(anim);
  if (REDUCED || !ms) { vb = { ...to }; applyVB(); done && done(); return; }
  const from = { ...vb }, t0 = performance.now();
  const step = now => {
    const t = Math.min(1, (now - t0) / ms), e = t < 0.5 ? 4 * t * t * t : 1 - ((-2 * t + 2) ** 3) / 2;
    vb = { x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e, w: from.w + (to.w - from.w) * e, h: from.h + (to.h - from.h) * e };
    applyVB();
    if (t < 1) anim = requestAnimationFrame(step); else if (done) done();
  };
  anim = requestAnimationFrame(step);
}
function trunc(s, px, cw) {
  const n = Math.max(3, Math.floor(px / cw));
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
}
function boxMeta(m, n) {
  const bits = [];
  if (n.kind === 'group' && n.rep) bits.push(`×${n.rep}`);
  bits.push(KIND[n.kind] || n.kind);
  if (n.shape && n.shape.length === 2 && !n.slice) bits.push(`${n.shape[1]}→${n.shape[0]}`);
  else if (n.slice) bits.push(`${n.slice.range[1] - n.slice.range[0]} ${n.slice.axis ? 'cols' : 'rows'}`);
  if (n.params && n.kind !== 'linear' && n.kind !== 'qkv' && !n.slice) bits.push(fmtN(n.params));
  if (n.region) bits.push(`${n.region.q[1] - n.region.q[0]}×${n.region.k[1] - n.region.k[0]}`);
  if (n.stream && n.stream !== 'cond') bits.push(n.stream);
  return bits.join(' · ');
}
function drawMatrixAxes(f) {
  const { matrix: mx, g } = f;
  let s = `<g class="maxes"><text class="mt" x="${MX.x}" y="${MX.y - 52}">Attention scores, queries × keys (each head)</text>`;
  mx.parts.forEach((p, i) => {
    const [x, w] = g.xs[i], [y, h] = g.ys[i];
    s += `<text x="${x + w / 2}" y="${MX.y - 26}" text-anchor="middle">${esc(p.name)} keys</text>`;
    s += `<text x="${x + w / 2}" y="${MX.y - 10}" text-anchor="middle" class="n">${p.n.toLocaleString('en-US')}</text>`;
    s += `<text x="${MX.x - 12}" y="${y + h / 2 - 3}" text-anchor="end">${esc(p.name)} queries</text>`;
    s += `<text x="${MX.x - 12}" y="${y + h / 2 + 13}" text-anchor="end" class="n">${p.n.toLocaleString('en-US')}</text>`;
    let acc = 0;
    (p.sub || []).forEach(([lab, n], j) => {
      const fx = x + w * acc / p.n, fy = y + h * acc / p.n, fw = w * n / p.n, fh = h * n / p.n;
      if (j) s += `<line class="sub" x1="${fx}" y1="${MX.y}" x2="${fx}" y2="${MX.y + MX.h}"/><line class="sub" x1="${MX.x}" y1="${fy}" x2="${MX.x + MX.w}" y2="${fy}"/>`;
      s += `<text class="sl" x="${fx + fw / 2}" y="${MX.y + MX.h + 16}" text-anchor="middle">${esc(lab)} ${n}</text>`;
      acc += n;
    });
  });
  const first = mx.parts[0].name, last = mx.parts[mx.parts.length - 1].name;
  const note = mx.parts.length > 1
    ? `Token order as in the code: ${first} first, then ${last}.` + (g.clamped ? ` Bands not to scale: ${mx.parts.map((p, i) => `${p.name} ${(g.raw[i] * 100).toFixed(1)}%`).join(', ')} of the sequence.` : '')
    : 'Only image tokens take part in this attention.';
  s += `<text class="cap" x="${MX.x - 150}" y="${MX.y + MX.h + 40}">${esc(note)}</text></g>`;
  return s;
}
function drawCell(m, it) {
  const n = node(m, it.id);
  const cls = ['box', 'cell', 'k-quad', 'q-' + n.code];
  if (it.dead) cls.push('dead');
  const cx = it.x + it.w / 2, cy = it.y + it.h / 2;
  const r = n.region, sz = `${(r.q[1] - r.q[0]).toLocaleString('en-US')} × ${(r.k[1] - r.k[0]).toLocaleString('en-US')}`;
  const lines = [[n.code, 't']];
  if (it.h >= 60 && it.w >= 90) lines.push([n.title, 'm']);
  if (it.h >= 44) lines.push([it.dead ? 'discarded' : sz, 'm']);
  let s = `<g class="${cls.join(' ')}" data-id="${esc(n.id)}" tabindex="0" role="button" aria-label="${esc(n.title)} block of the attention scores">`;
  s += `<title>${esc(n.title)} — ${esc(sz)}</title>`;
  s += `<rect class="halo" x="${it.x + 3}" y="${it.y + 3}" width="${it.w - 6}" height="${it.h - 6}" opacity="0"/>`;
  s += `<rect class="b" x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}"/>`;
  const y0 = cy - (lines.length - 1) * 9;
  lines.forEach(([t, c], i) => { s += `<text class="${c}" x="${cx}" y="${y0 + i * 18 + 5}" text-anchor="middle">${esc(trunc(t, it.w - 10, c === 't' ? 9 : 6.6))}</text>`; });
  if (it.w > 60 && it.h > 40) s += `<g class="star" data-star="1" transform="translate(${it.x + it.w - 15},${it.y + 15})"><rect x="-13" y="-13" width="26" height="26"/><path d="${STAR}"/></g>`;
  return s + '</g>';
}
// small matrix inside a tall attention box, so the quadrants are visible from the block view
function drawMini(m, n, it, top) {
  const sd = node(m, n.id + '/sdpa');
  const L = sd && sd.layout && m.layouts[sd.layout];
  if (!L || !L.matrix) return '';
  const y0 = top + 16, size = Math.min(it.w - 40, it.y + it.h - 24 - y0);
  if (size < 70) return '';
  const x0 = it.x + (it.w - size) / 2 + 6;
  const g = matrixGeom(L.matrix, x0, y0, size, size, 0.22);
  let s = `<text class="m" x="${x0 - 4}" y="${y0 - 6}">scores: query × key</text>`;
  for (const c of g.cells) {
    s += `<g class="mcell q-${c.code}${c.dead ? ' dead' : ''}" data-reveal="${esc(sd.id + '/' + c.code)}"><title>${esc(c.code)}: open this block of the scores</title>` +
      `<rect x="${c.x}" y="${c.y}" width="${c.w}" height="${c.h}"/>` +
      (c.w > 26 && c.h > 16 ? `<text x="${c.x + c.w / 2}" y="${c.y + c.h / 2 + 4}" text-anchor="middle">${esc(c.code)}</text>` : '') + '</g>';
  }
  return s;
}
const STAR = 'M0,-6.5 L1.9,-2.1 6.5,-2 2.9,1.1 4,5.8 0,3.2 -4,5.8 -2.9,1.1 -6.5,-2 -1.9,-2.1Z';

function drawDiagram(m, view, lay) {
  const parts = [];
  for (const f of lay.frames) {
    if (f.matrix) { parts.push(drawMatrixAxes(f)); continue; }
    parts.push(`<g class="frame"><rect x="${f.x}" y="${f.y}" width="${f.x2 - f.x}" height="${f.y2 - f.y}" rx="10"/>` +
      `<text x="${f.x + 12}" y="${f.y + 19}">${esc(f.label)}</text></g>`);
  }
  for (const e of lay.edges) {
    const A = lay.items.get(e.a), B = lay.items.get(e.b);
    parts.push(`<g class="edge ${e.style}" data-a="${esc(A.id || '')}" data-b="${esc(B.id || '')}"><path d="${e.d}" marker-end="url(#ah-${e.style})"/>` +
      (e.label ? `<text x="${e.mx}" y="${e.my - 5}" text-anchor="middle">${esc(e.label)}</text>` : '') + '</g>');
  }
  for (const it of lay.items.values()) {
    if (it.cell) { parts.push(drawCell(m, it)); continue; }
    if (it.port) {
      parts.push(`<g class="port"><rect x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}" rx="17"/>` +
        `<text x="${it.x + it.w / 2}" y="${it.y + it.h / 2 + 4}" text-anchor="middle">${esc(trunc(it.label, it.w - 14, 6.4))}</text></g>`);
      continue;
    }
    const n = node(m, it.id);
    const L = letter(m, n);
    const nk = kids(m, n).length;
    const cls = ['box', 'k-' + n.kind];
    if (n.kind === 'block' && n.layout) cls.push('v-' + n.layout);
    const tx = it.x + 12 + (L ? 30 : 0);
    const avail = it.w - (tx - it.x) - 26;
    let s = `<g class="${cls.join(' ')}" data-id="${esc(n.id)}" tabindex="0" role="button" aria-label="${esc(n.title + (nk ? ', open' : ''))}">`;
    s += `<title>${esc(n.title)} — ${esc(n.code)}</title>`;
    if (n.kind === 'group') {
      s += `<rect class="stack" x="${it.x + 8}" y="${it.y - 8}" width="${it.w}" height="${it.h}" rx="8"/>`;
      s += `<rect class="stack" x="${it.x + 4}" y="${it.y - 4}" width="${it.w}" height="${it.h}" rx="8"/>`;
    }
    s += `<rect class="halo" x="${it.x - 3}" y="${it.y - 3}" width="${it.w + 6}" height="${it.h + 6}" rx="10" opacity="0"/>`;
    s += `<rect class="b" x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}" rx="${n.kind === 'op' ? 18 : 8}"/>`;
    if (L) s += `<g class="letter"><circle cx="${it.x + 22}" cy="${it.y + it.h / 2}" r="13" fill="var(--${L.toLowerCase()})"/>` +
      `<text x="${it.x + 22}" y="${it.y + it.h / 2 + 4.5}" text-anchor="middle">${L}</text></g>`;
    const tall = it.h > BH + 10;
    const ty = tall ? it.y + 27 : it.y + 23;
    const bt = (n.stream === 'image' || n.stream === 'text') ? n.title.replace(/ \((image|text)\)$/, '') : n.title;
    s += `<text class="t" x="${tx}" y="${ty}">${esc(trunc(bt, avail, 8.2))}</text>`;
    s += `<text class="c" x="${tx}" y="${ty + 18}">${esc(trunc(n.code, avail + 16, 7.4))}</text>`;
    s += `<text class="m" x="${tx}" y="${ty + 35}">${esc(trunc(boxMeta(m, n), it.w - (tx - it.x) - (nk ? 44 : 12), 6.6))}</text>`;
    const mini = tall && n.kind === 'attention' ? drawMini(m, n, it, ty + 46) : '';
    if (mini) s += mini;
    else if (tall && n.desc) {
      const words = n.desc.split(' '), lines = [];
      let line = '';
      for (const w of words) { if ((line + ' ' + w).length * 6.6 > it.w - 24) { lines.push(line); line = w; } else line = line ? line + ' ' + w : w; }
      if (line) lines.push(line);
      const room = Math.floor((it.h - 80) / 16);
      lines.slice(0, room).forEach((l, i) => { s += `<text class="m" x="${it.x + 12}" y="${ty + 58 + i * 16}">${esc(i === room - 1 && lines.length > room ? l + ' …' : l)}</text>`; });
    }
    if (nk) s += `<text class="o" x="${it.x + it.w - 10}" y="${it.y + it.h - 8}" text-anchor="end">${nk} ›</text>`;
    s += `<g class="star" data-star="1" transform="translate(${it.x + it.w - 15},${it.y + 15})"><rect x="-13" y="-13" width="26" height="26"/><path d="${STAR}"/></g>`;
    s += '</g>';
    parts.push(s);
  }
  const marker = (id, color) => `<marker id="ah-${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9z" fill="${color}"/></marker>`;
  return `<defs>${marker('main', 'var(--mute)')}${marker('cond', 'var(--acc)')}${marker('res', 'var(--mute)')}${marker('loop', 'var(--acc)')}</defs><g class="layer">${parts.join('')}</g>`;
}

function renderCanvas(opts = {}) {
  const m = M();
  const viewId = st.mode === 'overview' ? m.root : P().view;
  const view = node(m, viewId);
  const lay = layoutOf(m, view);
  routeEdges(lay);
  cur = { viewId, lay };
  svg.innerHTML = drawDiagram(m, view, lay);
  refreshMarks();
  const target = readableBox(lay);
  userZoomed = false;
  const layer = svg.querySelector('.layer');
  if (opts.enter === 'zoom' && !REDUCED) {
    const c = { x: target.x + target.w / 2, y: target.y + target.h / 2 };
    vb = { x: c.x - target.w * 0.9, y: c.y - target.h * 0.9, w: target.w * 1.8, h: target.h * 1.8 };
    applyVB();
    layer.classList.add('enter');
    requestAnimationFrame(() => layer.classList.remove('enter'));
    animateVB(target, 300);
  } else if (opts.from && lay.items.has(keyOf(opts.from)) && !REDUCED) {
    const it = lay.items.get(keyOf(opts.from));
    vb = fitBox({ x: it.x - 20, y: it.y - 20, w: it.w + 40, h: it.h + 40 });
    applyVB();
    animateVB(target, 340);
    const g = svg.querySelector(`.box[data-id="${cssEsc(opts.from)}"]`);
    if (g) g.classList.add('came');
  } else {
    vb = target;
    applyVB();
  }
  renderMini();
}

function refreshMarks() {
  const m = M(), sel = P().sel;
  const gs = st.groups.filter(g => g.model === st.model);
  const grouped = gs.length ? new Set(gs.flatMap(groupTargets)) : null;
  for (const g of svg.querySelectorAll('.box')) {
    const id = g.dataset.id;
    g.classList.toggle('sel', id === sel);
    g.classList.toggle('onpath', id !== sel && isAnc(id, sel));
    g.classList.toggle('marked', isMarked(st.model, id));
    g.classList.toggle('ingroup', !!grouped && grouped.has(id));
    const halo = g.querySelector('.halo');
    if (halo) halo.setAttribute('opacity', id === sel ? '1' : isAnc(id, sel) ? '0.7' : '0');
  }
  for (const e of svg.querySelectorAll('.edge')) {
    e.classList.toggle('hot', !!sel && (e.dataset.a === sel || e.dataset.b === sel));
  }
  svg.querySelector('.callout')?.remove();
  if (!cur) return;
  // callout for the box that contains a deeper selection
  const holder = [...cur.lay.items.values()].find(it => !it.port && it.id !== sel && isAnc(it.id, sel));
  if (holder) {
    const rest = path(m, sel).filter(n => n.id.length > holder.id.length).map(n => n.title).join(' › ');
    const txt = trunc('Selected inside: ' + rest, 640, 6.9);
    const w = Math.min(660, txt.length * 6.9 + 20);
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('class', 'callout');
    g.innerHTML = `<rect x="${holder.x}" y="${holder.y + holder.h + 8}" width="${w}" height="26" rx="6"/><text x="${holder.x + 10}" y="${holder.y + holder.h + 25}">${esc(txt)}</text>`;
    svg.querySelector('.layer')?.appendChild(g);
  }
}

// minimap: the root diagram with the top-level component that holds the view highlighted
const mini = $('#mini'), minicap = $('#minicap');
function renderMini() {
  const m = M(), view = cur.viewId;
  const mb = document.querySelector('.minibox');
  if (view === m.root || st.mode === 'overview') { mb.style.visibility = 'hidden'; return; }
  mb.style.visibility = '';
  const lay = layoutOf(m, node(m, m.root));
  const b = lay.bounds;
  const top = path(m, view)[1];
  let s = '';
  for (const it of lay.items.values()) {
    if (it.port) continue;
    const on = top && it.id === top.id;
    s += `<g data-id="${esc(it.id)}"><rect class="mb${on ? ' on' : ''}" x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}" rx="10"><title>${esc(node(m, it.id).title)}</title></rect></g>`;
  }
  mini.setAttribute('viewBox', `${b.x} ${b.y} ${b.w} ${b.h}`);
  mini.innerHTML = s;
  mini.style.display = '';
  minicap.hidden = false;
  minicap.textContent = `Inside: ${top ? top.title : ''}`;
}
mini.addEventListener('click', e => {
  const g = e.target.closest('[data-id]');
  if (g) goView(g.dataset.id);
});

// ------------------------------------------------------------------------------------------------
// navigation
// ------------------------------------------------------------------------------------------------
function setMode(mode) {
  st.mode = mode;
  $('#ov').setAttribute('aria-pressed', mode === 'overview' ? 'true' : 'false');
  $('#ov').textContent = mode === 'overview' ? 'Back to detail' : 'Overview';
}
// click on a component: select it; if it has parts, open it
function activate(id) {
  const m = M(), n = node(m, id);
  if (!n) return;
  const wasOverview = st.mode === 'overview';
  P().sel = id;
  if (kids(m, n).length && id !== cur.viewId) {
    const g = svg.querySelector(`.box[data-id="${cssEsc(id)}"]`);
    const it = cur.lay.items.get(keyOf(id));
    if (g) g.classList.add('pulse');
    refreshMarks();
    renderDetail();
    const go = () => { setMode('detail'); P().view = id; save(); renderAll({ enter: 'zoom' }); };
    if (it && !REDUCED && !wasOverview) animateVB(fitBox({ x: it.x - 16, y: it.y - 16, w: it.w + 32, h: it.h + 32 }), 300, go);
    else go();
    return;
  }
  if (wasOverview) { setMode('detail'); P().view = n.parent || m.root; save(); renderAll(); return; }
  save();
  refreshMarks();
  renderDetail();
  renderCrumbs();
  renderTree();
  renderCtx();
  renderResearch();
}
// show a container (keeps the selection)
function goView(id) {
  const m = M();
  let n = node(m, id);
  if (!n) return;
  if (!kids(m, n).length) n = node(m, n.parent);
  const from = cur && st.mode === 'detail' && isAnc(n.id, cur.viewId) && n.id !== cur.viewId
    ? path(m, cur.viewId).find(x => x.parent === n.id)?.id : null;
  setMode('detail');
  P().view = n.id;
  if (!isAnc(n.id, P().sel)) P().sel = n.id;
  save();
  renderAll(from ? { from } : {});
}
function up() {
  const m = M();
  if (st.mode === 'overview') { setMode('detail'); renderAll(); return; }
  const v = node(m, P().view);
  if (v.parent) goView(v.parent);
}
// select from the tree, search or research list: show it in its parent (or open it if it has parts)
function reveal(model, id) {
  if (model !== st.model) switchModel(model, false);
  const m = M(), n = node(m, id);
  if (!n) return;
  setMode('detail');
  P().sel = id;
  // open real containers; show leaves, and projections whose only parts are heads, inside their parent
  P().view = n.kids.length ? id : (n.parent || m.root);
  save();
  renderAll();
}
// replace ancestor `from` with its sibling `to`, keeping the relative path of view and selection
function switchTo(from, to) {
  const m = M(), p = P();
  const map = id => {
    if (!isAnc(from, id)) return null;
    let cand = to + id.slice(from.length);
    while (cand.length > to.length && !node(m, cand)) cand = cand.slice(0, cand.lastIndexOf('/'));
    return cand;
  };
  const ns = map(p.sel), nv = map(p.view);
  if (ns) p.sel = ns;
  if (nv) {
    let v = node(m, nv);
    if (!kids(m, v).length) v = node(m, v.parent);
    p.view = v.id;
  }
  if (!ns && !nv) p.sel = to;
  setMode('detail');
  save();
  renderAll();
}
function siblingStep(dir) {
  const m = M(), p = P();
  const target = p.sel === p.view ? p.view : p.sel;
  const n = node(m, target);
  if (!n || !n.parent) return;
  const sibs = kids(m, node(m, n.parent));
  const i = sibs.indexOf(n.id);
  const j = i + dir;
  if (j < 0 || j >= sibs.length) return;
  if (p.sel === p.view) switchTo(n.id, sibs[j]);
  else { p.sel = sibs[j]; save(); refreshMarks(); renderDetail(); renderCrumbs(); renderTree(); renderCtx(); renderResearch(); }
}
function repeatedAncestor() {
  const m = M();
  return path(m, P().sel).slice().reverse().find(n => { const par = node(m, n.parent); return par && par.kind === 'group' && kids(m, par).length > 1; });
}
function blockStep(dir) {
  const m = M(), a = repeatedAncestor();
  if (!a) return;
  const sibs = kids(m, node(m, a.parent));
  const j = sibs.indexOf(a.id) + dir;
  if (j >= 0 && j < sibs.length) switchTo(a.id, sibs[j]);
}
function switchModel(k, render = true) {
  if (!MODELS[k] || k === st.model) return;
  st.model = k;
  setMode('detail');
  try { history.replaceState(null, '', '#' + k); } catch (e) { /* sandboxed */ }
  save();
  if (render) renderAll();
}

// ------------------------------------------------------------------------------------------------
// panels
// ------------------------------------------------------------------------------------------------
function renderModels() {
  $('#models').innerHTML = ORDER.map(k => `<button role="tab" data-m="${esc(k)}" aria-selected="${k === st.model}">${esc(MODELS[k].title)}</button>`).join('');
}
$('#models').addEventListener('click', e => { const b = e.target.closest('[data-m]'); if (b) switchModel(b.dataset.m); });

function renderCtx() {
  const m = M(), p = P();
  const view = node(m, st.mode === 'overview' ? m.root : p.view);
  const nk = kids(m, view).length;
  let h = `<h1>${esc(st.mode === 'overview' ? m.title + ': whole model' : view.title)}</h1>`;
  h += `<div class="sub">${st.mode === 'overview' ? 'Overview. The dashed outline marks the top-level component that holds your selection.' :
    `<code>${esc(view.code)}</code> · ${nk} parts · ${esc(KIND[view.kind] || view.kind)}${view.params ? ' · ' + fmtN(view.params) + ' parameters' : ''}`}</div>`;
  for (const a of path(m, p.sel)) {
    const par = node(m, a.parent);
    if (!par || par.kind !== 'group') continue;
    const sibs = kids(m, par);
    if (sibs.length < 2) continue;
    const i = sibs.indexOf(a.id);
    h += `<div class="strip"><span class="lbl">${esc(a.title)} <span class="sub">of ${sibs.length}</span></span>` +
      `<button class="nav" data-sw="${esc(a.id)}" data-to="${esc(sibs[i - 1] || '')}" ${i ? '' : 'disabled'} aria-label="Previous">◂</button>` +
      `<span class="ticks">${sibs.map((s, j) => `<button data-sw="${esc(a.id)}" data-to="${esc(s)}" class="${j === i ? 'on' : ''} ${st.research.some(r => r.model === st.model && isAnc(s, r.id)) || st.groups.some(g => g.model === st.model && groupTargets(g).some(t => isAnc(s, t))) ? 'mk' : ''}" title="${esc(node(m, s).title)}" aria-label="${esc(node(m, s).title)}"></button>`).join('')}</span>` +
      `<button class="nav" data-sw="${esc(a.id)}" data-to="${esc(sibs[i + 1] || '')}" ${i < sibs.length - 1 ? '' : 'disabled'} aria-label="Next">▸</button>` +
      `<span class="sub">keys [ and ] keep the same part</span></div>`;
  }
  $('#ctxText').innerHTML = h;
}
$('#ctx').addEventListener('click', e => { const b = e.target.closest('[data-sw]'); if (b && b.dataset.to) switchTo(b.dataset.sw, b.dataset.to); });

function renderCrumbs() {
  const m = M(), p = P();
  const ps = path(m, p.sel);
  let h = `<button class="treebtn" id="treebtn" aria-pressed="${document.body.classList.contains('treeopen')}" title="Show or hide the model tree (T)">Tree</button>`;
  ps.forEach((n, i) => {
    if (i) h += '<span class="sep">›</span>';
    const cls = ['c'];
    if (n.id === p.view && st.mode === 'detail') cls.push('view');
    if (n.id === p.sel) cls.push('sel');
    h += `<button class="${cls.join(' ')}" data-go="${esc(n.id)}">${esc(n.title)}</button>`;
    const par = node(m, n.parent);
    if (par && kids(m, par).length > 1) h += `<button class="sib" data-sibs="${esc(n.id)}" aria-label="Switch ${esc(n.title)} to a sibling">▾</button>`;
  });
  const el = $('#crumbs');
  el.innerHTML = h;
  el.scrollLeft = el.scrollWidth;
}
function toggleTree(force) {
  const on = document.body.classList.toggle('treeopen', force);
  $('#treebtn')?.setAttribute('aria-pressed', String(on));
  if (on) renderTree();
}
let pop = null;
function closePop() { pop?.remove(); pop = null; }
$('#crumbs').addEventListener('click', e => {
  const t = e.target;
  if (t.id === 'treebtn') { toggleTree(); return; }
  const g = t.closest('[data-go]');
  if (g) {
    const m = M(), n = node(m, g.dataset.go);
    if (kids(m, n).length) goView(n.id); else reveal(st.model, n.id);
    return;
  }
  const s = t.closest('[data-sibs]');
  if (s) {
    closePop();
    const m = M(), id = s.dataset.sibs, sibs = kids(m, node(m, node(m, id).parent));
    pop = document.createElement('div');
    pop.className = 'pop';
    pop.innerHTML = sibs.map(x => `<button data-to="${esc(x)}" class="${x === id ? 'on' : ''}">${esc(node(m, x).title)} <span class="mono" style="color:var(--mute)">${esc(node(m, x).code)}</span></button>`).join('');
    document.body.appendChild(pop);
    const r = s.getBoundingClientRect();
    pop.style.left = Math.min(r.left, innerWidth - 260) + 'px';
    pop.style.top = r.bottom + 4 + 'px';
    pop.addEventListener('click', ev => { const b = ev.target.closest('[data-to]'); if (b) { closePop(); if (b.dataset.to !== id) switchTo(id, b.dataset.to); } });
    pop.querySelector('.on')?.scrollIntoView({ block: 'nearest' });
    e.stopPropagation();
  }
});
document.addEventListener('click', e => { if (pop && !pop.contains(e.target)) closePop(); });

function renderDetail() {
  const m = M(), id = P().sel, n = node(m, id);
  if (!n) return;
  const ps = path(m, id);
  const nk = kids(m, n);
  const marked = isMarked(st.model, id);
  const ms = moduleStr(n);
  let h = `<div class="chips"><span class="chip">${esc(KIND[n.kind] || n.kind)}</span>` +
    `<span class="chip ${esc(n.status)}" title="${esc(STATUS_LONG[n.status] || '')}">${esc(STATUS[n.status] || n.status)}</span>` +
    (n.stream ? `<span class="chip">${esc(n.stream === 'cond' ? 'conditioning' : n.stream + ' stream')}</span>` : '') + '</div>';
  h += `<h2>${esc(n.title)}</h2><div class="code">${esc(n.code)}</div>`;
  h += '<div class="acts">' +
    `<button class="primary${marked ? ' on' : ''}" id="dmark">${marked ? '★ Research target (remove)' : '☆ Mark as research target'}</button>` +
    (nk.length && id !== P().view ? '<button id="dopen">Open</button>' : '') +
    (layerAxis(m, id) ? '<button id="dgroup" title="Pick the same part in many layers (G)">Select across layers…</button>' : '') +
    (n.module ? '<button id="dcopy">Copy module path</button>' : '') + '</div>';
  const memberOf = inGroups(st.model, id);
  if (memberOf.length) h += `<p class="ingrp">In group${memberOf.length > 1 ? 's' : ''}: ${memberOf.map(g => `<button class="linkish" data-gedit="${esc(g.gid)}">${esc(g.name)}</button>`).join(', ')}</p>`;
  const where = ps.slice(0, -1).map((a, i) => {
    const par = ps[i - 1];
    const pos = par && par.kind === 'group' ? ` (${kids(m, par).indexOf(a.id) + 1} of ${kids(m, par).length})` : '';
    return `<b>${esc(a.title)}</b>${esc(pos)}`;
  });
  if (where.length) h += `<p class="where">In ${where.join(' › ')}</p>`;
  if (n.desc) h += `<p class="desc">${esc(n.desc)}</p>`;
  if (n.note) h += `<div class="note">${esc(n.note)}</div>`;
  if (n.headOf) {
    const p = node(m, n.headOf);
    if (p.note) h += `<div class="note">${esc(p.note)}</div>`;
  }
  const rows = [];
  if (n.module) rows.push(['Module (diffusers)', `<code>pipe.${esc(ms.comp)}</code>${ms.rest ? ` → <code>${esc(ms.rest)}</code>` : ''}`]);
  if (n.slice) rows.push(['Weight slice', `<code>${esc(ms.weight)}</code>`]);
  if (n.shape) rows.push(['Weight shape', `<code>[${n.shape.map(x => x.toLocaleString('en-US')).join(', ')}]</code>`]);
  if (n.orig) rows.push(['Original checkpoint', `<code>${esc(origStr(m, n))}</code><br><span style="color:var(--mute)">${esc(m.origFile ? m.origFile[0] : '')}</span>`]);
  if (n.params) rows.push(['Parameters', `${n.params.toLocaleString('en-US')} (${fmtN(n.params)})`]);
  if (n.io) rows.push(['Tensor shapes', `${esc(n.io)}<br><span style="color:var(--mute)">at ${esc(m.shapesAt)}</span>`]);
  if (n.region) rows.push(['Score block', `rows ${n.region.q[0]}:${n.region.q[1]} × cols ${n.region.k[0]}:${n.region.k[1]}`]);
  if (n.heads && !n.synthetic) rows.push(['Heads', `${n.heads.n} × ${n.heads.d}, along ${n.heads.axis ? 'input columns' : 'output rows'}`]);
  for (const [k, v] of n.facts || []) rows.push([esc(k), esc(v)]);
  rows.push(['Research id', `<code>${esc(uid(st.model, id))}</code>`]);
  h += `<dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
  if (id === m.root) {
    h += '<h3>How each fact was checked</h3><dl>' + Object.keys(STATUS).map(k => `<dt><span class="chip ${k}">${esc(STATUS[k])}</span></dt><dd>${esc(STATUS_LONG[k])}</dd>`).join('') + '</dl>';
    h += '<h3>Sources</h3><ul class="src">' + (m.sources || []).map(([t, u]) => `<li>${u ? `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>` : esc(t)}</li>`).join('') + '</ul>';
  }
  if (nk.length) {
    h += `<h3>${nk.length} parts</h3><div class="kids">${nk.slice(0, 80).map(k => `<button data-kid="${esc(k)}">${esc(node(m, k).title)}</button>`).join('')}</div>`;
  }
  $('#detail').innerHTML = h;
}
$('#detail').addEventListener('click', e => {
  const t = e.target, m = M(), id = P().sel;
  if (t.id === 'dmark') toggleMark(st.model, id);
  else if (t.id === 'dopen') activate(id);
  else if (t.id === 'dgroup') openGroup(st.model, id);
  else if (t.dataset.gedit) { const g = st.groups.find(x => x.gid === t.dataset.gedit); if (g) openGroup(g.model, g.base, g.gid); }
  else if (t.id === 'dcopy') { const n = node(m, id); copy(n.slice ? moduleStr(n).weight : n.module, 'Module path copied'); }
  else if (t.dataset.kid) reveal(st.model, t.dataset.kid);
});

function renderTree() {
  const m = M(), p = P(), ex = st.expanded[st.model];
  const onPath = new Set(path(m, p.sel).map(n => n.id));
  const out = [];
  const walk = (id, depth) => {
    const n = node(m, id), ks = kids(m, n);
    const open = !!ks.length && (ex.has(id) ? ex.get(id) : (depth === 0 || id === p.view || (onPath.has(id) && id !== p.sel)));
    out.push(`<div class="tr${id === p.sel ? ' sel' : ''}${onPath.has(id) ? ' path' : ''}" role="treeitem" aria-expanded="${ks.length ? open : ''}" data-id="${esc(id)}" style="padding-left:${depth * 13}px">` +
      `<button class="tw" data-tw="${esc(id)}" tabindex="-1" ${ks.length ? '' : 'style="visibility:hidden"'}>${open ? '▾' : '▸'}</button>` +
      `<span class="dot" style="background:${kindColor(n)}"></span><span class="tt" title="${esc(n.code)}">${esc(n.title)}</span>` +
      (isMarked(st.model, id) ? '<span class="st">★</span>' : '') + '</div>');
    if (open) for (const k of ks) walk(k, depth + 1);
  };
  walk(m.root, 0);
  const el = $('#tree');
  if (!document.body.classList.contains('treeopen')) { el.innerHTML = ''; return; }
  el.innerHTML = out.join('');
  el.querySelector('.tr.sel')?.scrollIntoView({ block: 'nearest' });
}
function kindColor(n) {
  return { attention: 'var(--f-att)', mlp: 'var(--f-mlp)', mod: 'var(--f-mod)', norm: 'var(--f-norm)', embed: 'var(--f-emb)', group: 'var(--f-grp)',
    encoder: 'var(--f-enc)', dit: 'var(--strip)', qkv: 'var(--q)', op: 'transparent', block: 'var(--f-blk)', quad: 'var(--f-att)' }[n.kind] || 'var(--f-linear)';
}
$('#tree').addEventListener('click', e => {
  const tw = e.target.closest('[data-tw]');
  const ex = st.expanded[st.model];
  if (tw) {
    const id = tw.dataset.tw;
    const row = tw.closest('.tr');
    ex.set(id, row.getAttribute('aria-expanded') !== 'true');
    renderTree();
    return;
  }
  const r = e.target.closest('.tr');
  if (r) { reveal(st.model, r.dataset.id); if (innerWidth < 1180) toggleTree(false); }
});

function renderResearch() {
  const list = st.research;
  const total = list.length + st.groups.length;
  $('#rcount').textContent = total ? `(${total})` : '';
  if (!total) {
    $('#rlist').innerHTML = '<li><span class="empty">None yet. Use the star on any box, the button in the details panel, or press B.</span></li>';
    return;
  }
  $('#rlist').innerHTML = list.map(r => {
    const e = entry(r.model, r.id);
    const cur = r.model === st.model && r.id === P().sel;
    return `<li class="${cur ? 'cur' : ''}"><button class="go" data-model="${esc(r.model)}" data-id="${esc(r.id)}">${esc(e.title)}<span class="mtag">${esc(e.modelTitle)}</span></button>` +
      `<button class="x" data-rm="${esc(e.uid)}" aria-label="Remove ${esc(e.title)}">×</button>` +
      `<span class="rp">${esc(e.path)}</span>` +
      `<code>${esc(e.weight_slice || (e.module ? e.component + '.' + e.module : (e.op_inside ? e.component + '.' + e.op_inside + ' (op inside)' : '')))}</code></li>`;
  }).join('') + st.groups.map(g => {
    const m = MODELS[g.model], n = node(m, g.base), k = groupTargets(g).length;
    return `<li class="grp"><button class="go" data-gedit="${esc(g.gid)}" title="Edit the layers of this group">▦ ${esc(g.name)}<span class="mtag">${esc(m.title)}</span></button>` +
      `<button class="x" data-grm="${esc(g.gid)}" aria-label="Remove group ${esc(g.name)}">×</button>` +
      `<span class="rp">${esc(n.title)} · ${k} layer${k === 1 ? '' : 's'}: ${esc(rangeStr(g.layers))}</span>${groupStrip(g)}</li>`;
  }).join('');
}
$('#rlist').addEventListener('click', e => {
  const ge = e.target.closest('[data-gedit]');
  if (ge) { const gr = st.groups.find(x => x.gid === ge.dataset.gedit); if (gr) { reveal(gr.model, gr.base); openGroup(gr.model, gr.base, gr.gid); } return; }
  const gx = e.target.closest('[data-grm]');
  if (gx) { st.groups = st.groups.filter(x => x.gid !== gx.dataset.grm); afterGroupsChange(); return; }
  const g = e.target.closest('.go');
  if (g) { reveal(g.dataset.model, g.dataset.id); return; }
  const x = e.target.closest('[data-rm]');
  if (x) {
    const i = st.research.findIndex(r => uid(r.model, r.id) === x.dataset.rm);
    if (i >= 0) { st.research.splice(i, 1); save(); refreshMarks(); renderResearch(); renderDetail(); renderTree(); renderCtx(); }
  }
});
function exportJSON() {
  return JSON.stringify({ targets: st.research.map(r => entry(r.model, r.id)), groups: st.groups.map(groupEntry) }, null, 2);
}
function exportPy() {
  const rows = st.research.map(r => entry(r.model, r.id));
  const py = v => v === null || v === undefined ? 'None' : JSON.stringify(v);
  let s = '# Research targets exported from the architecture explorer.\n' +
    '# component: attribute of the diffusers pipeline (pipe.transformer, pipe.text_encoder, ...)\n' +
    '# module: name in getattr(pipe, component).named_modules(); weight_slice: rows/cols of that weight\n' +
    '# op_inside: parameter-free step inside that module (hook the module and recompute)\n' +
    '# region: [start, end) query rows and key columns of the attention score matrix (token index)\n' +
    'TARGETS = [\n';
  for (const e of rows) {
    s += `    dict(model=${py(e.model)}, component=${py(e.component)}, module=${py(e.module)}, weight_slice=${py(e.weight_slice)},\n` +
      `         op_inside=${py(e.op_inside)}, original=${py(e.original)},` + (e.region ? ` region=dict(query_rows=${py(e.region.query_rows)}, key_cols=${py(e.region.key_cols)}),` : '') +
      `\n         title=${py(e.title)}, path=${py(e.path)}),\n`;
  }
  s += ']\n';
  if (st.groups.length) {
    s += '\n# GROUPS: the same part in several layers. layers index the blocks in order (layer_axis).\n' +
      '# modules[i] belongs to layers[i]; if op_inside, each module contains the op (hook it and recompute).\n' +
      'GROUPS = {\n';
    for (const g of st.groups.map(groupEntry)) {
      s += `    ${py(g.name)}: dict(model=${py(g.model)}, component=${py(g.component)}, part=${py(g.part)}, explorer_part=${py(g.explorer_part)},\n` +
        `        layer_axis=${py(g.layer_axis)}, layers=${py(g.layers)}, op_inside=${g.op_inside ? 'True' : 'False'},\n` +
        `        modules=${py(g.modules)},\n` +
        (g.weight_slice ? `        weight_slice=${py(g.weight_slice)},\n` : '') +
        (g.region ? `        region=dict(query_rows=${py(g.region.query_rows)}, key_cols=${py(g.region.key_cols)}),\n` : '') +
        '    ),\n';
    }
    s += '}\n';
  }
  s += '\n' +
    'def resolve(pipe, t):\n' +
    '    """Return the nn.Module for a target (or the module that contains an op)."""\n' +
    '    mods = dict(getattr(pipe, t["component"]).named_modules())\n' +
    '    return mods[t["module"] or t["op_inside"]]\n';
  if (st.groups.length) s += '\n\n' +
    'def resolve_group(pipe, g):\n' +
    '    """Return [(layer, nn.Module)] for a group."""\n' +
    '    mods = dict(getattr(pipe, g["component"]).named_modules())\n' +
    '    return [(l, mods[name]) for l, name in zip(g["layers"], g["modules"])]\n';
  return s;
}
let toastT = 0;
function toast(msg) {
  let t = $('.toast');
  if (!t) { t = document.createElement('div'); t.className = 'toast'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
  t.textContent = msg;
  clearTimeout(toastT);
  toastT = setTimeout(() => t.remove(), 1800);
}
function copy(text, msg) {
  const fallback = () => {
    const box = document.createElement('div');
    box.className = 'copybox';
    box.innerHTML = '<b>Copy this text (Ctrl/Cmd+C)</b><textarea readonly></textarea><button>Close</button>';
    box.querySelector('textarea').value = text;
    box.querySelector('button').onclick = () => box.remove();
    document.body.appendChild(box);
    box.querySelector('textarea').select();
  };
  try {
    navigator.clipboard.writeText(text).then(() => toast(msg), fallback);
  } catch (e) { fallback(); }
}
const nTargets = () => st.research.length + st.groups.length;
const copiedMsg = kind => `Copied ${st.research.length} targets${st.groups.length ? ` and ${st.groups.length} groups` : ''} as ${kind}`;
$('#cpjson').addEventListener('click', () => nTargets() ? copy(exportJSON(), copiedMsg('JSON')) : toast('No research targets yet'));
$('#cppy').addEventListener('click', () => nTargets() ? copy(exportPy(), copiedMsg('Python')) : toast('No research targets yet'));
let clrT = 0;
$('#clr').addEventListener('click', e => {
  const b = e.currentTarget;
  if (!nTargets()) return;
  if (b.dataset.armed) {
    st.research = []; st.groups = []; save(); refreshMarks(); renderResearch(); renderDetail(); renderTree(); renderCtx();
    b.textContent = 'Clear'; delete b.dataset.armed;
  } else {
    b.dataset.armed = '1'; b.textContent = 'Confirm clear';
    clearTimeout(clrT);
    clrT = setTimeout(() => { b.textContent = 'Clear'; delete b.dataset.armed; }, 3000);
  }
});

// ------------------------------------------------------------------------------------------------
// search
// ------------------------------------------------------------------------------------------------
const hay = {};
function index(k) {
  if (hay[k]) return hay[k];
  const m = MODELS[k];
  hay[k] = m.nodes.filter(n => n.parent).map(n => {
    const ps = path(m, n.id).slice(1);
    return { id: n.id, depth: ps.length, t: (n.title + ' ' + n.code).toLowerCase(),
      all: (ps.map(x => x.title + ' ' + x.code).join(' ') + ' ' + (n.module || '') + ' ' + (n.orig ? n.orig.key : '')).toLowerCase() };
  });
  return hay[k];
}
let hits = [], hitI = 0;
function search(q) {
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return [];
  const out = [];
  for (const r of index(st.model)) {
    if (!terms.every(t => r.all.includes(t))) continue;
    const score = terms.filter(t => r.t.includes(t)).length * 10 - r.depth * 0.5;
    out.push({ r, score });
  }
  out.sort((a, b) => b.score - a.score);
  return out.slice(0, 50).map(x => x.r.id);
}
function renderHits() {
  const m = M(), box = $('#results');
  if (!hits.length) { box.innerHTML = $('#q').value.trim() ? '<button disabled>No match in ' + esc(m.title) + '</button>' : ''; box.hidden = !$('#q').value.trim(); return; }
  box.innerHTML = hits.map((id, i) => {
    const n = node(m, id);
    return `<button data-id="${esc(id)}" class="${i === hitI ? 'on' : ''}">${esc(n.title)} <span class="mono" style="color:var(--mute)">${esc(n.code)}</span><small>${esc(path(m, id).slice(1, -1).map(x => x.title).join(' › '))}</small></button>`;
  }).join('');
  box.hidden = false;
}
let qT = 0;
$('#q').addEventListener('input', e => { clearTimeout(qT); qT = setTimeout(() => { hits = search(e.target.value); hitI = 0; renderHits(); }, 90); });
$('#q').addEventListener('keydown', e => {
  if (e.key === 'ArrowDown') { hitI = Math.min(hits.length - 1, hitI + 1); renderHits(); e.preventDefault(); }
  else if (e.key === 'ArrowUp') { hitI = Math.max(0, hitI - 1); renderHits(); e.preventDefault(); }
  else if (e.key === 'Enter') { if (hits[hitI]) { reveal(st.model, hits[hitI]); $('#results').hidden = true; e.target.blur(); } }
  else if (e.key === 'Escape') { $('#results').hidden = true; e.target.blur(); }
});
$('#results').addEventListener('click', e => { const b = e.target.closest('[data-id]'); if (b) { reveal(st.model, b.dataset.id); $('#results').hidden = true; } });
document.addEventListener('click', e => { if (!e.target.closest('.search')) $('#results').hidden = true; });

// ------------------------------------------------------------------------------------------------
// canvas interaction: click, pan, zoom, keys
// ------------------------------------------------------------------------------------------------
let drag = null;
svg.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  drag = { x: e.clientX, y: e.clientY, vb: { ...vb }, moved: false, id: e.pointerId };
});
svg.addEventListener('pointermove', e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) < 5) return;
  if (!drag.moved) { drag.moved = true; svg.classList.add('panning'); try { svg.setPointerCapture(drag.id); } catch (err) { /* ignore */ } }
  const r = svg.getBoundingClientRect();
  vb = { ...drag.vb, x: drag.vb.x - dx * drag.vb.w / r.width, y: drag.vb.y - dy * drag.vb.h / r.height };
  userZoomed = true;
  applyVB();
});
const endDrag = () => { svg.classList.remove('panning'); setTimeout(() => { drag = null; }, 0); };
svg.addEventListener('pointerup', endDrag);
svg.addEventListener('pointercancel', endDrag);
svg.addEventListener('click', e => {
  if (drag && drag.moved) return;
  const g = e.target.closest('.box');
  if (!g) return;
  const rv = e.target.closest('[data-reveal]');
  if (rv) { reveal(st.model, rv.dataset.reveal); return; }
  if (e.target.closest('[data-star]')) { toggleMark(st.model, g.dataset.id); return; }
  activate(g.dataset.id);
});
svg.addEventListener('keydown', e => {
  const g = e.target.closest && e.target.closest('.box');
  if (g && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); e.stopPropagation(); activate(g.dataset.id); }
});
function zoomAt(f, cx, cy) {
  const r = svg.getBoundingClientRect();
  const px = vb.x + (cx - r.left) / r.width * vb.w, py = vb.y + (cy - r.top) / r.height * vb.h;
  const w = Math.min(Math.max(vb.w * f, 200), 40000), s = w / vb.w;
  vb = { x: px - (px - vb.x) * s, y: py - (py - vb.y) * s, w, h: vb.h * s };
  userZoomed = true;
  applyVB();
}
svg.addEventListener('wheel', e => { e.preventDefault(); zoomAt(Math.exp(e.deltaY * 0.0015), e.clientX, e.clientY); }, { passive: false });
$('#zin').addEventListener('click', () => { const r = svg.getBoundingClientRect(); zoomAt(0.8, r.left + r.width / 2, r.top + r.height / 2); });
$('#zout').addEventListener('click', () => { const r = svg.getBoundingClientRect(); zoomAt(1.25, r.left + r.width / 2, r.top + r.height / 2); });
$('#fit').addEventListener('click', () => { if (cur) { userZoomed = false; animateVB(fitBox(cur.lay.bounds), 250); } });
$('#up').addEventListener('click', up);
$('#ov').addEventListener('click', () => { setMode(st.mode === 'overview' ? 'detail' : 'overview'); renderAll(); });
document.addEventListener('keydown', e => {
  if (dlg) { if (e.key === 'Escape') closeGroup(); return; }
  if (e.target.closest && e.target.closest('input, textarea')) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key;
  if (k === 'Escape' || k === 'Backspace') { if (pop) closePop(); else up(); e.preventDefault(); }
  else if (k === 'ArrowRight' || k === 'ArrowDown') { siblingStep(1); e.preventDefault(); }
  else if (k === 'ArrowLeft' || k === 'ArrowUp') { siblingStep(-1); e.preventDefault(); }
  else if (k === ']') blockStep(1);
  else if (k === '[') blockStep(-1);
  else if (k === 'Enter' && !(e.target.closest && e.target.closest('button,.box'))) { const m = M(), p = P(); if (kids(m, node(m, p.sel)).length && p.sel !== p.view) activate(p.sel); }
  else if (k === 'b' || k === 'B') toggleMark(st.model, P().sel);
  else if (k === 'g' || k === 'G') { if (layerAxis(M(), P().sel)) openGroup(st.model, P().sel); }
  else if (k === 'o' || k === 'O') { setMode(st.mode === 'overview' ? 'detail' : 'overview'); renderAll(); }
  else if (k === 'f' || k === 'F') $('#fit').click();
  else if (k === 't' || k === 'T') toggleTree();
  else if (k === '/') { $('#q').focus(); e.preventDefault(); }
});
if (window.ResizeObserver) {
  const ro = new ResizeObserver(() => { if (cur && !userZoomed) { vb = readableBox(cur.lay); applyVB(); } });
  ro.observe(svg);
}
window.addEventListener('hashchange', () => { const h = location.hash.slice(1); if (MODELS[h] && h !== st.model) switchModel(h); });

// ------------------------------------------------------------------------------------------------
function renderAll(opts) {
  renderModels();
  renderCanvas(opts);
  renderCtx();
  renderCrumbs();
  renderDetail();
  renderTree();
  renderResearch();
}
function start(d) {
  $('#loading')?.remove();
  if (!ORDER.length) { document.body.insertAdjacentHTML('beforeend', '<p style="padding:20px">No architecture data found (data/*.js).</p>'); return; }
  load(d);
  setMode('detail');
  if (innerWidth >= 1700) document.body.classList.add('treeopen');
  renderAll();
  window.claude?.hot?.snapshot?.(() => ({ model: st.model, per: st.per, research: st.research, groups: st.groups }));
}
const hot = window.claude?.hot;
if (hot && hot.ready) hot.ready(start); else start(hot?.data ?? {});
window.__archx = { layerAxis, groupTargets, openGroup, closeGroup, parseRange, rangeStr, groupEntry, st, MODELS, node, kids, path, activate, goView, reveal, switchTo, switchModel, siblingStep, blockStep, toggleMark, exportJSON, exportPy, search, up, layoutOf, entry };
}

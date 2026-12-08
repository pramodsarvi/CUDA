/* CUDA Visual Handbook — tiny shared helpers. Plain JS, no dependencies. */
const HB = (() => {
  const LV = {
    host:{nm:'Host RAM',ds:'CPU memory, reached over PCIe',bw:'~25 GB/s',c:'var(--host)',cb:'var(--host-bg)'},
    hbm: {nm:'Global (HBM/GDDR)',ds:'Device DRAM — every thread can see it, ~400-800 cycle latency',bw:'~0.25–3 TB/s',c:'var(--hbm)',cb:'var(--hbm-bg)'},
    l2:  {nm:'L2 cache',ds:'Shared by all SMs, caches global traffic',bw:'~2–5 TB/s',c:'var(--l2)',cb:'var(--l2-bg)'},
    smem:{nm:'Shared mem / L1',ds:'On-chip per SM, shared by one block, 32 banks, ~30 cycles',bw:'~10+ TB/s agg.',c:'var(--smem)',cb:'var(--smem-bg)'},
    reg: {nm:'Registers',ds:'Private to each thread, 1 cycle',bw:'fastest',c:'var(--reg)',cb:'var(--reg-bg)'},
  };
  /** Render the memory hierarchy into `el`, highlighting levels in `used` (e.g. ['hbm','smem','reg']). notes: {lvl: text} overrides descriptions. */
  function hierarchy(el, used = [], notes = {}) {
    if (typeof el === 'string') el = document.querySelector(el);
    el.classList.add('mh');
    el.innerHTML = ['host','hbm','l2','smem','reg'].map(k => {
      const v = LV[k], on = used.includes(k);
      return `<div class="lvl ${on?'on':'dim'}" style="--c:${v.c};--cb:${v.cb}"><div class="nm">${v.nm}</div><div class="ds">${notes[k]||v.ds}</div><div class="bw">${v.bw}</div></div>`;
    }).join('');
  }
  /** Step player: steps = [{title, text, apply(i)}]; returns controller. */
  function stepper(root, steps, onStep) {
    if (typeof root === 'string') root = document.querySelector(root);
    let i = 0, timer = null;
    root.innerHTML = `<div class="controls"><button data-a="prev">◀ Prev</button><button class="primary" data-a="play">▶ Play</button><button data-a="next">Next ▶</button><span style="color:var(--mute);font:12px var(--mono)" data-r="pos"></span></div><div data-r="txt" style="min-height:3em;color:#c3cdd9"></div>`;
    const pos = root.querySelector('[data-r=pos]'), txt = root.querySelector('[data-r=txt]'), play = root.querySelector('[data-a=play]');
    const show = () => { pos.textContent = `step ${i+1} / ${steps.length}`; txt.innerHTML = `<b>${steps[i].title}</b> — ${steps[i].text}`; onStep && onStep(i, steps[i]); };
    const go = d => { i = Math.max(0, Math.min(steps.length-1, i+d)); show(); };
    root.addEventListener('click', e => { const a = e.target.dataset.a; if (!a) return;
      if (a==='prev') go(-1); if (a==='next') go(1);
      if (a==='play') { if (timer) { clearInterval(timer); timer=null; play.textContent='▶ Play'; }
        else { if (i===steps.length-1) i=-1; play.textContent='❚❚ Pause'; timer=setInterval(()=>{ if(i>=steps.length-1){clearInterval(timer);timer=null;play.textContent='▶ Play';} else go(1); },1400);} } });
    show(); return { go, get i(){return i;} };
  }
  /** Load results/results.tsv + this folder's log and render real GPU output into `el`. path = repo-relative folder, e.g. '004-Reduction-Sum'. */
  async function realRun(el, path, depth = 1) {
    if (typeof el === 'string') el = document.querySelector(el);
    const up = '../'.repeat(depth);
    try {
      const tsv = await (await fetch(up + 'results/results.tsv')).text();
      const rows = tsv.trim().split('\n').slice(1).map(l => l.split('\t')).filter(r => r[2].includes('/' + path + '/'));
      if (!rows.length) throw 0;
      let html = rows.map(r => `<span class="${r[0]==='PASS'?'pass':''}">${r[0]}</span>  ${r[2].replace('./','')}  (${r[3]}s)`).join('\n');
      const log = await fetch(up + 'results/logs/' + rows[0][2].replace('./','').replaceAll('/','_') + '.log');
      if (log.ok) html += '\n\n' + (await log.text()).slice(0, 4000).replace(/</g,'&lt;');
      el.innerHTML = html;
    } catch { el.textContent = 'Run results appear here when served over HTTP from the repo root (make serve) after make all.'; }
  }
  return { hierarchy, stepper, realRun, LV };
})();

/* ---------- HB.journey: raw matrix -> HBM bytes -> shared tile -> registers -> output ----------
 HB.journey(el, {
   mats: [{name:'A', rows:8, cols:8, elt:4}],           // input matrices/vectors (small display sizes); elt = bytes/element
   out:  {name:'C', rows:8, cols:8},                     // output (optional)
   smem: {A:16, B:16},                                   // shared-memory slots per matrix (omit a key = that matrix bypasses smem)
   banks: 32,                                            // bank count to colour/label (default 32)
   steps: [ { text:'...', load:{A:[[r,c],...]}, use:{A:[[r,c],...]}, regs:'acc += ...', write:[[r,c]] } ]
 })
 load = cells copied HBM -> shared (or HBM -> registers when the matrix has no smem buffer)
 use  = cells read from shared memory into registers for compute;  write = output cells stored to HBM
*/
HB.journey = function (el, cfg) {
  if (typeof el === 'string') el = document.querySelector(el);
  const banks = cfg.banks || 32, mats = cfg.mats || [], out = cfg.out, smem = cfg.smem || {};
  const slot = {}; mats.forEach(m => slot[m.name] = new Map());
  const cells = (n, cls, extra = '') => Array.from({ length: n }, (_, i) => `<div class="c ${cls}" ${extra} data-i="${i}"></div>`).join('');
  const matPanel = mats.map(m => `<div class="lab">${m.name}  [${m.rows}×${m.cols}] row-major</div><div class="g" data-m="${m.name}" style="grid-template-columns:repeat(${m.cols},minmax(0,1fr))">${cells(m.rows*m.cols,'')}</div>`).join('')
    + (out ? `<div class="lab">${out.name}  [${out.rows}×${out.cols}] output</div><div class="g" data-o style="grid-template-columns:repeat(${out.cols},minmax(0,1fr))">${cells(out.rows*out.cols,'')}</div>` : '');
  const hbmPanel = mats.map(m => { const n = m.rows*m.cols, e = m.elt||4, per = Math.max(1, 32/e);
    let s = ''; for (let i = 0; i < n; i++) { if (i && i % per === 0) s += ''; s += `<div class="c" data-i="${i}" title="${m.name}[${Math.floor(i/m.cols)}][${i%m.cols}] @ byte ${i*e}">${i}</div>`; }
    return `<div class="lab">${m.name}: addr = (r·${m.cols}+c)·${e}B</div><div class="strip" data-h="${m.name}">${s}</div>`; }).join('');
  const smPanel = Object.keys(smem).length ? Object.entries(smem).map(([k, n]) =>
      `<div class="lab">${k}_s[${n}]  (bank = slot mod ${banks})</div><div class="g" data-s="${k}" style="grid-template-columns:repeat(${Math.min(n, 8)},minmax(0,1fr))">${Array.from({length:n},(_,i)=>`<div class="c" data-i="${i}" title="bank ${i%banks}">b${i%banks}</div>`).join('')}</div>`).join('')
    : `<div class="lab">This kernel keeps no shared-memory tile: loads go HBM → L2/L1 → registers.</div>`;
  el.classList.add('jr');
  el.innerHTML = `<div class="pn m"><h4>1 · Matrix (logical)</h4>${matPanel}</div>
    <div class="pn h"><h4>2 · Global memory (HBM)</h4>${hbmPanel}<div class="stat" data-r="hs"></div></div>
    <div class="pn s"><h4>3 · Shared memory (on-chip)</h4>${smPanel}<div class="stat" data-r="ss"></div></div>
    <div class="pn r"><h4>4 · Registers → compute</h4><div class="regs" data-r="rg"></div><div class="stat" data-r="ws"></div></div>`;
  const q = s => el.querySelector(s);
  function paint(i) {
    el.querySelectorAll('.c').forEach(c => c.classList.remove('on', 'rd', 'out'));
    let hb = 0, sb = 0, wb = 0;
    for (let k = 0; k <= i; k++) { const st = cfg.steps[k]; // cumulative outputs, current-step highlights
      (st.write || []).forEach(([r, c]) => { const o = q(`[data-o] [data-i="${r*out.cols+c}"]`); o && o.classList.add('out'); });
      if (k === i) {
        Object.entries(st.load || {}).forEach(([m, list]) => { const M = mats.find(x => x.name === m); if (!M) return;
          list.forEach(([r, c]) => { const idx = r*M.cols + c; hb += M.elt||4;
            q(`[data-m="${m}"] [data-i="${idx}"]`)?.classList.add('on'); q(`[data-h="${m}"] [data-i="${idx}"]`)?.classList.add('on');
            if (smem[m] != null) { const mp = slot[m]; if (!mp.has(idx)) mp.set(idx, mp.size % smem[m]); q(`[data-s="${m}"] [data-i="${mp.get(idx)}"]`)?.classList.add('on'); } }); });
        Object.entries(st.use || {}).forEach(([m, list]) => { const M = mats.find(x => x.name === m); if (!M) return;
          list.forEach(([r, c]) => { const idx = r*M.cols + c; sb += M.elt||4; q(`[data-m="${m}"] [data-i="${idx}"]`)?.classList.add('rd');
            const s = slot[m]?.get(idx); if (s != null) q(`[data-s="${m}"] [data-i="${s}"]`)?.classList.add('rd'); }); });
        wb = (st.write || []).length * 4;
        q('[data-r=rg]').textContent = st.regs || '';
      }
    }
    q('[data-r=hs]').textContent = hb ? `this step: ${hb} B read from HBM` : '';
    q('[data-r=ss]').textContent = sb ? `this step: ${sb} B read from shared/L1` : '';
    q('[data-r=ws]').textContent = wb ? `${wb} B written back to HBM` : '';
  }
  // pre-assign smem slots in step order so slots are stable when stepping backwards
  cfg.steps.forEach(st => Object.entries(st.load || {}).forEach(([m, list]) => { const M = mats.find(x => x.name === m); if (!M || smem[m] == null) return;
    list.forEach(([r, c]) => { const idx = r*M.cols + c, mp = slot[m]; if (!mp.has(idx)) mp.set(idx, mp.size % smem[m]); }); }));
  const ctl = document.createElement('div'); el.parentNode.insertBefore(ctl, el);
  return HB.stepper(ctl, cfg.steps.map(s => ({ title: s.title || '', text: s.text || '' })), i => paint(i));
};
/* helpers to build cell lists */
HB.rect = (r0, c0, h, w) => { const a = []; for (let r = r0; r < r0+h; r++) for (let c = c0; c < c0+w; c++) a.push([r, c]); return a; };
HB.row = (r, c0, w) => HB.rect(r, c0, 1, w); HB.col = (c, r0, h) => HB.rect(r0, c, h, 1);

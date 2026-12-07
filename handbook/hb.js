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

/* Glossary: filter as you type over terms and definitions, with matches marked, letter groups
   hidden when empty, and the query kept in the address (#q=…). */
{
const {$, nf, lang} = window.G;
const RU = lang === 'ru';
const plural = n => { const a = n % 10, b = n % 100; return a === 1 && b !== 11 ? 'термин' : a >= 2 && a <= 4 && (b < 12 || b > 14) ? 'термина' : 'терминов'; };
const S = RU ? {all: n => `${nf(n)} ${plural(n)}`, some: (k, n) => `${nf(k)} из ${nf(n)}`} : {all: n => `${nf(n)} terms`, some: (k, n) => `${nf(k)} of ${nf(n)}`};
const q = $('gQ'), N = $('gN'), E = $('gE');
const norm = s => s.toLowerCase().replace(/ё/g, 'е').trim();
const items = [...document.querySelectorAll('.ge')].map(el => {
  const dt = el.querySelector('dt'), p = el.querySelector('dd p');
  return {el, dt, p, dtH: dt.innerHTML, pH: p.innerHTML, text: norm(dt.textContent + ' ' + p.textContent)};
});
const groups = [...document.querySelectorAll('.gl')];
const rx = s => new RegExp('(' + s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/е/g, '[её]') + ')', 'gi');
/* mark matches in text nodes only, so tags and entities stay intact */
const mark = (h, r) => h.replace(/(^|>)([^<]+)/g, (m, a, t) => a + t.replace(r, '<mark>$1</mark>'));
function run() {
  const words = norm(q.value).split(/\s+/).filter(Boolean);
  let k = 0;
  items.forEach(it => {
    const hit = words.every(w => it.text.includes(w));
    it.el.hidden = !hit; if (hit) k++;
    if (hit && words.length) { const r = rx(words.slice().sort((a, b) => b.length - a.length).join('|')); it.dt.innerHTML = mark(it.dtH, r); it.p.innerHTML = mark(it.pH, r); }
    else { it.dt.innerHTML = it.dtH; it.p.innerHTML = it.pH; }
  });
  groups.forEach(g => { g.hidden = !g.querySelector('.ge:not([hidden])'); });
  N.textContent = words.length ? S.some(k, items.length) : S.all(items.length);
  E.hidden = k > 0;
  const h = words.length ? '#q=' + encodeURIComponent(q.value.trim()) : '';
  if (location.hash.startsWith('#q=') || h) history.replaceState(null, '', h || location.pathname);
}
q.addEventListener('input', run);
q.addEventListener('keydown', e => { if (e.key === 'Escape') { q.value = ''; run(); } });
if (location.hash.startsWith('#q=')) q.value = decodeURIComponent(location.hash.slice(3));
run();
/* a link to #g-<term> or a letter must not land on a filtered-out entry */
window.addEventListener('hashchange', () => { if (/^#[gl]-/.test(location.hash) && q.value) { q.value = ''; run(); document.querySelector(location.hash)?.scrollIntoView(); } });
}

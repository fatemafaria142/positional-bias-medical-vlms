"""MICCAI vision-language papers for the RQ Explorer: one overview page and one page per topic, in the style of the RQ pages.
The paper list is site/data/miccai_vlm_papers.json (one paper per line). Each paper's field "k" is the key of its topic below."""
import html, json, re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "miccai_vlm_papers.json"

TOPICS = [
    ("report-generation", "Report generation", "Can a model write a correct medical report from a scan?"),
    ("vqa-reasoning", "Question answering and reasoning", "Can a model answer questions about an image and reason step by step?"),
    ("pretraining", "Image-text pretraining", "How can a model learn from images paired with reports?"),
    ("adaptation", "Few-shot, prompt learning and adaptation", "How can an existing vision-language model be adapted to a new task with little data?"),
    ("text-guided-segmentation", "Text-guided segmentation", "Can words tell a model which organ or lesion to segment?"),
    ("grounding", "Grounding and localization", "Can a model point to the place in the image that the words describe?"),
    ("trust", "Trust, safety and explainability", "When is a vision-language model wrong, biased or overconfident, and can we detect it?"),
    ("benchmarks", "Benchmarks and datasets", "How good are current vision-language models, and what data can test them?"),
    ("diagnosis", "Diagnosis and prognosis", "Does adding language improve the prediction of a disease or outcome?"),
    ("agents-retrieval", "Agents and retrieval", "Can a vision-language model use tools, memory or retrieved cases to decide better?"),
    ("surgery", "Surgery and surgical video", "Can a vision-language model understand and guide what happens during surgery?"),
    ("generation", "Text-to-image generation", "Can text control how a medical image is created, edited or restored?"),
]

esc = html.escape
BTN = "rounded-lg border-2 border-black bg-white px-3 py-1.5 text-sm font-extrabold text-black hover:border-brand hover:text-brand"
FIELD = "rounded-lg border-2 border-black bg-white px-3 py-2 text-base font-semibold text-black placeholder-black focus:outline-none focus:border-brand"


def bibtex(p):
    key = re.sub(r"[^A-Za-z]", "", p["au"][0].split(",")[0]) if p["au"] else "miccai"
    doi = f"  doi = {{{p['doi'].replace('https://doi.org/', '')}}},\n" if p["doi"] else ""
    return (f"@inproceedings{{{key}{p['y']}_{p['id'].split('-')[1]},\n  author = {{{' and '.join(p['au'])}}},\n  title = {{{{{p['t']}}}}},\n"
            f"  booktitle = {{Medical Image Computing and Computer Assisted Intervention -- MICCAI {p['y']}}},\n  year = {{{p['y']}}},\n{doi}  url = {{{p['pdf']}}}\n}}")


def link(url, text):
    if not url or not re.match(r"https?://", url):
        return ""
    return f'<a class="font-extrabold text-black underline decoration-2 hover:text-brand" href="{esc(url)}" target="_blank" rel="noopener">{text}</a>'


def paper_card(p, topic=""):
    names = [" ".join(reversed(a.split(", "))) for a in p["au"]]
    who = ", ".join(names[:4]) + (" and others" if len(names) > 4 else "")
    text = " ".join([p["t"], " ".join(names), p["s"], p["ar"], topic]).lower()
    near = '<span class="rounded-full bg-brand px-3 py-0.5 text-xs font-extrabold text-white">Close to this project</span>' if p["near"] else ""
    label = f'<span class="rounded-full border-2 border-black px-3 py-0.5 text-xs font-extrabold text-black">{esc(topic)}</span>' if topic else ""
    row = "\t".join([p["t"], str(p["y"]), p["ar"], p["pdf"], p["code"] or ""])
    return f"""<div class="paper rounded-2xl border-2 border-black bg-white p-5" data-year="{p['y']}" data-text="{esc(text)}" data-row="{esc(row)}">
<div class="mb-2 flex flex-wrap gap-2"><span class="rounded-full bg-black px-3 py-0.5 text-xs font-extrabold text-white">MICCAI {p['y']}</span><span class="rounded-full border-2 border-black px-3 py-0.5 text-xs font-extrabold text-black">{esc(p['ar'])}</span>{label}{near}</div>
<h3 class="text-lg font-extrabold leading-snug text-black"><a class="hover:text-brand" href="{esc(p['pdf'])}" target="_blank" rel="noopener">{esc(p['t'])}</a></h3>
<p class="mt-1 text-sm font-semibold text-black">{esc(who)}</p>
<p class="mt-2 text-base leading-relaxed text-black">{esc(p['s'])}</p>
<div class="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">{link(p['pdf'], 'PDF')}{link(p['page'], 'Abstract and reviews')}{link(p['doi'], 'Springer')}{link(p['code'], 'Code')}<button class="{BTN}" data-bib="{esc(bibtex(p))}">Copy BibTeX</button></div></div>"""


def heading(kicker, title, intro):
    return (f'<p class="text-sm font-extrabold uppercase tracking-wide text-brand">{esc(kicker)}</p><h1 class="mt-2 text-3xl font-extrabold leading-tight text-black sm:text-4xl">{esc(title)}</h1>'
            f'<p class="mt-4 max-w-3xl text-lg font-semibold leading-relaxed text-black">{intro}</p>')


def topic_page(i, papers):
    key, name, question = TOPICS[i]
    mine = sorted((p for p in papers if p["k"] == key), key=lambda p: (-p["y"], not p["near"], p["t"].lower()))
    c = {y: sum(p["y"] == y for p in mine) for y in (2025, 2026)}
    parts = "".join(f'<div class="yeargroup"><h2 class="mt-10 border-b-4 border-black pb-2 text-2xl font-extrabold text-black">MICCAI {y}</h2><div class="mt-5 space-y-5">'
                    + "".join(paper_card(p) for p in mine if p["y"] == y) + "</div></div>" for y in (2026, 2025) if c[y])
    return f"""<section class="not-prose" id="papers">{heading(f"Topic {i + 1}, {name}", question, f"{len(mine)} papers, {c[2026]} from MICCAI 2026 and {c[2025]} from MICCAI 2025. Each title opens the free PDF.")}
<div class="mt-6 flex flex-wrap items-center gap-3"><input id="paper-q" type="search" aria-label="Filter these papers" placeholder="Filter these papers" class="{FIELD} w-full sm:w-72">
<select id="paper-y" aria-label="Year" class="{FIELD}"><option value="">Both years</option><option>2026</option><option>2025</option></select>
<button id="paper-copy" class="{BTN} py-2">Copy this list</button><span id="paper-n" role="status" class="font-extrabold text-black">{len(mine)} papers</span></div>
{parts}</section>"""


def overview(papers):
    cards = []
    for i, (key, name, question) in enumerate(TOPICS):
        mine = [p for p in papers if p["k"] == key]
        badges = "".join(f'<span class="rounded-full border-2 border-black px-3 py-0.5 text-xs font-extrabold text-black">{sum(p["y"] == y for p in mine)} from {y}</span>' for y in (2025, 2026))
        cards.append(f"""<a href="papers-{key}.html" class="group flex flex-col rounded-2xl border-2 border-black bg-white p-6 no-underline shadow-[6px_6px_0_0_#000] transition hover:-translate-y-1 hover:border-brand hover:shadow-[6px_6px_0_0_#d00000]">
<span class="text-2xl font-extrabold leading-tight text-black group-hover:text-brand">{esc(name)}</span><span class="mt-3 text-base font-extrabold leading-snug text-black">{esc(question)}</span>
<span class="mt-auto flex flex-wrap gap-2 pt-5"><span class="rounded-full bg-black px-3 py-0.5 text-xs font-extrabold text-white">{len(mine)} papers</span>{badges}</span></a>""")
    names = {k: n for k, n, _ in TOPICS}
    near = "".join(paper_card(p, names[p["k"]]) for p in sorted((p for p in papers if p["near"]), key=lambda p: (-p["y"], p["t"].lower())))
    c = {y: sum(p["y"] == y for p in papers) for y in (2025, 2026)}
    intro = f"{len(papers)} papers, {c[2025]} from MICCAI 2025 and {c[2026]} from MICCAI 2026, sorted under {len(TOPICS)} research questions. Pick a question to see its papers, with links to the PDF, the reviews and the code."
    h2 = 'class="mt-14 border-b-4 border-black pb-2 text-2xl font-extrabold text-black"'
    return f"""<section class="not-prose" id="papers">{heading("Reading list", "Vision-language model papers at MICCAI", intro)}
<div class="mt-6 flex flex-wrap items-center gap-3"><input id="paper-all" type="search" aria-label="Search all papers" placeholder="Search all papers" class="{FIELD} w-full sm:w-96"><span id="paper-all-n" role="status" class="font-extrabold text-black"></span></div>
<div id="paper-hits" class="mt-6 space-y-5"></div>
<div id="paper-home"><div class="mt-10 grid gap-8 md:grid-cols-2 2xl:grid-cols-3">{"".join(cards)}</div>
<h2 {h2}>Papers close to this project</h2><p class="mt-4 max-w-3xl font-semibold text-black">Papers on left and right, spatial position, prompt wording, or segmentation from text prompts.</p><div class="mt-5 space-y-5">{near}</div>
<h2 {h2}>How this list was made</h2><div class="mt-4 max-w-3xl space-y-3 text-black"><p>The papers come from the official open-access lists of MICCAI 2025 (1,027 papers) and MICCAI 2026 (1,165 papers). A keyword search over every title and abstract gave the candidates. Claude, an AI model, then chose the papers and their topics from the titles and abstracts, not the full papers.</p>
<p>A paper is included when it uses medical images or video together with natural language. Papers that use only text, or only brain or heart signals such as EEG, fMRI and ECG, are left out. Some borderline papers could go either way.</p>
<p>The image type is an automatic guess from keywords. The summary line is one sentence quoted from the abstract.</p></div></div></section>"""


def home_card(rows):
    return f"""<a href="papers.html" class="group mt-10 flex flex-col rounded-2xl border-2 border-black bg-white p-6 no-underline shadow-[6px_6px_0_0_#000] transition hover:-translate-y-1 hover:border-brand hover:shadow-[6px_6px_0_0_#d00000]">
<span class="text-3xl font-extrabold text-black group-hover:text-brand">MICCAI VLM papers</span><span class="mt-3 text-base font-extrabold leading-snug text-black">A reading list of {len(rows)} vision-language model papers from MICCAI 2025 and 2026, sorted under {len(TOPICS)} research questions.</span></a>
"""


def build():
    """[(page key, sidebar label, sidebar text, page title, html)], and the rows for the search over all papers."""
    papers = json.loads(DATA.read_text(encoding="utf-8"))
    names = {k: n for k, n, _ in TOPICS}
    unknown = {p["k"] for p in papers} - set(names)
    if unknown:
        raise ValueError(f"papers with an unknown topic: {unknown}")
    pages = [("papers", "All topics", f"{len(papers)} papers from 2025 and 2026", "MICCAI VLM papers", overview(papers))]
    for i, (key, name, question) in enumerate(TOPICS):
        n = sum(p["k"] == key for p in papers)
        pages.append((f"papers-{key}", name, f"{n} papers", name, topic_page(i, papers)))
    rows = [{"text": re.search(r'data-text="([^"]*)"', c).group(1), "html": c} for c in
            (paper_card(p, names[p["k"]]) for p in sorted(papers, key=lambda p: (-p["y"], p["t"].lower())))]
    for r in rows:
        r["text"] = html.unescape(r["text"])
    return pages, rows


PAPERS_JS = """/* Filters, search and copy buttons of the MICCAI paper pages. */
(function () {
  var root = document.getElementById('papers');
  if (!root) return;
  function by(id) { return document.getElementById(id); }
  function has(text, q) { return q.toLowerCase().split(/\\s+/).every(function (w) { return text.indexOf(w) >= 0; }); }
  function count(n) { return n + (n === 1 ? ' paper' : ' papers'); }
  function copy(b, text) {
    var old = b.textContent;
    function say(t) { b.textContent = t; setTimeout(function () { b.textContent = old; }, 1600); }
    navigator.clipboard.writeText(text).then(function () { say('Copied'); }, function () { say('Copy was blocked'); });
  }
  root.addEventListener('click', function (e) {
    var b = e.target.closest('[data-bib]');
    if (b) copy(b, b.getAttribute('data-bib'));
  });
  var q = by('paper-q'), y = by('paper-y');
  if (q) {
    var apply = function () {
      var n = 0;
      root.querySelectorAll('.yeargroup').forEach(function (g) {
        var here = 0;
        g.querySelectorAll('.paper').forEach(function (c) {
          var ok = (!y.value || c.getAttribute('data-year') === y.value) && has(c.getAttribute('data-text'), q.value.trim());
          c.style.display = ok ? '' : 'none'; if (ok) here++;
        });
        g.style.display = here ? '' : 'none'; n += here;
      });
      by('paper-n').textContent = n ? count(n) : 'No papers match';
    };
    q.addEventListener('input', apply); y.addEventListener('change', apply); apply();
    by('paper-copy').addEventListener('click', function (e) {
      var rows = ['Title\\tYear\\tImage type\\tPDF\\tCode'];
      root.querySelectorAll('.paper').forEach(function (c) { if (c.style.display !== 'none') rows.push(c.getAttribute('data-row')); });
      copy(e.target, rows.join('\\n'));
    });
  }
  var all = by('paper-all'), data = null;
  if (all) {
    var find = function () {
      var t = all.value.trim();
      by('paper-home').style.display = t ? 'none' : '';
      if (!t) { by('paper-hits').innerHTML = ''; by('paper-all-n').textContent = ''; return; }
      if (!data) return;
      var hit = data.filter(function (r) { return has(r.text, t); });
      by('paper-hits').innerHTML = hit.map(function (r) { return r.html; }).join('');
      by('paper-all-n').textContent = hit.length ? count(hit.length) : 'No papers match';
    };
    all.addEventListener('input', function () {
      if (data) return find();
      by('paper-all-n').textContent = 'Loading papers';
      fetch('assets/papers.json').then(function (r) { if (!r.ok) throw 0; return r.json(); }).then(function (d) { data = d; find(); })
        .catch(function () { by('paper-all-n').textContent = 'The papers did not load. Reload the page.'; });
    });
  }
})();
"""

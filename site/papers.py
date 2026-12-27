"""MICCAI vision-language papers, a section of the website that is separate from the RQ pages: an overview, the top authors,
and one page per topic. The paper list is site/miccai_vlm_papers.json (one paper per line). Each paper's field "k" is the key
of its topic (subcategory) and "g" the key of its group (sub-subcategory) below."""
import html, json, re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "miccai_vlm_papers.json"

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

# The sub-subcategories of each topic, in page order.
GROUPS = {
    "report-generation": [("report-knowledge", "Radiology reports with added knowledge or retrieved cases"), ("report-factual", "Radiology reports trained for correct facts"), ("report-longitudinal", "Reports and forecasts from scans over time"), ("report-design", "Other model designs for radiology reports"), ("report-3d", "CT, MRI and PET reports"), ("report-pathology", "Pathology reports")],
    "vqa-reasoning": [("vqa-reasoning-steps", "Step-by-step reasoning and reinforcement learning"), ("vqa-language-bias", "Language bias and robust answers"), ("vqa-knowledge", "Added knowledge and image-text matching"), ("vqa-tokens", "Fewer image tokens for 3D scans and pathology slides"), ("vqa-data", "New training data and specialist assistants")],
    "pretraining": [("pretrain-xray", "X-ray"), ("pretrain-3d", "CT, MRI and PET"), ("pretrain-eye", "Eye images"), ("pretrain-other", "Endoscopy, ultrasound, mammography and skin"), ("pretrain-micro", "Microscopy and pathology"), ("pretrain-data", "Better training data and use of reports")],
    "adaptation": [("adapt-slides", "Pathology slides with few labels"), ("adapt-fewshot", "Few-shot disease and anomaly detection"), ("adapt-prompt", "Prompt learning and lightweight tuning"), ("adapt-federated", "Federated learning across hospitals"), ("adapt-continual", "Continual and training-free adaptation")],
    "text-guided-segmentation": [("seg-fusion", "Combining clinical text with the image"), ("seg-referring", "Referring and reasoning segmentation"), ("seg-semi", "Learning from few labels with text"), ("seg-sam", "Segment Anything and other foundation models"), ("seg-lesion", "Tumours, brain lesions and vessels"), ("seg-video", "Surgical and ultrasound video"), ("seg-agents", "Agents and training-free prompting")],
    "grounding": [("ground-vlm", "Teaching or testing location in general models"), ("ground-3d", "Lesions in CT and CBCT"), ("ground-pathology", "Pathology images")],
    "trust": [("trust-hallucination", "Hallucination detection and reduction"), ("trust-confidence", "Confidence and uncertainty"), ("trust-fairness", "Fairness and demographic bias"), ("trust-ood", "Detecting unfamiliar inputs"), ("trust-shortcuts", "Shortcuts, misleading prompts and privacy"), ("trust-explain", "Explaining what the model uses")],
    "benchmarks": [("bench-reports", "Checking and scoring reports"), ("bench-spatial", "Position, time and basic image understanding"), ("bench-eye-skin", "Eye and skin tests"), ("bench-robust", "Robustness, hallucination and fake images"), ("bench-data", "New datasets for other body parts")],
    "diagnosis": [("diag-outcome", "Survival, treatment response and future events"), ("diag-pathology", "Pathology slides, cells and gene expression"), ("diag-cancer", "Cancer in CT, MRI and ultrasound"), ("diag-brain", "Brain and mental health"), ("diag-heart", "Heart, artery and fetal ultrasound"), ("diag-bone", "Bones, joints and movement"), ("diag-explain", "Explainable and knowledge-guided diagnosis")],
    "agents-retrieval": [("agents-specialty", "Agents for one specialty or image type"), ("agents-workflow", "Agents that carry out longer workflows"), ("agents-memory", "Retrieval and memory")],
    "surgery": [("surg-recognition", "Recognizing phases, actions, safety and errors"), ("surg-qa", "Video question answering, commentary and search"), ("surg-3d", "3D scene understanding"), ("surg-robot", "Planning, navigation and robots"), ("surg-pretrain", "Pretraining and robustness")],
    "generation": [("gen-xray-ct", "X-ray, CT and spine images"), ("gen-skin-eye", "Skin, eye and ultrasound images"), ("gen-video", "Surgical and medical video"), ("gen-counterfactual", "Counterfactual editing"), ("gen-translate", "Changing image type, reconstruction and restoration"), ("gen-methods", "Other generation methods and watermarking"), ("gen-planning", "Radiotherapy and orthodontic planning")],
}

# How many papers each listed author has among all 2,192 MICCAI 2025 and 2026 papers.
TOTALS = Path(__file__).resolve().parent / "miccai_author_totals.json"
N_AUTHORS = 50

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


def plain_name(a):
    return " ".join(reversed(a.split(", ")))


def group_names():
    return {g: name for gs in GROUPS.values() for g, name in gs}


def paper_card(p, topic=""):
    names = [plain_name(a) for a in p["au"]]
    group = group_names()[p["g"]]
    who = ", ".join(names[:4]) + (" and others" if len(names) > 4 else "")
    text = " ".join([p["t"], " ".join(names), p["s"], p["ar"], topic, group]).lower()
    near = '<span class="rounded-full border-2 border-brand px-3 py-0.5 text-xs font-extrabold text-brand">Close to this project</span>' if p["near"] else ""
    label = f'<span class="rounded-full border-2 border-black px-3 py-0.5 text-xs font-extrabold text-black">{esc(topic)}: {esc(group)}</span>' if topic else ""
    row = "\t".join([p["t"], str(p["y"]), group, p["ar"], p["pdf"], p["code"] or ""])
    anchor = "" if topic else f' id="p-{p["id"]}"'
    return f"""<div{anchor} class="paper scroll-mt-24 rounded-2xl border-2 border-black bg-white p-5" data-year="{p['y']}" data-text="{esc(text)}" data-row="{esc(row)}">
<div class="mb-2 flex flex-wrap gap-2"><span class="rounded-full bg-brand px-3 py-0.5 text-xs font-extrabold text-white">MICCAI {p['y']}</span><span class="rounded-full border-2 border-black px-3 py-0.5 text-xs font-extrabold text-black">{esc(p['ar'])}</span>{label}{near}</div>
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
    parts, chips = "", ""
    for j, (g, gname) in enumerate(GROUPS[key], start=1):
        here = [p for p in mine if p["g"] == g]
        chips += f'<a href="#{g}" class="rounded-lg border-2 border-brand px-3 py-1.5 text-sm font-extrabold text-black hover:bg-blue-50 hover:text-brand">{i + 1}.{j} {esc(gname)} ({len(here)})</a>'
        parts += (f'<div class="papergroup"><h2 id="{g}" class="mt-12 scroll-mt-24 border-b-4 border-brand pb-2 text-2xl font-extrabold text-black">{i + 1}.{j} {esc(gname)}</h2><div class="mt-5 space-y-5">'
                  + "".join(paper_card(p) for p in here) + "</div></div>")
    return f"""<section class="not-prose" id="papers">{heading(f"Subcategory {i + 1}, {name}", question, f"{len(mine)} papers, {c[2026]} from MICCAI 2026 and {c[2025]} from MICCAI 2025. They are sorted into {len(GROUPS[key])} sub-subcategories. Each title opens the free PDF.")}
<div class="mt-6 flex flex-wrap gap-2">{chips}</div>
<div class="mt-6 flex flex-wrap items-center gap-3"><input id="paper-q" type="search" aria-label="Filter these papers" placeholder="Filter these papers" class="{FIELD} w-full sm:w-72">
<select id="paper-y" aria-label="Year" class="{FIELD}"><option value="">Both years</option><option>2026</option><option>2025</option></select>
<button id="paper-copy" class="{BTN} py-2">Copy this list</button><span id="paper-n" role="status" class="font-extrabold text-black">{len(mine)} papers</span></div>
{parts}</section>"""


def overview(papers):
    cards = []
    for i, (key, name, question) in enumerate(TOPICS):
        mine = [p for p in papers if p["k"] == key]
        badges = "".join(f'<span class="rounded-full border-2 border-black px-3 py-0.5 text-xs font-extrabold text-black">{sum(p["y"] == y for p in mine)} from {y}</span>' for y in (2025, 2026))
        links = "".join(f'<li class="flex justify-between gap-3 border-t border-black py-1.5"><a class="font-semibold text-black hover:text-brand hover:underline" href="papers-{key}.html#{g}">{i + 1}.{j} {esc(gname)}</a>'
                        f'<span class="font-extrabold text-black">{sum(p["g"] == g for p in mine)}</span></li>' for j, (g, gname) in enumerate(GROUPS[key], start=1))
        cards.append(f"""<div class="flex flex-col rounded-2xl border-2 border-brand bg-white p-6 shadow-[6px_6px_0_0_#cfe0f5]">
<a href="papers-{key}.html" class="text-2xl font-extrabold leading-tight text-black no-underline hover:text-brand">{i + 1}. {esc(name)}</a><span class="mt-3 text-base font-extrabold leading-snug text-black">{esc(question)}</span>
<span class="mt-4 flex flex-wrap gap-2"><span class="rounded-full bg-brand px-3 py-0.5 text-xs font-extrabold text-white">{len(mine)} papers</span>{badges}</span>
<ul class="mt-5 text-sm leading-snug">{links}</ul></div>""")
    names = {k: n for k, n, _ in TOPICS}
    near = "".join(paper_card(p, names[p["k"]]) for p in sorted((p for p in papers if p["near"]), key=lambda p: (-p["y"], p["t"].lower())))
    c = {y: sum(p["y"] == y for p in papers) for y in (2025, 2026)}
    intro = f"{len(papers)} papers, {c[2025]} from MICCAI 2025 and {c[2026]} from MICCAI 2026, sorted into {len(TOPICS)} subcategories and {sum(map(len, GROUPS.values()))} sub-subcategories. Pick one to see its papers, with links to the PDF, the reviews and the code."
    h2 = 'class="mt-14 border-b-4 border-brand pb-2 text-2xl font-extrabold text-black"'
    return f"""<section class="not-prose" id="papers">{heading("Reading list", "Vision-language model papers at MICCAI", intro)}
<div class="mt-6 flex flex-wrap items-center gap-3"><input id="paper-all" type="search" aria-label="Search all papers" placeholder="Search all papers" class="{FIELD} w-full sm:w-96"><span id="paper-all-n" role="status" class="font-extrabold text-black"></span><a class="font-extrabold text-black underline decoration-2 hover:text-brand" href="papers-authors.html">See the top {N_AUTHORS} authors</a></div>
<div id="paper-hits" class="mt-6 space-y-5"></div>
<div id="paper-home"><div class="mt-10 grid gap-8 md:grid-cols-2 2xl:grid-cols-3">{"".join(cards)}</div>
<h2 {h2}>Papers close to this project</h2><p class="mt-4 max-w-3xl font-semibold text-black">Papers on left and right, spatial position, prompt wording, or segmentation from text prompts.</p><div class="mt-5 space-y-5">{near}</div>
<h2 {h2}>How this list was made</h2><div class="mt-4 max-w-3xl space-y-3 text-black"><p>The papers come from the official open-access lists of MICCAI 2025 (1,027 papers) and MICCAI 2026 (1,165 papers). A keyword search over every title and abstract gave the candidates. Claude, an AI model, then chose the papers, their subcategories and their sub-subcategories from the titles and abstracts, not the full papers.</p>
<p>A paper is included when it uses medical images or video together with natural language. Papers that use only text, or only brain or heart signals such as EEG, fMRI and ECG, are left out. Some borderline papers could go either way.</p>
<p>The image type is an automatic guess from keywords. The summary line is one sentence quoted from the abstract.</p></div></div></section>"""


def top_authors(papers):
    """Authors by number of listed papers. Ties: first or last author papers, then all MICCAI papers, then name."""
    totals = json.loads(TOTALS.read_text(encoding="utf-8"))
    mine = {}
    for p in papers:
        for a in dict.fromkeys(p["au"]):
            mine.setdefault(a, []).append(p)
    lead = {a: sum(a in (p["au"][0], p["au"][-1]) for p in ps) for a, ps in mine.items()}
    order = sorted(mine, key=lambda a: (-len(mine[a]), -lead[a], -totals.get(a, 0), a))
    return [(a, mine[a], lead[a], totals.get(a, 0)) for a in order], len(mine)


def separate_groups(a, ps):
    """How many sets of papers share no co-author. More than one set can mean that several people have this name."""
    sets = []
    for p in ps:
        new = set(p["au"]) - {a}
        sets, joined = [s for s in sets if not s & new], [s for s in sets if s & new]
        sets.append(new.union(*joined))
    return len(sets)


def authors_page(papers):
    ranked, n_all = top_authors(papers)
    top, names = ranked[:N_AUTHORS], {k: n for k, n, _ in TOPICS}
    most, last = len(top[0][1]), len(top[-1][1])
    tied = sum(len(ps) == last for _, ps, *_ in ranked)
    tied_in = sum(len(ps) == last for _, ps, *_ in top)
    covered = len({p["id"] for _, ps, *_ in top for p in ps})
    stats = [(f"{n_all:,}", "different author names"), (sum(len(ps) > 1 for _, ps, *_ in ranked), "with 2 or more papers"),
             (sum(len(ps) > 2 for _, ps, *_ in ranked), "with 3 or more papers"), (f"{covered} of {len(papers)}", f"papers have a top {N_AUTHORS} author")]
    tiles = "".join(f'<div class="rounded-2xl border-2 border-brand p-4"><span class="block text-3xl font-extrabold text-black">{v}</span><span class="block text-sm font-semibold text-black">{t}</span></div>' for v, t in stats)
    grid = "grid items-center gap-x-3 grid-cols-[2rem_minmax(0,1fr)_2rem] md:grid-cols-[2rem_13rem_minmax(0,1fr)_2rem_5rem_5rem]"
    rows = []
    for r, (a, ps, lead, total) in enumerate(top, start=1):
        c = {y: sum(p["y"] == y for p in ps) for y in (2025, 2026)}
        segs = [(c[y], col) for y, col in ((2025, "#5b9be6"), (2026, "#0b4f9c")) if c[y]]
        bar = "".join(f'<span class="h-4 {"rounded-r" if k == len(segs) - 1 else ""}" style="width:{n / most * 100:.2f}%;background:{col}"></span>' for k, (n, col) in enumerate(segs))
        areas = ", ".join(f"{names[k]} ({n})" for k, n in Counter(p["k"] for p in ps).most_common())
        many = separate_groups(a, ps) > 1
        items = "".join(f'<li><a class="font-semibold text-black underline hover:text-brand" href="papers-{p["k"]}.html#p-{p["id"]}">{esc(p["t"])}</a> <span class="whitespace-nowrap">({p["y"]})</span></li>' for p in sorted(ps, key=lambda p: (-p["y"], p["t"].lower())))
        tip = f"{plain_name(a)}: {c[2025]} from 2025, {c[2026]} from 2026"
        rows.append(f"""<details class="author border-b border-black" data-text="{esc((plain_name(a) + ' ' + areas).lower())}"><summary class="{grid} cursor-pointer list-none py-2.5 hover:bg-blue-50" title="{esc(tip)}">
<span class="text-right font-extrabold text-black">{r}</span><span class="font-extrabold text-black">{esc(plain_name(a))}{'<span title="This name may belong to several people">*</span>' if many else ''}</span>
<span class="order-last col-start-2 mt-1 flex gap-0.5 md:order-none md:col-start-auto md:mt-0">{bar}</span><span class="font-extrabold text-black">{len(ps)}</span>
<span class="hidden text-center font-semibold text-black md:block">{lead}</span><span class="hidden text-center font-semibold text-black md:block">{total}</span></summary>
<div class="pb-4 pl-11 pr-2 text-sm text-black"><p><strong>Topics:</strong> {esc(areas)}</p><p class="md:hidden">First or last author on {lead}. {total} papers in all of MICCAI 2025 and 2026.</p><ul class="mt-2 list-disc space-y-1 pl-5">{items}</ul></div></details>""")
    key = "".join(f'<span class="inline-flex items-center gap-2"><span class="h-3 w-3 rounded-sm" style="background:{col}"></span>MICCAI {y}</span>' for y, col in ((2025, "#5b9be6"), (2026, "#0b4f9c")))
    h2 = 'class="mt-14 border-b-4 border-brand pb-2 text-2xl font-extrabold text-black"'
    return f"""<section class="not-prose" id="papers">{heading("Statistics", f"Top {N_AUTHORS} authors of vision-language papers at MICCAI", f"Authors ranked by how many of the {len(papers)} listed papers they are on. Click an author to see their papers and topics.")}
<div class="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-4">{tiles}</div>
<h2 {h2}>Number of listed papers per author</h2>
<div class="mt-5 flex flex-wrap items-center gap-x-6 gap-y-3 font-semibold text-black"><input id="author-q" type="search" aria-label="Filter by author or topic" placeholder="Filter by author or topic" class="{FIELD} w-full sm:w-72">{key}<span id="author-n" role="status" class="font-extrabold"></span></div>
<div class="mt-5"><div class="{grid} border-b-2 border-black pb-2 text-xs font-extrabold text-black"><span></span><span>Author</span><span class="hidden md:block"></span><span></span><span class="hidden text-center md:block">First or last author</span><span class="hidden text-center md:block">All MICCAI papers</span></div>
{"".join(rows)}</div>
<h2 {h2}>How to read this ranking</h2><div class="mt-4 max-w-3xl space-y-3 text-black"><p>The ranking counts only the {len(papers)} vision-language papers on this website. It does not measure the quality of the work. "All MICCAI papers" counts every paper with this author name at MICCAI 2025 and 2026, on any subject.</p>
<p>Authors with the same number of papers are ordered by how often they are first or last author, then by all MICCAI papers. {tied} authors have {last} papers, and only {tied_in} of them fit in the top {N_AUTHORS}, so the last places are close.</p>
<p>* Authors are matched by name only. A star means that some of the papers under this name share no other author, so the name may belong to several people. Check the papers before you use the number.</p></div></section>"""


def build():
    """[(page key, sidebar label, sidebar text, page title, html, sidebar links to its sections)], and the rows for the search over all papers."""
    papers = json.loads(DATA.read_text(encoding="utf-8"))
    names = {k: n for k, n, _ in TOPICS}
    unknown = {p["k"] for p in papers} - set(names)
    if unknown:
        raise ValueError(f"papers with an unknown topic: {unknown}")
    wrong = [p["id"] for p in papers if p["g"] not in dict(GROUPS[p["k"]])]
    if wrong:
        raise ValueError(f"papers whose group is not in their topic: {wrong}")
    pages = [("papers", "All papers", f"{len(papers)} papers from 2025 and 2026", "All papers", overview(papers), []),
             ("papers-authors", f"Top {N_AUTHORS} authors", "Who publishes the most", f"Top {N_AUTHORS} authors", authors_page(papers), [])]
    for i, (key, name, question) in enumerate(TOPICS):
        n = sum(p["k"] == key for p in papers)
        sections = [(f"#{g}", f"{i + 1}.{j} {gname}", "") for j, (g, gname) in enumerate(GROUPS[key], start=1)]
        pages.append((f"papers-{key}", f"{i + 1}. {name}", f"{n} papers", name, topic_page(i, papers), sections))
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
      root.querySelectorAll('.papergroup').forEach(function (g) {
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
      var rows = ['Title\\tYear\\tSub-subcategory\\tImage type\\tPDF\\tCode'];
      root.querySelectorAll('.paper').forEach(function (c) { if (c.style.display !== 'none') rows.push(c.getAttribute('data-row')); });
      copy(e.target, rows.join('\\n'));
    });
  }
  var aq = by('author-q');
  if (aq) aq.addEventListener('input', function () {
    var n = 0, t = aq.value.trim();
    root.querySelectorAll('.author').forEach(function (d) { var ok = has(d.getAttribute('data-text'), t); d.style.display = ok ? '' : 'none'; if (ok) n++; });
    by('author-n').textContent = !t ? '' : n ? n + (n === 1 ? ' author' : ' authors') : 'No authors match';
  });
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

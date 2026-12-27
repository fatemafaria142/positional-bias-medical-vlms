"""Builds site/docs from the RQ reports so MkDocs can render the RQ Explorer website.
The reports stay the single source: nothing in result-analysis/ is edited. This script copies each report, puts the
figure images above their captions, links every "Figure N" mention to its figure, and writes the home page."""
import html, re, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = HERE / "docs"
RES = ROOT / "result-analysis"
N_RQ = 7



def figure_files(n):
    """{(number, letter): image path}. RQ3 keeps its organ-pair figures in figures_with_images."""
    d = RES / f"RQ{n}-result-analysis"
    out = {}
    for p in sorted((d / "figures").glob("F*.png")):
        m = re.match(r"F(\d+)([a-z]?)_", p.name)
        if m:
            out[(m.group(1), m.group(2))] = p
    extra = d / "figures_with_images"
    if extra.exists():
        for k, p in enumerate(sorted(extra.glob("*.png")), start=2):
            out[(str(k), "")] = p
    return out


def copy_assets(n, figs):
    dest = DOCS / "assets" / f"rq{n}"
    dest.mkdir(parents=True, exist_ok=True)
    web = {}
    for key, p in figs.items():
        shutil.copy2(p, dest / p.name)
        web[key] = f"assets/rq{n}/{p.name}"
    return web


def fig_html(src, num):
    return (f'<figure class="rqfig"><a class="figlink" href="{src}" data-fig="{num}">'
            f'<img src="{src}" alt="Figure {num}" loading="lazy"></a></figure>')


def link_mentions(text, seen, cap_ids):
    """Link 'Figure N', 'Figures A to B' and 'Figures A and B'. The first mention of each figure gets a back anchor."""
    def link(num):
        if num not in cap_ids:
            return None
        anchor = "" if num in seen else f'<a id="ref-fig{num}"></a>'
        seen.add(num)
        return f"{anchor}[{num}](#fig{num})"

    def one(m):
        r = link(m.group(1))
        return "Figure " + r if r else m.group(0)

    def two(m):
        a, b = link(m.group(1)), None
        if a is None:
            return m.group(0)
        b = link(m.group(3))
        return f"Figures {a}{m.group(2)}{b}" if b else f"Figures {a}{m.group(2)}{m.group(3)}"

    text = re.sub(r"Figures (\d+)( to | and )(\d+)", two, text)
    return re.sub(r"(?<![\[\w])Figure (\d+)(?![\w\]])", one, text)


def process_report(text, web):
    lines = text.replace("\r\n", "\n").split("\n")
    cap_ids = {m.group(1) for l in lines if (m := re.match(r"\*\*Figure (\d+)\.", l))}
    out, seen = [], set()
    in_conclusion, red_done = False, False
    for l in lines:
        mc = re.match(r"\*\*Figure (\d+)\. (.*)\*\*\s*$", l)
        if mc:
            num, title = mc.group(1), mc.group(2)
            src = web.get((num, ""))
            if src:
                out += [fig_html(src, num), ""]
            out += [f'<p class="cap" id="fig{num}"><strong>Figure {num}. {title}</strong> '
                    f'<!--BACK{num}--></p>', ""]
            continue
        if l.startswith("## "):
            in_conclusion = l.strip().lower() == "## conclusion"
        elif l.startswith("*Note.*"):
            l = l.replace("*Note.*", '<span class="red">Note.</span>', 1)
        if in_conclusion and not red_done and l and not l.startswith("#"):
            m = re.search(r"\d+\.\d+|\d+%", l)
            if m:
                l = l[:m.start()] + f'<span class="red">{m.group(0)}</span>' + l[m.end():]
                red_done = True
        if not l.startswith("#"):
            l = link_mentions(l, seen, cap_ids)
        out.append(l)
    page = "\n".join(out)
    for num in cap_ids:
        back = f' <a class="back" href="#ref-fig{num}">back to the text</a>' if num in seen else ""
        page = page.replace(f"<!--BACK{num}-->", back)
    return page


def move_definitions_last(md):
    """Question, hypothesis, tables, figures, key findings and conclusion first, then the definitions."""
    parts = re.split(r"(?m)^(?=## )", md)
    defs = [p for p in parts if p.startswith("## Definition")]
    rest = [p for p in parts if not p.startswith("## Definition")]
    rest = [p.rstrip("\n") + "\n\n" for p in rest]
    return "".join(rest + [d.rstrip("\n") + "\n" for d in defs])


def first_finding(text):
    m = re.search(r"## Key findings\s+1\.\s+\*\*(.+?)\*\*", text, re.S)
    return m.group(1).strip() if m else ""


def question(text):
    m = re.match(r"# RQ\d+: (.*)", text)
    return m.group(1).strip() if m else ""


def short(q, n=64):
    return q if len(q) <= n else q[:n].rsplit(" ", 1)[0] + "..."


def main():
    import json
    import hashlib
    import papers
    import render
    render.ASSET_VERSION = hashlib.md5((render.EXTRA_CSS + render.SITE_JS + papers.PAPERS_JS + (HERE / "assets" / "figures.js").read_text(encoding="utf-8")).encode("utf-8")).hexdigest()[:8]
    OUT = HERE / "_site"
    if DOCS.exists():
        shutil.rmtree(DOCS)
    if OUT.exists():
        for child in OUT.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    DOCS.mkdir(parents=True)
    rows, pages = [], {}
    for n in range(1, N_RQ + 1):
        web = copy_assets(n, figure_files(n))
        rp = RES / f"RQ{n}-result-analysis" / f"RQ{n}_report.md"
        raw = rp.read_text(encoding="utf-8")
        md = move_definitions_last(process_report(raw, web))
        q, key, ready = question(raw), first_finding(raw), True
        pages[f"rq{n}"] = (f"RQ{n}", md, q)
        rows.append((n, q, key, len(web), ready))
    nav = [("index", "Home", "")] + [(f"rq{n}", f"RQ{n}", short(q)) for n, q, *_ in rows]
    paper_pages, paper_rows = papers.build()
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    keys = [f"rq{n}" for n in range(1, N_RQ + 1)]
    for key, (label, md, q) in pages.items():
        body, _ = render.md_to_html(md)
        k = keys.index(key) if key in keys else -1
        prev = (keys[k - 1], keys[k - 1].upper()) if k > 0 else None
        nxt = (keys[k + 1], keys[k + 1].upper()) if 0 <= k < len(keys) - 1 else None
        (OUT / f"{key}.html").write_text(render.page(label, body, nav, key, (), prev, nxt), encoding="utf-8")
        plain = re.sub(r"<[^>]+>", " ", body)
        index.append({"key": key, "title": f"{label} {q}".lower(), "text": re.sub(r"\s+", " ", plain).lower()})
    paper_index = []
    for k, (key, label, sub, title, body, sections) in enumerate(paper_pages):
        paper_nav = []
        for key2, label2, sub2, *_ in paper_pages:
            paper_nav.append((key2, label2, sub2))
            paper_nav += sections if key2 == key else []
        prev = (paper_pages[k - 1][0], paper_pages[k - 1][1]) if k > 0 else None
        nxt = (paper_pages[k + 1][0], paper_pages[k + 1][1]) if k < len(paper_pages) - 1 else None
        (OUT / f"{key}.html").write_text(render.page(title, body, paper_nav, key, (), prev, nxt, wide=k < 2, site=render.PAPER_SITE), encoding="utf-8")
        plain = " ".join(re.findall(r'data-text="([^"]*)"', body))
        paper_index.append({"key": key, "title": f"{title} {label}".lower(), "text": html.unescape(plain)})
    (OUT / "index.html").write_text(render.page("Home", render.home(rows), nav, "index", wide=True), encoding="utf-8")
    shutil.copytree(DOCS / "assets", OUT / "assets", dirs_exist_ok=True)
    (OUT / "assets" / "extra.css").write_text(render.EXTRA_CSS, encoding="utf-8")
    (OUT / "assets" / "site.js").write_text(render.SITE_JS, encoding="utf-8")
    shutil.copy2(HERE / "assets" / "figures.js", OUT / "assets" / "figures.js")
    (OUT / "assets" / "papers.js").write_text(papers.PAPERS_JS, encoding="utf-8")
    (OUT / "assets" / "papers.json").write_text(json.dumps(paper_rows, ensure_ascii=False), encoding="utf-8")
    (OUT / "assets" / "search.json").write_text(json.dumps(index), encoding="utf-8")
    (OUT / "assets" / "search-papers.json").write_text(json.dumps(paper_index), encoding="utf-8")
    shutil.rmtree(DOCS)
    print("built", len(pages) + len(paper_pages) + 1, "pages into", OUT)


if __name__ == "__main__":
    main()

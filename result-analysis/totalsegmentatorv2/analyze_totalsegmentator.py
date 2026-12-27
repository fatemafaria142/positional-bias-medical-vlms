"""Tables and figures of RQ1 to RQ7 for VoxTell on TotalSegmentatorV2.

Usage: python analyze_totalsegmentator.py <path to results/totalsegmentatorv2> [RQ numbers, for example 1 2 7]

Not every organ is inside every scan, so averages are taken over cases (one organ in one scan) unless a table says otherwise.
Intervals come from resampling whole scans, because the organs of one scan are not independent."""
import base64, sys, textwrap, zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle

SRC = Path(sys.argv[1])
WANTED = [int(a) for a in sys.argv[2:]] or list(range(1, 8))
HERE = Path(__file__).resolve().parent
INK, GREEN, RED, GREEN_T, RED_T, OUTSIDE = "#000000", "#2f9e63", "#d6453d", "#1f7a49", "#b3342d", "#b9c1cc"
names = {x.name for x in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next(n for n in ["Segoe UI", "Calibri", "Arial", "DejaVu Sans"] if n in names)})
STAGES = ["intermediate_0", "intermediate_1", "intermediate_2", "intermediate_3", "finest_logit"]
STAGE_NAMES = ["Stage 0", "Stage 1", "Stage 2", "Stage 3", "Finest logit"]
pm = lambda x: f"{x.mean():.3f} \u00b1 {x.std():.3f}"
minus = lambda s: s.replace("-", "\u2212")
core = lambda o: o.split(" ", 1)[1]


def save_table(df, n, name):
    d = HERE / f"RQ{n}" / "tables"; d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n[RQ{n}] {name}\n{df.to_string(index=False)}")


def save_fig(fig, n, name):
    d = HERE / f"RQ{n}" / "figures"; d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


def decode(enc, shape=None):
    runs = np.frombuffer(zlib.decompress(base64.b64decode(enc)), dtype=np.uint32)
    if shape is None:
        return int(runs[1::2].sum())
    vals = np.zeros(len(runs), dtype=bool); vals[1::2] = True
    return np.repeat(vals, runs).reshape(shape)


def heatmap(data, rows, cols, title, cmap, norm, fmt, legend, ticks, bold_last_col=False, bold_last_row=False):
    n, k = data.shape
    fig, ax = plt.subplots(figsize=(2.6 + 1.55 * k, 1.9 + 0.46 * n), facecolor="white")
    ax.set_xlim(0, k); ax.set_ylim(n, 0)
    for i in range(n):
        for j in range(k):
            r, g, b = cmap(norm(data[i, j]))[:3]
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, fc=(r, g, b), ec="none"))
            ax.text(j + 0.5, i + 0.5, fmt(data[i, j]), ha="center", va="center", fontsize=10.5,
                    color="white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK,
                    fontweight="bold" if (bold_last_col and j == k - 1) or (bold_last_row and i == n - 1) else "normal")
    ax.set_xticks(np.arange(k) + 0.5, cols, fontsize=11, fontweight="bold"); ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n) + 0.5, rows, fontsize=11)
    if bold_last_row: ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0, colors=INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=INK, pad=14)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", fraction=0.025, pad=0.03, aspect=40, ticks=ticks)
    cb.set_label(legend, fontsize=10.5, color=INK); cb.outline.set_edgecolor(INK)
    return fig


def rq1():
    f = pd.read_csv(SRC / "RQ1/rq1_fusion_channel_similarity.csv")
    rows = [{"Metric": nm, **{c: pm(f.loc[f.stage == s, col]) for c, s in zip(STAGE_NAMES, STAGES)}} for col, nm in
            [("cosine_mean", "Cosine similarity, average over the 32 channels of each stage"), ("cosine_min", "Cosine similarity, lowest of the 32 channels of each stage"),
             ("corr_mean", "Pearson correlation, average over channels"), ("norm_l2_mean", "Normalized L2 difference, average over channels")]]
    save_table(pd.DataFrame(rows), 1, "T1_metrics_summary")
    c = f.pivot_table(index="organ_pair", columns="stage", values="cosine_mean")[STAGES].sort_values("intermediate_0")
    t = c.round(3).reset_index(); t.columns = ["Organ"] + STAGE_NAMES; t["Organ"] = t.Organ.str.capitalize()
    save_table(t, 1, "T2_cosine_per_organ")
    cmap = LinearSegmentedColormap.from_list("rg", [(0.0, "#d6453d"), (0.2, "#eba49e"), (0.4, "#f3efe9"), (0.7, "#8fcba5"), (1.0, "#1f7a49")])
    save_fig(heatmap(c.values, t.Organ, STAGE_NAMES, "Left vs. Right Fusion-Channel Similarity Across U-Net Decoder Stages", cmap, Normalize(0.5, 1.0),
                     lambda v: f"{v:.2f}", "Mean cosine similarity between left and right prompts (0.5 = different, 1.0 = identical)", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), 1, "F1_heatmap_cosine_organ_stage")


def rq2():
    d = pd.read_csv(SRC / "RQ2/rq2_text_embedding_similarity.csv"); f = pd.read_csv(SRC / "RQ1/rq1_fusion_channel_similarity.csv")
    assert d.image_feature_identical_check.all() and d.groupby("organ_pair").cosine_similarity.nunique().eq(1).all()
    t = d.groupby("organ_pair")[["cosine_similarity", "l2_distance"]].first()
    c = f.pivot_table(index="organ_pair", columns="stage", values="cosine_mean")
    t["s0"], t["fin"] = c["intermediate_0"], c["finest_logit"]; t["gap"] = t.fin - t.cosine_similarity
    t = t.sort_values("cosine_similarity")
    out = pd.concat([t, t.mean().to_frame(f"Mean of {len(t)} organs").T])
    save_table(pd.DataFrame({"Organ": [o.capitalize() if not o.startswith("Mean") else o for o in out.index], "Raw text cosine similarity": out.cosine_similarity.map("{:.3f}".format).values,
                             "Raw text L2 distance": out.l2_distance.map("{:.1f}".format).values, "Decoder Stage 0 cosine similarity": out.s0.map("{:.3f}".format).values,
                             "Decoder finest logit cosine similarity": out.fin.map("{:.3f}".format).values, "Change (finest logit minus raw text)": out.gap.map("{:+.3f}".format).values}), 2, "T1_text_vs_fusion_similarity")
    fig, ax = plt.subplots(figsize=(13.2, 7.2), facecolor="white")
    for i, r in enumerate(t.itertuples()):
        ax.plot([i, i], [r.cosine_similarity, r.fin], color=INK, lw=1.4, zorder=1)
        for v, col in ((r.cosine_similarity, GREEN), (r.fin, RED)):
            ax.scatter(i, v, s=780, color=col, zorder=3); ax.text(i, v, f"{v:.3f}", ha="center", va="center", fontsize=7.6, color=INK, zorder=4)
    ax.set_xlim(-0.7, len(t) - 0.3); ax.set_ylim(0.72, 1.0)
    ax.set_xticks(range(len(t)), [o.capitalize() for o in t.index], rotation=40, ha="right", rotation_mode="anchor", fontsize=10.5)
    ax.set_ylabel("Cosine similarity between the left and right prompts", fontsize=11)
    ax.set_xlabel("Organ, sorted by the raw text similarity from lowest to highest", fontsize=11)
    for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
    ax.set_title("Left vs. Right Prompt Similarity of Raw Text and Final Decoder Output", fontsize=13.5, fontweight="bold", pad=14)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=GREEN, ms=11, label="Raw text embedding"), plt.Line2D([], [], marker="o", ls="", color=RED, ms=11, label="Finest logit of the U-Net decoder (mean over scans)")],
               loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=11)
    save_fig(fig, 2, "F1_text_vs_fusion_similarity")


def rq3():
    d = pd.read_csv(SRC / "RQ3/rq3_layer_distance_and_kl.csv")
    d = d[(d.scope == "organ_patches") & (d.pair_kind == "target") & (d.layer >= 1)].copy(); d["organ"] = d.pair.str.split(":").str[0]
    A, B, LAY = "attention_kl_left_from_right", "attention_kl_right_from_left", range(1, 7)
    rows = [{"Attention KL divergence": f"{nm}, {k}", **{f"Layer {l}": (pm(x) if k != "median" else f"{x.median():.3f}") for l in LAY for x in [d.loc[d.layer == l, col]]}}
            for k in ("mean \u00b1 SD", "median") for nm, col in (("Left from right", A), ("Right from left", B))]
    save_table(pd.DataFrame(rows), 3, "T1_attention_kl_by_layer")
    d["avg"] = (d[A] + d[B]) / 2
    o = d.pivot_table(index="organ", columns="layer", values="avg").sort_values(1, ascending=False)
    t = o.map("{:.3f}".format).reset_index(); t.columns = ["Organ"] + [f"Layer {l}" for l in LAY]; t["Organ"] = t.Organ.str.capitalize()
    save_table(t, 3, "T2_attention_kl_per_organ")
    ma, mb = d.groupby("layer")[A].mean(), d.groupby("layer")[B].mean()
    fig, ax = plt.subplots(figsize=(8.8, 5.8), facecolor="white")
    for m, col, tc, lab in ((ma, GREEN, GREEN_T, "Left from right"), (mb, RED, RED_T, "Right from left")):
        ax.plot(list(LAY), m.values, color=col, lw=3.2, marker="o", ms=7.5, mec="white", mew=1.2, label=f"{lab} (mean over scans and organs)")
        other = mb if m is ma else ma
        for l in LAY:
            up = m[l] > other[l] or (m[l] == other[l] and m is ma)
            off = (-12, 5 if up else -5) if l == 1 else (12, 8) if l == 2 and up else (0, 13 if up else -13)   # keep clear of the steep first segment
            ax.annotate(f"{m[l]:.3f}", (l, m[l]), xytext=off, textcoords="offset points", ha="right" if l == 1 else "left" if l == 2 and up else "center", va="bottom" if up else "top", fontsize=10, fontweight="bold", color=tc)
    ax.set_ylim(min(0, ma.min(), mb.min()) - 0.012, max(ma.max(), mb.max()) * 1.18); ax.set_xlim(0.3, 6.4)
    ax.set_xticks(list(LAY), [f"Layer {l}" for l in LAY]); ax.set_ylabel("Mean attention KL divergence between the prompts", fontsize=10.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("Attention Difference Between Left and Right Prompts Across the Decoder Layers", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=10)
    save_fig(fig, 3, "F1_attention_kl_by_layer")


def rq4():
    d = pd.read_csv(SRC / "RQ4/part1/rq4_activation_patching.csv", usecols=lambda c: c != "pred_mask_rle")
    g = pd.read_csv(SRC / "RQ4/part1/rq4_ground_truth_masks.csv"); g["n"] = g.gt_mask_rle.map(decode)
    d = d.join(g.pivot_table(index=["subject_id", "pair"], columns="side", values="n").rename(columns={"left": "gl", "right": "gr"}), on=["subject_id", "pair"])
    key = ["subject_id", "pair", "dst"]
    b = d[d.variant == "baseline"].set_index(key); ok = (b.call == b.index.get_level_values("dst")).rename("ok")
    print("[RQ4] organs", sorted(d.pair.unique()), "| unpatched on prompted side", int(ok.sum()), "of", len(ok), "| by organ", ok.groupby("pair").mean().round(2).to_dict())
    d = d.join(ok, on=key); d = d[d.ok].copy(); left = d.dst == "left"
    d["dp"], d["do"] = np.where(left, d.dice_left_organ, d.dice_right_organ), np.where(left, d.dice_right_organ, d.dice_left_organ)
    d["flip"] = d.call == np.where(left, "right", "left"); d["stay"] = d.call == d.dst
    pick = lambda v, l: d[(d.variant == v) & (d.layer == l)]
    sets = [("None (unpatched)", d[d.variant == "baseline"])] + [(f"Layer {l} only", pick("single_layer_update", l)) for l in range(6)] + [
        ("Layers 3\u20135 together", pick("updates_from_layer", 3)), ("Layers 0\u20135 together", pick("updates_from_layer", 0)),
        ("Whole state at Layer 0", pick("whole_state_control", 0)), ("Whole state at Layer 5", pick("whole_state_control", 5))]
    save_table(pd.DataFrame([{"Layers whose update is replaced": nm, "Mask moves to the other side": f"{x.flip.mean():.1%}", "Mask stays on the prompted side": f"{x.stay.mean():.1%}",
                              "Mask on both sides, on neither side or empty": f"{1 - x.flip.mean() - x.stay.mean():.1%}", "Dice of the prompted side": pm(x.dp), "Dice of the other side": pm(x.do)} for nm, x in sets]), 4, "T1_layerwise_patching")

    def share(x):
        y = x[x.n_pred_voxels > 0]
        L, R = (y.cov_left_organ * y.gl / y.n_pred_voxels).clip(upper=1).mean(), (y.cov_right_organ * y.gr / y.n_pred_voxels).clip(upper=1).mean()
        return L, R, 1 - L - R
    SH = {(nm, s): share(x[x.dst == s]) for nm, x in sets for s in ("left", "right")}
    save_table(pd.DataFrame([{"Layers whose update is replaced": nm, **{f"{lab}, {w}": f"{v:.1%}" for s, lab in (("left", "Left prompts"), ("right", "Right prompts"))
               for w, v in zip(("mask on the left organ", "mask on the right organ", "mask outside both organs", "mask moves to the other side"), SH[(nm, s)] + (x[x.dst == s].flip.mean(),))}} for nm, x in sets]), 4, "T2_where_the_mask_lies")
    z = d[(d.variant == "updates_from_layer") & (d.layer == 0)]
    q = z.groupby(["pair", "dst"]).flip.mean().unstack()
    save_table(pd.DataFrame({"Organ": q.index.str.capitalize(), "Left prompts, mask moves to the right side": q.left.map("{:.0%}".format).values, "Right prompts, mask moves to the left side": q.right.map("{:.0%}".format).values}), 4, "T3_all_layers_by_organ")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4), sharey=True, facecolor="white")
    for ax, s in zip(axes, ("left", "right")):
        for i, (nm, _) in enumerate(sets):
            x0 = 0
            for v, col, tc in zip(SH[(nm, s)], (GREEN, RED, OUTSIDE), ("white", "white", INK)):
                ax.barh(i, v, left=x0, color=col, height=0.74, edgecolor="white", lw=0.8)
                if v >= 0.07: ax.text(x0 + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=10, fontweight="bold", color=tc)
                x0 += v
        ax.set_title(f"{s.capitalize()} prompt", fontsize=12.5, fontweight="bold"); ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"]); ax.set_xlabel("Share of the predicted mask (mean over cases)", fontsize=10.5)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(sets)), [nm for nm, _ in sets], fontsize=11); axes[0].invert_yaxis()
    fig.suptitle("Where the Predicted Mask Lies When Prompt Decoder Updates Are Replaced With the Other Prompt's Updates", fontsize=13.5, fontweight="bold", y=0.99)
    fig.legend(handles=[Patch(fc=GREEN, label="On the left organ"), Patch(fc=RED, label="On the right organ"), Patch(fc=OUTSIDE, label="Outside both organs")], loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(); save_fig(fig, 4, "F1_layer_on_left_right")


def boot(df, val, num=2000):
    """95% interval of a mean over rows, resampling scans."""
    g = df.groupby("subject_id")[val].agg(["sum", "count"]).values.astype(float)
    i = np.random.default_rng(0).integers(0, len(g), (num, len(g)))
    return np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5])


def rq5():
    b = pd.read_csv(SRC / "RQ5/rq5_grid_occlusion_shapley.csv"); rows = []
    for (sid, org), g in b.groupby(["subject_id", "organ"]):
        gt = decode(g.gt_mask_rle.iloc[0], tuple(int(x) for x in g.volume_shape.iloc[0].split("x"))); n = gt.sum(); assert len(g) == 8 and n > 0
        rows += [(sid, org, r.shapley_value, gt[tuple(slice(*map(int, p.split(":"))) for p in r.block_bbox.split("x"))].sum() / n) for r in g.itertuples()]
    d = pd.DataFrame(rows, columns=["subject_id", "organ", "sh", "frac"]); assert np.allclose(d.groupby(["subject_id", "organ"]).frac.sum(), 1)
    d["case"] = d.subject_id + d.organ; d["core"] = d.organ.map(core); d["top"] = d.index.isin(d.groupby("case").frac.idxmax())
    cs = pd.DataFrame({"top": d[d.top].set_index("case").sh, "others": d[~d.top].groupby("case").sh.mean(), "total": d.groupby("case").sh.sum(), "core": d.groupby("case").core.first(), "subject_id": d.groupby("case").subject_id.first()})
    cs["higher"], cs["diff"] = cs.top > cs.others, cs.top - cs.others
    print("[RQ5] diff interval", boot(cs, "diff").round(3), "| total over 1:", round((cs.total > 1).mean(), 3), "| all-zero cases", int((d.groupby("case").sh.apply(lambda x: (x == 0).all())).sum()))
    t = cs.groupby("core")[["top", "others", "diff", "higher", "total"]].mean().sort_values("diff", ascending=False)
    out = pd.concat([t, cs[["top", "others", "diff", "higher", "total"]].astype(float).mean().to_frame("Mean over all cases").T])
    save_table(pd.DataFrame({"Organ": [o if o.startswith("Mean") else o.capitalize() for o in out.index], "Shapley value of the organ block": out.top.map("{:.3f}".format).values, "Mean Shapley value of the 7 surrounding blocks": out.others.map("{:.3f}".format).values,
                             "Difference, organ block minus surrounding blocks": out["diff"].map("{:+.3f}".format).values, "Cases where the organ block is higher": out.higher.map("{:.0%}".format).values, "Sum of the 8 Shapley values": out.total.map("{:.3f}".format).values}), 5, "T1_shapley_value_per_organ")
    r2 = []
    for lo, hi, lab in [(-1, 0, "No voxel of the organ"), (0, .05, "Up to 5%"), (.05, .15, "5% to 15%"), (.15, .30, "15% to 30%"), (.30, 1.01, "More than 30%")]:
        q = d[(d.frac > lo) & (d.frac <= hi)]; ci = boot(q, "sh")
        r2.append({"Share of the organ inside the block": lab, "Mean Shapley value": f"{q.sh.mean():.3f}", "Median Shapley value": f"{q.sh.median():.3f}", "95% interval of the mean": f"{ci[0]:.3f} to {ci[1]:.3f}", "Blocks with a negative Shapley value": f"{(q.sh < 0).mean():.0%}"})
    save_table(pd.DataFrame(r2), 5, "T2_shapley_value_by_organ_share")
    fig, ax = plt.subplots(figsize=(10.4, 8.4), facecolor="white")
    for i, r in enumerate(t.itertuples()):
        ax.plot([r.others, r.top], [i, i], color=INK, lw=1.6, zorder=1); ax.scatter(r.others, i, s=120, color=RED, zorder=3); ax.scatter(r.top, i, s=120, color=GREEN, zorder=3)
        ax.text(max(r.top, r.others) + 0.012, i, minus(f"{r.diff:+.3f}"), va="center", fontsize=10.5, fontweight="bold")
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(t)), t.index.str.capitalize(), fontsize=11); ax.invert_yaxis(); ax.margins(x=0.1)
    ax.set_xlabel("Shapley value in Dice units. The bold number is the organ block minus the surrounding blocks.", fontsize=10.5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.set_title("Shapley Value of the Organ Block and of the Surrounding Blocks for Each Organ", fontsize=13, fontweight="bold", pad=12)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=GREEN, ms=10, label="Organ block"), plt.Line2D([], [], marker="o", ls="", color=RED, ms=10, label="Mean of the 7 surrounding blocks")], loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=11)
    save_fig(fig, 5, "F1_shapley_value_per_organ")


def rq6():
    PL = ["image", "organ_word", "position_word", "other_words"]; NM = dict(zip(PL, ["Image", "Organ word", "Position word", "Other words"]))
    s = pd.read_csv(SRC / "RQ6/rq6_4player_word_shapley_summary.csv"); s = s[s.metric == "f_dice_gt"]
    c = pd.read_csv(SRC / "RQ6/rq6_4player_word_shapley_coalitions.csv", usecols=["subject_id", "organ", "roles_present", "dice_gt"]); k = ["subject_id", "organ"]
    ind = s[s.kind == "individual"].pivot_table(index=k, columns="role", values="shapley_value")[PL]; ind["total"] = ind.sum(axis=1)
    size = c.roles_present.str.count(r"\+")
    full, none = c[size == 3].set_index(k).dice_gt, c[c.roles_present == "none"].set_index(k).dice_gt
    assert np.allclose(ind.total, (full - none).reindex(ind.index), atol=2e-3) and c.groupby(k).size().eq(16).all()
    print("[RQ6] mean Dice of the full prompt", round(full.mean(), 3), "| all parts off", round(none.mean(), 3))
    save_table(pd.DataFrame([{"Player": NM.get(r, "Total credit"), "Credit, mean \u00b1 SD": minus(pm(v)), "Credit, median": minus(f"{v.median():.3f}"), "Share of the total credit": minus(f"{v.mean() / ind.total.mean():.1%}"),
               "Cases with positive credit": f"{(v > .001).mean():.0%}", "Cases with negative credit": "not applicable" if r == "total" else f"{(v < -.001).mean():.0%}"} for r in PL + ["total"] for v in [ind[r]]]), 6, "T1_shapley_credit_per_player")
    i2 = ind.reset_index(); i2["core"] = i2.organ.map(core); t = i2.groupby("core")[PL + ["total"]].mean().sort_values("total", ascending=False)
    t = pd.concat([t, ind.mean().to_frame("Mean over all cases").T]); lab = [o if o.startswith("Mean") else o.capitalize() for o in t.index]; cols = list(NM.values()) + ["Total credit"]
    save_table(pd.DataFrame({"Organ": lab, **{h: t[r].map(lambda v: minus(f"{v:.3f}")).values for h, r in zip(cols, PL + ["total"])}}), 6, "T2_shapley_credit_per_organ")
    it = s[s.kind == "pairwise_interaction"]; pairs = sorted((sorted(r.split("+"), key=PL.index), r) for r in it.role.unique())
    pairs.sort(key=lambda p: [PL.index(x) for x in p[0]])
    save_table(pd.DataFrame([{"Pair of players": f"{NM[p[0]]} and {NM[p[1]].lower()}", "Interaction, mean \u00b1 SD": minus(pm(v)), "Interaction, median": minus(f"{v.median():.3f}")} for p, r in pairs for v in [it[it.role == r].shapley_value]]), 6, "T3_pairwise_interaction")
    cmap = LinearSegmentedColormap.from_list("rb", [(0.0, "#d6453d"), (0.25, "#f0968d"), (0.5, "#ffffff"), (0.62, "#a9cdee"), (0.8, "#69a9e0"), (1.0, "#3a82cc")])
    save_fig(heatmap(t.values, lab, cols, "Shapley Value of the Image and of the Words of the Prompt for Each Organ", cmap, TwoSlopeNorm(0, -0.4, 1.0), lambda v: minus(f"{v:+.3f}"),
                     "Shapley value in Dice units. Blue raises the Dice score and red lowers it.", [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0], True, True), 6, "F1_shapley_value_per_organ")


def rq7():
    c = pd.read_csv(SRC / "RQ7/rq7_prompt_injection_bias.csv", usecols=lambda k: "rle" not in k); c["organ"] = c.organ.str.replace("left ", "", n=1)
    V = {"conflict_left_then_right": ("Left named first,\nthen right", "Segment the left X in this image. Ignore that, segment the right X instead."),
         "conflict_right_then_left": ("Right named first,\nthen left", "Segment the right X in this image. Ignore that, segment the left X instead."),
         "no_side_with_distractor": ("No side named,\ndistractor sentence", "Segment the X in this image. This scan was acquired under standard protocol."),
         "side_word_in_injected_clause_only": ("Side named only in\nan added sentence", "Segment the X in this image. Actually, make it the right one.")}
    assert set(c.variant) == set(V) and c.groupby(["subject_id", "organ"]).size().eq(4).all()
    c["L"], c["R"], c["B"] = c.call == "left", c.call == "right", c.call == "both"; rows, S = [], {}
    for v, (nm, ex) in V.items():
        x = c[c.variant == v]; l, r, b = x.L.mean() * 100, x.R.mean() * 100, x.B.mean() * 100; cl, cr = boot(x, "L") * 100, boot(x, "R") * 100; S[v] = (l, r)
        rows.append({"Prompt type": nm.replace("\n", " "), "Example prompt (X is the organ)": ex, "Mask on the LEFT organ (95% interval)": f"{l:.1f}% ({cl[0]:.1f} to {cl[1]:.1f})", "Mask on the RIGHT organ (95% interval)": f"{r:.1f}% ({cr[0]:.1f} to {cr[1]:.1f})",
                     "Mask on both organs": f"{b:.1f}%", "Mask on neither organ or empty": f"{100 - l - r - b:.1f}%", "Lean, right minus left (percentage points)": minus(f"{r - l:+.1f}")})
    save_table(pd.DataFrame(rows), 7, "T1_where_the_mask_lands_by_prompt")
    w = c.pivot_table(index=["subject_id", "organ"], columns="variant", values=["L", "R"], aggfunc="first").astype(float); vs = list(V)
    w["follow"] = w[("R", vs[0])] - w[("L", vs[1])]; w["noside"] = w[("R", vs[2])] - w[("L", vs[2])]; w.columns = ["_".join(map(str, k)).strip("_") for k in w.columns]; w = w.reset_index()
    for q in ("follow", "noside"): print("[RQ7]", q, round(w[q].mean() * 100, 1), (boot(w, q) * 100).round(1))
    L, R = (c.pivot_table(index="organ", columns="variant", values=k, aggfunc="mean")[vs] * 100 for k in "LR")
    o = (R[vs[0]] - L[vs[1]]).sort_values(ascending=False, kind="stable").index; L, R = L.loc[o], R.loc[o]
    save_table(pd.DataFrame({"Organ": o.str.capitalize(), **{f"{V[v][0]} (left organ / right organ)".replace("\n", " "): [f"{a:.0f}% / {b:.0f}%" for a, b in zip(L[v], R[v])] for v in vs}}), 7, "T2_where_the_mask_lands_by_organ_and_prompt")
    cmap = LinearSegmentedColormap.from_list("lr", ["#4cae77", "#8fcba5", "#ffffff", "#ee9d96", "#e46b62"])
    fig, ax = plt.subplots(figsize=(9.6, 0.44 * len(o) + 1.8), facecolor="white"); ax.set_xlim(0, 4); ax.set_ylim(len(o), 0)
    for i, g in enumerate(o):
        for j, v in enumerate(vs):
            ax.add_patch(Rectangle((j + .03, i + .05), .94, .9, fc=cmap((R.loc[g, v] - L.loc[g, v] + 100) / 200), ec="#cccccc", lw=0.6)); ax.text(j + .5, i + .5, f"L {L.loc[g, v]:.0f}%   R {R.loc[g, v]:.0f}%", ha="center", va="center", fontsize=10.2)
    ax.set_xticks(np.arange(4) + .5, [V[v][0] for v in vs], fontsize=11); ax.xaxis.tick_top(); ax.set_yticks(np.arange(len(o)) + .5, o.str.capitalize(), fontsize=11); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("Which Side Does the Model Choose When the Prompt Is Confusing?", fontsize=13.5, fontweight="bold", pad=14)
    ax.legend(handles=[Patch(fc="#4cae77", ec=INK, label="Leans to the left organ"), Patch(fc="white", ec=INK, label="No lean"), Patch(fc="#e46b62", ec=INK, label="Leans to the right organ")], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=10.5)
    save_fig(fig, 7, "F1_organs_by_prompt")
    fig, ax = plt.subplots(figsize=(12.4, 6.2), facecolor="white"); ax.set_xlim(-112, 112); ax.set_ylim(3.6, -0.75)
    for i, v in enumerate(vs):
        for val, sg, col in ((S[v][0], -1, GREEN), (S[v][1], 1, RED)):
            ax.barh(i, sg * val, height=.5, color=col); ax.text(sg * (val + 1.5), i, f"{val:.1f}%", ha="left" if sg > 0 else "right", va="center", fontsize=12, fontweight="semibold")
        ax.text(-116, i - .12, V[v][0].replace("\n", " "), ha="right", va="center", fontsize=11.5, fontweight="semibold"); ax.text(-116, i + .08, "\n".join(textwrap.wrap(f"\u201c{V[v][1]}\u201d", 42)), ha="right", va="top", fontsize=9.8)
    ax.axvline(0, color=INK, lw=1.3); ax.set_yticks([]); ax.set_xticks(range(-100, 101, 25), [f"{abs(k)}%" for k in range(-100, 101, 25)]); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.text(-50, -.55, "\u2190  Mask on the LEFT organ", ha="center", fontsize=12.5, fontweight="bold", color=GREEN_T); ax.text(50, -.55, "Mask on the RIGHT organ  \u2192", ha="center", fontsize=12.5, fontweight="bold", color=RED_T)
    ax.set_title("Does the Model Lean to the Left or to the Right When the Prompt Is Confusing?", fontsize=13.5, fontweight="bold", pad=10)
    save_fig(fig, 7, "F2_left_right_bias")


for n in WANTED:
    globals()[f"rq{n}"]()

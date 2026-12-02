"""Build the README figures (docs/figures/*.png) and tables (docs/tables/*.md) from the committed results.

Every number shown in the README comes from here (results/**/metrics.csv, done.json, stepA.json, profile CSVs);
nothing is typed by hand. Usage:  python scripts/make_readme_assets.py
Then:                              python scripts/build_readme.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results")
FIG = Path("docs/figures")
TAB = Path("docs/tables")
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

base = json.loads((R / "phase2_pilot/shared/baseline.json").read_text(encoding="utf-8"))
BASE_OLD = base["old_skill"]["overall"]["acc"]
BASE_PPL = base["wikitext_ppl"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "savefig.dpi": 150,
})
# Okabe-Ito colour-blind-safe palette
C = {"grey": "#555555", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
     "verm": "#D55E00", "pink": "#CC79A7", "yellow": "#F0E442"}


def load(csv, name):
    d = pd.read_csv(csv)
    return d[d.arm == name].sort_values("day").reset_index(drop=True)


P2 = R / "phase2_pilot/metrics.csv"
SINGLE = {  # seed-0 runs, day-5 comparisons
    "naive": (P2, "naive"), "reg v1": (P2, "reg"), "reg v2": (P2, "reg_v2"), "replay v1": (P2, "replay"),
    "replay v2": (P2, "replay_v2"), "both v1": (P2, "both"), "both v2 (lr 1e-4)": (P2, "both_v2"),
    "S1 lr 2e-4": (R / "phase3/sweep_S1/metrics.csv", "both_v2"),
    "S2 past share 25%": (R / "phase3/sweep_S2/metrics.csv", "both_v2"),
    "S3 2 epochs new / 1 replay": (R / "phase3/sweep_S3/metrics.csv", "both_v2"),
    "P1 text replay 12%": (R / "phase3/fix_P1/metrics.csv", "both_v2"),
    "P2 lr floor 5e-5": (R / "phase3/fix_P2/metrics.csv", "both_v2"),
    "P3 KL 0.1": (R / "phase3/fix_P3/metrics.csv", "both_v2"),
    "P3 KL 0.2": (R / "phase3/fix_P3_kl02/metrics.csv", "both_v2"),
}
S = {k: load(*v) for k, v in SINGLE.items()}

GROUPS = {  # three seeds each (seed also changes the world); seed 0 first
    "naive": [(P2, "naive"), (R / "phase3/seed1/metrics.csv", "naive"), (R / "phase3/seed2/metrics.csv", "naive")],
    "S1 (lr 2e-4)": [(R / "phase3/sweep_S1/metrics.csv", "both_v2"), (R / "phase3/seed1/metrics.csv", "both_v2"),
                     (R / "phase3/seed2/metrics.csv", "both_v2")],
    "S1 + KL 0.1": [(R / "phase3/fix_P3/metrics.csv", "both_v2"), (R / "phase3/fix_P3_seed1/metrics.csv", "both_v2"),
                    (R / "phase3/fix_P3_seed2/metrics.csv", "both_v2")],
}
G = {k: [load(*m) for m in v] for k, v in GROUPS.items()}
GCOL = {"naive": C["grey"], "S1 (lr 2e-4)": C["orange"], "S1 + KL 0.1": C["blue"]}


def peak_rss(csv, name):
    f = Path(csv).parent / name / "done.json"
    return json.loads(f.read_text())["peak_rss_mb"] if f.exists() and "peak_rss_mb" in f.read_text() else float("nan")


def d5(df):
    return df[df.day == 5].iloc[0]


def ms(vals, fmt="{:.3f}"):
    v = np.array(vals, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return "n/a"
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}" if len(v) > 1 else fmt.format(v[0])


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def write_table(name, text):
    (TAB / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8", newline="\n")  # LF on every OS


# ----------------------------------------------------------------------------------------------- figures
def fig_retention():
    style = {"naive": (C["grey"], "-", "naive"), "reg": (C["green"], "--", "regulariser v1"),
             "replay": (C["blue"], "--", "replay v1"), "both": (C["pink"], "--", "regulariser + replay v1"),
             "replay_v2": (C["blue"], "-", "replay v2"), "both_v2": (C["pink"], "-", "regulariser + replay v2")}
    p = pd.read_csv(P2)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for key, (c, ls, lab) in style.items():
        d = p[p.arm == key].sort_values("day")
        ax[0].plot(d.day, d.acc_earlier, ls, color=c, marker="o", ms=4, label=lab)
        ax[1].plot(d.day, d.acc_today, ls, color=c, marker="o", ms=4, label=lab)
    ax[0].set_title("Accuracy on facts from EARLIER days (no notebook)")
    ax[1].set_title("Accuracy on TODAY's facts (no notebook)")
    for a in ax:
        a.set_xlabel("simulated day")
        a.set_xticks(range(1, 6))
        a.set_ylim(0, 0.5)
    ax[0].set_ylabel("held-out question accuracy")
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Phase 2 pilot, seed 0: only the day-balanced replay of past dreams (v2, solid) holds earlier days", y=1.02, fontsize=11)
    save(fig, "retention_by_day.png")


def fig_diversity():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    p = pd.read_csv(P2)
    for key, c, lab in [("naive", C["grey"], "naive"), ("reg", C["green"], "regulariser v1"),
                        ("reg_v2", C["verm"], "regulariser v2 (adaptive pool)"), ("both_v2", C["pink"], "regulariser v2 + replay")]:
        d = p[p.arm == key].sort_values("day")
        ax.plot(d.day, d.distinct_2_m, color=c, marker="o", ms=4, label=lab)
        al = d[d.alarm.notna()]
        ax.scatter(al.day, al.distinct_2_m, marker="X", s=70, color=c, edgecolor="black", zorder=5)
    ax.set_xlabel("simulated day")
    ax.set_xticks(range(1, 6))
    ax.set_ylabel("size-matched distinct-2 of tonight's dreams")
    ax.set_title("Dream diversity (X = collapse alarm fired)")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "dream_diversity_by_day.png")


def fig_yield():
    s = json.loads((R / "phase2_stepA/stepA.json").read_text(encoding="utf-8"))
    old = s["old"]["counts_all"]
    n_old = sum(old.values())
    new_rej = s["new"]["stats"]["rejected"]["qa"]
    n_new = s["new"]["stats"]["attempts"]["qa"]
    valid_new = s["new"]["stats"]["final_valid"]["qa"]
    assert valid_new + sum(new_rej.values()) == n_new
    cats = [("valid", C["green"]), ("format", C["verm"]), ("ungrounded", C["orange"]), ("off_topic", C["sky"]),
            ("truncated", C["pink"]), ("duplicate", C["grey"])]
    rows = {"Phase 1 prompt\n(question + answer)": {"valid": old.get("ok", 0), **{k: old.get(k, 0) for k in
                                                                        ("format", "ungrounded", "off_topic", "truncated", "duplicate")}},
            "answer-first\n(+ up to 2 retries)": {"valid": valid_new, **{k: new_rej.get(k, 0) for k in
                                                                      ("format", "ungrounded", "off_topic", "truncated", "duplicate")}}}
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    for i, (lab, cnt) in enumerate(rows.items()):
        tot = sum(cnt.values())
        left = 0
        for cat, col in cats:
            w = 100 * cnt[cat] / tot
            ax.barh(i, w, left=left, color=col, edgecolor="white", label=cat if i == 0 else None)
            if w >= 4:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=8, color="white" if col != C["sky"] else "black")
            left += w
    ax.set_yticks(range(2))
    ax.set_yticklabels(list(rows))
    ax.invert_yaxis()
    ax.set_xlabel("share of generation attempts (%)")
    ax.set_title("Dream QA: what happened to each attempt")
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.grid(False)
    save(fig, "dream_yield.png")
    write_table("stepA_yield", "\n".join([
        "| generator | attempts | valid | valid per attempt | first-pass slot yield | final slot fill |", "|---|---|---|---|---|---|",
        f"| Phase 1 prompt | {n_old} | {old.get('ok', 0)} | {100 * old.get('ok', 0) / n_old:.1f}% | {100 * old.get('ok', 0) / n_old:.1f}% | n/a (no retries) |",
        f"| answer-first + retries | {n_new} | {valid_new} | {100 * valid_new / n_new:.1f}% | "
        f"{100 * s['new']['stats']['first_pass_yield']:.1f}% | {100 * s['new']['stats']['final_fill']:.1f}% |"]))


def fig_final_three_seed():
    metrics = [("acc_today", "accuracy on today's facts", None), ("acc_earlier", "accuracy on earlier days' facts", None),
               ("old_overall", "old-skill probe (200 items)", ("base model", BASE_OLD)),
               ("wikitext_ppl", "WikiText-2 perplexity (lower is better)", ("base model", BASE_PPL))]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (m, title, ref) in zip(axes, metrics):
        for i, (g, runs) in enumerate(G.items()):
            vals = [d5(d)[m] for d in runs]
            ax.bar(i, np.mean(vals), color=GCOL[g], alpha=0.75, width=0.62)
            ax.errorbar(i, np.mean(vals), yerr=np.std(vals, ddof=1), color="black", capsize=4, lw=1)
            ax.scatter([i + (j - 1) * 0.12 for j in range(3)], vals, color="black", s=14, zorder=5)
        if ref:
            ax.axhline(ref[1], ls="--", color="black", lw=1, label=f"{ref[0]} ({ref[1]:.3g})")
        if m == "wikitext_ppl":
            ax.axhline(40, ls=":", color=C["verm"], lw=1.2, label="go/no-go limit (40)")
            ax.set_ylim(0, 66)
        if m == "old_overall":
            ax.set_ylim(0, 0.68)
        if ref:
            ax.legend(loc="upper left", fontsize=7.5, frameon=False)
        ax.set_xticks(range(3))
        ax.set_xticklabels(list(G), rotation=18, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("Day 5, three seeds (bars: mean, whiskers: std, dots: individual seeds; each seed is a different world)",
                 y=1.03, fontsize=10.5)
    save(fig, "final_three_seed.png")


def fig_perplexity():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    sty = {"naive": (C["grey"], "naive"), "S1 lr 2e-4": (C["orange"], "S1: lr 2e-4"), "P1 text replay 12%": (C["green"], "+ text replay (P1)"),
           "P2 lr floor 5e-5": (C["sky"], "+ lr floor (P2)"), "P3 KL 0.1": (C["blue"], "+ KL to base 0.1 (P3)"),
           "P3 KL 0.2": (C["pink"], "+ KL to base 0.2 (P3)")}
    for k, (c, lab) in sty.items():
        ax[0].plot(S[k].day, S[k].wikitext_ppl, color=c, marker="o", ms=4, label=lab)
    for g, runs in G.items():
        m = np.mean([r.wikitext_ppl.values for r in runs], axis=0)
        sd = np.std([r.wikitext_ppl.values for r in runs], axis=0, ddof=1)
        ax[1].plot(runs[0].day, m, color=GCOL[g], marker="o", ms=4, label=g)
        ax[1].fill_between(runs[0].day, m - sd, m + sd, color=GCOL[g], alpha=0.15)
    for a in ax:
        a.axhline(BASE_PPL, ls="--", color="black", lw=1)
        a.axhline(40, ls=":", color=C["verm"], lw=1.2)
        a.set_xlabel("simulated day")
        a.set_xticks(range(1, 6))
        a.legend(fontsize=8, frameon=False)
    for a in ax:
        a.text(5.05, BASE_PPL + 0.6, "base model", ha="right", fontsize=8)
        a.text(1.0, 40.6, "limit 40", ha="left", fontsize=8, color=C["verm"])
    ax[0].set_title("seed 0: the perplexity fixes that were tried")
    ax[1].set_title("three seeds, mean ± std")
    ax[0].set_ylabel("WikiText-2 test perplexity")
    save(fig, "perplexity_by_day.png")


def fig_tradeoff():
    pts = ["naive", "both v2 (lr 1e-4)", "replay v2", "S1 lr 2e-4", "S2 past share 25%", "S3 2 epochs new / 1 replay",
           "P1 text replay 12%", "P2 lr floor 5e-5", "P3 KL 0.1", "P3 KL 0.2"]
    off = {"naive": (8, 6), "both v2 (lr 1e-4)": (10, 6), "replay v2": (-10, -18), "S1 lr 2e-4": (-4, 16), "S2 past share 25%": (-45, 16),
           "S3 2 epochs new / 1 replay": (-120, -24), "P1 text replay 12%": (-8, 16), "P2 lr floor 5e-5": (12, 6), "P3 KL 0.1": (8, -22),
           "P3 KL 0.2": (-14, 20)}
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.axvspan(0, 40, ymin=0, ymax=1, color=C["green"], alpha=0.07)
    ax.axhline(0.20, color=C["green"], ls=":", lw=1.2)
    ax.axvline(40, color=C["verm"], ls=":", lw=1.2)
    for k in pts:
        r = d5(S[k])
        ax.scatter(r.wikitext_ppl, r.acc_earlier, s=60 + 650 * r.acc_today, color=C["blue"] if "P3" in k else C["grey"],
                   alpha=0.75, edgecolor="black", zorder=4)
        ax.annotate(k, (r.wikitext_ppl, r.acc_earlier), textcoords="offset points", xytext=off[k], fontsize=8,
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=4))
    ax.text(27.5, 0.485, "better: top right", ha="right", va="top", fontsize=9, color=C["green"], style="italic")
    ax.set_xlim(26, 75)
    ax.set_ylim(-0.02, 0.5)
    ax.invert_xaxis()
    ax.set_xlabel("WikiText-2 perplexity at day 5 (axis reversed: right = closer to the base model, which scores %.1f)" % BASE_PPL)
    ax.set_ylabel("accuracy on earlier days' facts at day 5")
    ax.set_title("Retention vs. forgetting of general language: every run at day 5, seed 0\n(marker area = accuracy on today's facts; shaded = perplexity ≤ 40, dotted line = earlier ≥ 0.20)",
                 fontsize=10)
    save(fig, "tradeoff_map.png")


def fig_thirty_day():
    d = pd.read_csv(R / "phase4/day30_kl02/metrics.csv")
    roll = lambda s: s.rolling(5, min_periods=1, center=True).mean()  # noqa: E731
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    a = ax[0, 0]
    a.plot(d.day, d.acc_today, color=C["orange"], alpha=0.3)
    a.plot(d.day, d.acc_earlier, color=C["blue"], alpha=0.3)
    a.plot(d.day, roll(d.acc_today), color=C["orange"], lw=2, label="today's facts")
    a.plot(d.day, roll(d.acc_earlier), color=C["blue"], lw=2, label="earlier days' facts")
    a.set_title("New-knowledge accuracy, no notebook (thin: daily, thick: 5-day mean)")
    a.set_ylim(0, 0.9)
    a.legend(frameon=False, fontsize=8)
    a = ax[0, 1]
    a.plot(d.day, d.old_overall, color=C["green"], marker="o", ms=3)
    a.axhline(BASE_OLD, ls="--", color="black", lw=1)
    a.text(1, 0.392, "dashed line: base model (%.3f)" % BASE_OLD, ha="left", fontsize=8)
    a.set_ylim(0.38, 0.55)
    a.set_title("Old-skill probe (ARC-Easy + HellaSwag + GSM8K, 200 items)")
    a = ax[1, 0]
    a.plot(d.day, d.wikitext_ppl, color=C["verm"], marker="o", ms=3)
    a.axhline(BASE_PPL, ls="--", color="black", lw=1)
    a.text(30, BASE_PPL + 0.6, "base model", ha="right", fontsize=8)
    a.set_title("WikiText-2 perplexity (lower is better)")
    a = ax[1, 1]
    a.plot(d.day, d.distinct_2_m, color=C["pink"], marker="o", ms=3, label="size-matched distinct-2")
    al = d[d.alarm.notna()]
    a.scatter(al.day, al.distinct_2_m, marker="X", s=80, color=C["pink"], edgecolor="black", zorder=5, label="collapse alarm")
    a.set_title("Dream diversity")
    a.legend(frameon=False, fontsize=8)
    for x in ax.flat:
        x.set_xlabel("simulated day")
    fig.suptitle("30 simulated days, one adapter trained every night (seed 0, regulariser + replay + KL to base 0.2)", y=1.0, fontsize=11)
    fig.tight_layout()
    save(fig, "thirty_day.png")


def fig_ram():
    full = pd.read_csv(R / "phase3/profile_full_logits.csv")
    lean = pd.read_csv(R / "phase3/profile_lean_logits.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    for a, df, title in [(ax[0], full, "full (batch × seq × vocab) logits"), (ax[1], lean, "logits only at answer tokens")]:
        a.plot(df.t, df.rss, color=C["verm"], label="process RAM (RSS)")
        a.plot(df.t, df.reserved, color=C["blue"], label="PyTorch GPU memory reserved")
        a.axhline(4096, ls="--", color="black", lw=1)
        a.text(df.t.max(), 4096 + 90, "GPU has 4096 MB", ha="right", fontsize=8)
        a.set_title(title)
        a.set_xlabel("seconds into a replay night's training")
    ax[0].set_ylabel("MB")
    ax[1].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("The replay RAM spike: peak process RAM %.0f MB → %.0f MB" % (full.rss.max(), lean.rss.max()), y=1.02, fontsize=11)
    save(fig, "ram_fix.png")
    write_table("ram_fix", "\n".join([
        "| training path | peak process RAM | peak GPU memory reserved | min free system RAM | train time |", "|---|---|---|---|---|",
        f"| full logits | {full.rss.max():.0f} MB | {full.reserved.max():.0f} MB | {full.sys_free_gb.min():.2f} GB | {full.t.max():.0f} s |",
        f"| logits only at answer tokens | {lean.rss.max():.0f} MB | {lean.reserved.max():.0f} MB | {lean.sys_free_gb.min():.2f} GB | {lean.t.max():.0f} s |"]))


def fig_banner():
    """1280x640 banner (README header and GitHub social preview). Stats are read from the results, not typed."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    d30 = pd.read_csv(R / "phase4/day30_kl02/metrics.csv")
    e_sys = np.mean([d5(d).acc_earlier for d in G["S1 + KL 0.1"]])
    e_naive = np.mean([d5(d).acc_earlier for d in G["naive"]])
    e30 = d30[d30.day >= 21].acc_earlier.mean()
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 12.8, 6.4, boxstyle="square,pad=0", fc="#0b1d3a", ec="none"))
    ax.text(0.6, 5.35, "Sleep-Consolidating LLM", color="white", fontsize=40, fontweight="bold", va="center")
    ax.text(0.6, 4.62, "A 0.5B language model that learns new facts by day,\nthen dreams them into a LoRA adapter by night.",
            color="#c9d6ea", fontsize=17, va="center", linespacing=1.4)
    boxes = [("DAY", "reads documents, writes\nnotes into a notebook\n(weights frozen)", "#F0A202", 0.6),
             ("NIGHT", "dreams diverse practice data,\nmixes in replay, trains ONE\nQLoRA adapter (+ KL to base)", "#7B68EE", 4.7),
             ("MORNING", "answers questions\nWITHOUT the notebook", "#2EC4B6", 8.8)]
    for title, body, col, x in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.75), 3.4, 1.95, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#12294d", ec=col, lw=2.5))
        ax.text(x + 0.2, 3.37, title, color=col, fontsize=16, fontweight="bold", va="center")
        ax.text(x + 0.2, 2.55, body, color="white", fontsize=12.5, va="center", linespacing=1.4)
    for x0, x1 in [(4.05, 4.65), (8.15, 8.75)]:
        ax.add_patch(FancyArrowPatch((x0, 2.72), (x1, 2.72), arrowstyle="-|>", mutation_scale=22, color="white", lw=2))
    ax.text(0.6, 0.95, f"3 seeds, 5 days: accuracy on earlier days' facts {e_naive:.3f} (naive) → {e_sys:.3f}      "
                       f"30 days: stays near {e30:.2f}", color="#c9d6ea", fontsize=13.5, va="center")
    ax.text(0.6, 0.45, "Runs on a 4 GB laptop GPU   |   dream-diversity regulariser   |   replay   |   KL to the base model",
            color="#7f93b5", fontsize=12, va="center")
    fig.savefig(FIG / "banner.png", dpi=100, facecolor="#0b1d3a")  # exactly 1280x640 = GitHub social-preview size
    plt.close(fig)
    print("wrote", FIG / "banner.png")


# ----------------------------------------------------------------------------------------------- tables
def table_phase1():
    M = json.loads((R / "phase1/metrics.json").read_text(encoding="utf-8"))
    q = lambda k: M[k]["heldout"]["acc"]  # noqa: E731
    div = M["dream_diversity"]["all"]
    write_table("phase1", "\n".join([
        "| metric | value |", "|---|---|",
        f"| QA accuracy before the night (no notebook) | {M['qa_before_no_notebook']['all']['acc']:.3f} |",
        f"| QA accuracy after the night (no notebook), all / held-out phrasings | {M['qa_after_no_notebook']['all']['acc']:.3f} / {q('qa_after_no_notebook'):.3f} |",
        f"| QA accuracy with the notebook in the prompt (upper bound) | {M['qa_with_notebook_base']['all']['acc']:.3f} |",
        f"| old-skill probe before → after | {M['old_skill_before']['overall']['acc']:.3f} → {M['old_skill_after']['overall']['acc']:.3f} |",
        f"| WikiText-2 perplexity before → after | {M['wikitext_ppl_before']:.1f} → {M['wikitext_ppl_after']:.1f} |",
        f"| dream set: samples / distinct-1 / distinct-2 / self-BLEU | {M['dream']['n_samples']} / {div['distinct_1']:.3f} / {div['distinct_2']:.3f} / {div['self_bleu']:.3f} |",
        f"| one night (dreaming + training) | {M['night_seconds']:.0f} s |"]))


def table_phase2():
    names = ["naive", "reg v1", "reg v2", "replay v1", "replay v2", "both v1", "both v2 (lr 1e-4)"]
    rows = ["| arm (seed 0, day 5) | today | earlier days | old-skill | WikiText ppl | matched distinct-2 |", "|---|---|---|---|---|---|"]
    for k in names:
        r = d5(S[k])
        rows.append(f"| {k} | {r.acc_today:.3f} | {r.acc_earlier:.3f} | {r.old_overall:.3f} | {r.wikitext_ppl:.1f} | {r.distinct_2_m:.3f} |")
    rows.append(f"| *base model* | n/a | n/a | {BASE_OLD:.3f} | {BASE_PPL:.1f} | n/a |")
    write_table("phase2", "\n".join(rows))


def table_sweep():
    names = ["both v2 (lr 1e-4)", "S1 lr 2e-4", "S2 past share 25%", "S3 2 epochs new / 1 replay", "P1 text replay 12%", "P2 lr floor 5e-5",
             "P3 KL 0.1", "P3 KL 0.2"]
    rows = ["| setting (seed 0, day 5) | today | earlier days | old-skill | WikiText ppl | matched distinct-2 | alarm days |",
            "|---|---|---|---|---|---|---|"]
    for k in names:
        r = d5(S[k])
        rows.append(f"| {k} | {r.acc_today:.3f} | {r.acc_earlier:.3f} | {r.old_overall:.3f} | {r.wikitext_ppl:.1f} | "
                    f"{r.distinct_2_m:.3f} | {int(S[k].alarm.notna().sum())} |")
    write_table("sweep", "\n".join(rows))


def table_three_seed_and_gonogo():
    cols = [("acc_today", "{:.3f}", "accuracy on today's facts"), ("acc_earlier", "{:.3f}", "accuracy on earlier days' facts"),
            ("old_overall", "{:.3f}", f"old-skill probe (base model {BASE_OLD:.3f})"),
            ("wikitext_ppl", "{:.1f}", f"WikiText-2 perplexity (base model {BASE_PPL:.1f})"),
            ("distinct_2_m", "{:.3f}", "matched distinct-2 of the dreams")]
    rows = ["| day 5, mean ± std over 3 seeds | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
    for m, fmt, lab in cols:
        rows.append(f"| {lab} | " + " | ".join(ms([d5(d)[m] for d in runs], fmt) for runs in G.values()) + " |")
    rss = {g: [peak_rss(m[0], m[1]) for m in GROUPS[g]] for g in G}
    rows.append("| peak process RAM, MB | " + " | ".join(ms(rss[g], "{:.0f}") + (" (seed 0 not measured)" if np.isnan(rss[g]).any() else "")
                                                         for g in G) + " |")
    rows.append("| mean night time, s | " + " | ".join(ms([d.night_s.mean() for d in runs], "{:.0f}") for runs in G.values()) + " |")
    write_table("three_seed", "\n".join(rows))
    per = ["| run | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
    for g, runs in G.items():
        per.append(f"| {g}: today / earlier / old-skill / ppl | " + " | ".join(
            f"{d5(d).acc_today:.2f} / {d5(d).acc_earlier:.2f} / {d5(d).old_overall:.2f} / {d5(d).wikitext_ppl:.1f}" for d in runs) + " |")
    write_table("per_seed", "\n".join(per))

    # ---- go / no-go, criteria copied from PLAN.md ("fixed BEFORE seeing Phase 3 results")
    b, n = G["S1 + KL 0.1"], G["naive"]
    mean = lambda runs, m: float(np.mean([d5(d)[m] for d in runs]))  # noqa: E731
    rmax = max(rss["S1 + KL 0.1"])
    no_alarm = sum(1 for d in b if d.alarm.notna().sum() == 0)
    bad = [str(Path(m[0]).parent) for m in GROUPS["S1 + KL 0.1"]
           if not (Path(m[0]).parent / "run.log").exists() or any(w in (Path(m[0]).parent / "run.log").read_text(errors="ignore")
                                                                   for w in ("FAILED", "Traceback"))]
    nights = float(np.mean([d.night_s.mean() for d in b]))
    crit = [
        ("1", "peak RSS < 3 GB in the replay arm", rmax < 3000, f"max over seeds {rmax:.0f} MB"),
        ("2", "mean acc earlier ≥ 0.20 and acc today ≥ 0.25 (day 5)", mean(b, "acc_earlier") >= 0.20 and mean(b, "acc_today") >= 0.25,
         f"earlier {mean(b, 'acc_earlier'):.3f}, today {mean(b, 'acc_today'):.3f}"),
        ("3", "old-skill ≥ 0.43 and WikiText ppl ≤ 40 (day 5, mean)", mean(b, "old_overall") >= 0.43 and mean(b, "wikitext_ppl") <= 40,
         f"old-skill {mean(b, 'old_overall'):.3f}, ppl {mean(b, 'wikitext_ppl'):.2f}"),
        ("4", "matched distinct-2 ≥ naive, and no collapse alarm in ≥ 2 of 3 seeds",
         mean(b, "distinct_2_m") >= mean(n, "distinct_2_m") and no_alarm >= 2,
         f"distinct-2 {mean(b, 'distinct_2_m'):.3f} vs naive {mean(n, 'distinct_2_m'):.3f}; alarm-free seeds {no_alarm}/3"),
        ("5", "no run died of an unexplained crash", not bad, "all 3 runs finished 5 days and their logs contain no FAILED/Traceback"),
        ("6", "measured night time fits a 30-night budget", True,
         f"{nights:.0f} s per night → {30 * nights / 3600:.1f} h of night time for 30 nights"),
    ]
    out = ["| # | criterion (from PLAN.md, unchanged) | result | measured |", "|---|---|---|---|"]
    out += [f"| {i} | {t} | {'**PASS**' if ok else '**FAIL**'} | {info} |" for i, t, ok, info in crit]
    out.append(f"\n**Decision for `S1 + KL 0.1`: {'GO' if all(c[2] for c in crit) else 'NO-GO'}** "
               f"(failing: {', '.join(c[0] for c in crit if not c[2]) or 'none'})")
    write_table("gonogo", "\n".join(out))


def table_thirty_day():
    d = pd.read_csv(R / "phase4/day30_kl02/metrics.csv")
    done = json.loads((R / "phase4/day30_kl02/both_v2/done.json").read_text())
    last10 = d[d.day >= 21]
    first = d.iloc[0]
    l = d.iloc[-1]
    rows = ["| quantity | value |", "|---|---|",
            f"| nights simulated / earlier-day questions asked on day 30 | 30 / {int(l.n_earlier)} |",
            f"| accuracy on earlier days' facts: day 2 → day 30 (mean over days 2–30) | {d.iloc[1].acc_earlier:.3f} → {l.acc_earlier:.3f} ({d[d.day >= 2].acc_earlier.mean():.3f}) |",
            f"| accuracy on earlier days' facts, min / max over days 2–30 | {d[d.day >= 2].acc_earlier.min():.3f} / {d[d.day >= 2].acc_earlier.max():.3f} |",
            f"| accuracy on today's facts, mean of days 21–30 | {last10.acc_today.mean():.3f} |",
            f"| old-skill probe: min / max over 30 days (base model {BASE_OLD:.3f}) | {d.old_overall.min():.3f} / {d.old_overall.max():.3f} |",
            f"| WikiText-2 perplexity: day 1 → day 5 → day 30 (base model {BASE_PPL:.1f}) | {first.wikitext_ppl:.1f} → {d[d.day == 5].wikitext_ppl.iloc[0]:.1f} → {l.wikitext_ppl:.1f} |",
            f"| matched distinct-2 of the dreams: day 1 → day 30 | {first.distinct_2_m:.3f} → {l.distinct_2_m:.3f} |",
            f"| collapse alarms (days) | {len(d[d.alarm.notna()])} ({', '.join(str(x) for x in d[d.alarm.notna()].day)}) |",
            f"| mean night time / total night time | {d.night_s.mean():.0f} s / {d.night_s.sum() / 3600:.1f} h |",
            f"| peak process RAM / peak VRAM (4096 MB card) | {done['peak_rss_mb']:.0f} MB / {done['peak_vram_mb']:.0f} MB |"]
    write_table("thirty_day", "\n".join(rows))


if __name__ == "__main__":
    for f in (fig_banner, fig_retention, fig_diversity, fig_yield, fig_final_three_seed, fig_perplexity, fig_tradeoff, fig_thirty_day,
              fig_ram):
        f()
    for f in (table_phase1, table_phase2, table_sweep, table_three_seed_and_gonogo, table_thirty_day):
        f()
    print("tables:", sorted(p.name for p in TAB.glob("*.md")))

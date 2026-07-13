"""
UEFDS HTML Run Report

Turns a completed run (baseline + Stage 1 result + compression + Stage 2
result, all as returned by the public API — never by scraping printed
text) into one self-contained HTML file: a plain-English, generation-by-
generation narration of what the algorithm actually did, plus the same
tree/fitness/presence charts `visualization.py` already produces, embedded
inline so the file needs no network access or separate image folder.

Nothing in Stage 1/2 depends on this module; it's a pure read-only view
over their result dicts, so it stays compatible with new fields without
needing changes there.
"""

from __future__ import annotations
import base64
import html as _html
import io


def _fig_to_data_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def _esc(s) -> str:
    return _html.escape(str(s))


# ---------------------------------------------------------------------
# Narration: Stage 1 (per-generation, from EvolutionHistory — structured
# data, not printed text)
# ---------------------------------------------------------------------

def _narrate_stage1(history, n_raw_features: int, iv_gen_history: dict | None):
    """Displays the best NEWLY-CREATED formula each generation (record.generation
    == gen), not the overall running-best -- under elitism, the running champion
    gets cloned forward unchanged once nothing beats it, and showing that same
    formula/tree again for every held generation reads as redundant (the same
    formula literally repeated verbatim across several entries in a row). The
    "new best" pill and filled/hollow dot still track whether the OVERALL
    champion changed, so you can see both what was actually bred this round and
    whether it moved the needle."""
    gens = sorted(history.generation_population_ids.keys())
    entries = []
    prev_champion_id = None
    for gen in gens:
        ids = history.generation_population_ids[gen]
        new_ids = [tid for tid in ids if history.records[tid].generation == gen]
        champion_id = history.generation_best_id[gen]
        champion = history.records[champion_id]

        if new_ids:
            display_id = max(new_ids, key=lambda tid: history.records[tid].fitness
                              if history.records[tid].fitness is not None else float("-inf"))
        else:
            display_id = champion_id  # degenerate: nothing new this round, fall back
        display = history.records[display_id]

        if gen == 0:
            lede = (f"Random initial population: {len(ids)} formulas built directly "
                     f"from the {n_raw_features} raw feature(s).")
        else:
            lede = f"{len(new_ids)} new formula(s) bred from generation {gen - 1}'s survivors."

        if champion_id == prev_champion_id:
            verdict = (f"Best new formula this round scored {display.fitness:.3f}, but the "
                       f"reigning best (born generation {champion.generation}, fitness "
                       f"{champion.fitness:.3f}) still holds overall.")
            changed = False
        else:
            verdict = f"New overall best: fitness {champion.fitness:.3f}."
            changed = True

        iv_note = None
        if iv_gen_history and gen in iv_gen_history:
            iv_note = f"IV store: {iv_gen_history[gen]['overall_iv']:.3f} mean IV across qualifying features."

        entries.append({
            "gen": gen, "lede": lede, "verdict": verdict, "changed": changed,
            "champion_id": champion_id, "champion": display,
            "n_new": len(new_ids), "pop_size": len(ids), "iv_note": iv_note,
        })
        prev_champion_id = champion_id
    return entries


def _narrate_stage2(selection_history):
    gens = sorted(selection_history.generation_population_ids.keys())
    entries = []
    prev_best_id = None
    for gen in gens:
        ids = selection_history.generation_population_ids[gen]
        best_id = selection_history.generation_best_id[gen]
        rec = selection_history.records[best_id]
        changed = best_id != prev_best_id
        entries.append({
            "gen": gen, "pop_size": len(ids), "best_id": best_id, "rec": rec,
            "changed": changed,
        })
        prev_best_id = best_id
    return entries


# ---------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------

_CSS = """
:root {
  --paper: #eef0ec; --surface: #ffffff; --ink: #16201a; --muted: #5b6a5e;
  --line: #d9ded4; --accent: #a9782b; --accent-ink: #ffffff;
  --good: #2e7d4f; --warn: #a6321d;
  --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, "SFMono-Regular", monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #11150f; --surface: #171c15; --ink: #e7ece2; --muted: #96a390;
    --line: #2b322a; --accent: #e0b24a; --accent-ink: #171200;
    --good: #57c285; --warn: #e2735a;
  }
}
:root[data-theme="dark"] {
  --paper: #11150f; --surface: #171c15; --ink: #e7ece2; --muted: #96a390;
  --line: #2b322a; --accent: #e0b24a; --accent-ink: #171200;
  --good: #57c285; --warn: #e2735a;
}
:root[data-theme="light"] {
  --paper: #eef0ec; --surface: #ffffff; --ink: #16201a; --muted: #5b6a5e;
  --line: #d9ded4; --accent: #a9782b; --accent-ink: #ffffff;
  --good: #2e7d4f; --warn: #a6321d;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--paper); color: var(--ink); font-family: var(--sans);
  line-height: 1.55;
}
.wrap { max-width: 980px; margin: 0 auto; padding: 2.5rem 1.5rem 6rem; }
.masthead { margin-bottom: 2.5rem; }
.eyebrow {
  font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--accent); margin: 0 0 0.5rem;
}
h1 { font-family: var(--mono); font-size: clamp(1.5rem, 3vw, 2.1rem); margin: 0 0 0.35rem; text-wrap: balance; }
.subtitle { color: var(--muted); margin: 0; font-size: 0.95rem; }

.stat-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 1px;
  background: var(--line); border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
  margin: 1.75rem 0 0;
}
.stat { background: var(--surface); padding: 0.9rem 1rem; }
.stat .label { font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
.stat .value { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 1.15rem; margin-top: 0.2rem; }
.stat .value.good { color: var(--good); }
.stat .delta { font-size: 0.78rem; color: var(--muted); margin-top: 0.15rem; }

section.stage { margin-top: 3rem; }
.stage-head { display: flex; align-items: baseline; gap: 0.7rem; margin-bottom: 0.35rem; }
.stage-num {
  font-family: var(--mono); font-size: 0.75rem; color: var(--accent-ink); background: var(--accent);
  border-radius: 999px; padding: 0.12rem 0.55rem; letter-spacing: 0.03em;
}
.stage-head h2 { font-family: var(--mono); font-size: 1.2rem; margin: 0; }
.stage-summary { color: var(--muted); max-width: 65ch; margin: 0.4rem 0 1.3rem; }

.timeline { border-left: 2px solid var(--line); margin-left: 0.55rem; padding-left: 1.3rem; }
.entry { position: relative; padding-bottom: 1.35rem; }
.entry:last-child { padding-bottom: 0; }
.entry::before {
  content: ""; position: absolute; left: -1.62rem; top: 0.35rem; width: 9px; height: 9px;
  border-radius: 50%; background: var(--paper); border: 2px solid var(--line);
}
.entry.changed::before { background: var(--accent); border-color: var(--accent); }
.entry-head { display: flex; align-items: baseline; gap: 0.6rem; flex-wrap: wrap; }
.gen-tag { font-family: var(--mono); font-size: 0.85rem; color: var(--muted); }
.entry.changed .gen-tag { color: var(--ink); font-weight: 600; }
.pill {
  font-family: var(--mono); font-size: 0.68rem; padding: 0.08rem 0.5rem; border-radius: 999px;
  border: 1px solid var(--line); color: var(--muted);
}
.pill.changed { border-color: var(--accent); color: var(--accent); }
.entry p { margin: 0.35rem 0 0; color: var(--ink); }
.entry p.narration { color: var(--muted); }
.formula {
  font-family: var(--mono); font-size: 0.83rem; background: var(--surface); border: 1px solid var(--line);
  border-radius: 6px; padding: 0.5rem 0.7rem; margin-top: 0.5rem; overflow-x: auto; white-space: pre;
}
details.tree { margin-top: 0.5rem; }
details.tree summary {
  cursor: pointer; font-family: var(--mono); font-size: 0.75rem; color: var(--muted); user-select: none;
}
details.tree summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
details.tree img { max-width: 100%; margin-top: 0.5rem; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }

.chart-figure { margin: 1.2rem 0; }
.chart-figure img { max-width: 100%; display: block; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
.chart-figure figcaption { font-size: 0.8rem; color: var(--muted); margin-top: 0.4rem; }

table.result-table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; font-size: 0.88rem; }
table.result-table th, table.result-table td { text-align: left; padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--line); }
table.result-table th { color: var(--muted); font-weight: 500; font-size: 0.75rem; letter-spacing: 0.04em; text-transform: uppercase; }
table.result-table td.num { font-family: var(--mono); font-variant-numeric: tabular-nums; }
table.result-table td.formula-cell { font-family: var(--mono); font-size: 0.82rem; }

.overflow-x { overflow-x: auto; }
a { color: var(--accent); }
"""


def generate_run_report(
    output_path: str,
    dataset_name: str,
    task: str,
    X_raw_shape: tuple,
    baseline_result: dict | None,
    stage1_result: dict,
    candidates: list,
    stage2_result: dict,
    figures: dict | None = None,
) -> str:
    """Writes a self-contained HTML narration of one full run to output_path.

    baseline_result: return value of reporting.print_baseline_performance /
        model_engine.evaluate_subset over all raw features (or None to skip
        the baseline stat).
    figures: optional dict of {caption: matplotlib Figure} — e.g. from
        visualization.plot_tree / plot_fitness_evolution / plot_feature_presence
        — embedded as PNGs. Typically the best-tree, fitness-evolution, and
        feature-presence figures from visualization.py.
    """
    history = stage1_result["evolution_history"]
    trees_by_id = stage1_result["trees_by_id"]
    hof = stage1_result["hall_of_fame"]
    iv_gen_history = stage1_result.get("iv_gen_history")
    feature_names_used = stage1_result["feature_names_used"]
    metric_name = "AUC" if task == "classification" else "R^2"

    s1_entries = _narrate_stage1(history, stage1_result["n_raw_features"], iv_gen_history)
    s2_entries = _narrate_stage2(stage2_result["selection_history"])

    final_perf = stage2_result["final_metrics"]["performance"]
    baseline_perf = baseline_result["performance"] if baseline_result else None
    delta = (final_perf - baseline_perf) if baseline_perf is not None else None

    figures = figures or {}
    fig_html = ""
    for caption, fig in figures.items():
        fig_html += (f'<figure class="chart-figure"><img src="{_fig_to_data_uri(fig)}" '
                     f'alt="{_esc(caption)}"><figcaption>{_esc(caption)}</figcaption></figure>\n')

    # --- stat strip ---
    stats = [
        ("Dataset", dataset_name, None),
        ("Rows x raw features", f"{X_raw_shape[0]} x {X_raw_shape[1]}", None),
        ("Task", task, None),
    ]
    if baseline_perf is not None:
        stats.append((f"Baseline {metric_name}", f"{baseline_perf:.4f}", None))
    stats.append((f"Final {metric_name}", f"{final_perf:.4f}",
                   (f"{'+' if delta >= 0 else ''}{delta:.4f} vs. baseline" if delta is not None else None)))
    stats.append(("Final feature count", str(stage2_result["final_metrics"]["n_features"]),
                   f"of {X_raw_shape[1]} raw"))

    stat_html = ""
    for label, value, note in stats:
        good_class = " good" if label.startswith("Final") and delta is not None and delta >= 0 else ""
        note_html = f'<div class="delta">{_esc(note)}</div>' if note else ""
        stat_html += (f'<div class="stat"><div class="label">{_esc(label)}</div>'
                       f'<div class="value{good_class}">{_esc(value)}</div>{note_html}</div>\n')

    # --- Stage 1 timeline ---
    s1_html = ""
    for e in s1_entries:
        pill = '<span class="pill changed">new best</span>' if e["changed"] else '<span class="pill">held</span>'
        iv_p = f'<p class="narration">{_esc(e["iv_note"])}</p>' if e["iv_note"] else ""
        s1_html += f"""
        <div class="entry{' changed' if e['changed'] else ''}">
          <div class="entry-head"><span class="gen-tag">Gen {e['gen']}</span>{pill}
            <span class="pill">pop {e['pop_size']}</span></div>
          <p class="narration">{_esc(e['lede'])} {_esc(e['verdict'])}</p>
          {iv_p}
          <div class="formula">{_esc(e['champion'].formula)}</div>
          <details class="tree"><summary>ascii tree</summary><div class="formula">{_esc(e['champion'].ascii_tree)}</div></details>
        </div>"""

    # --- Stage 2 timeline ---
    s2_html = ""
    for e in s2_entries:
        rec = e["rec"]
        pill = '<span class="pill changed">new best</span>' if e["changed"] else '<span class="pill">held</span>'
        formulas_html = "".join(f"<div>{_esc(f)}</div>" for f in rec["formulas"])
        s2_html += f"""
        <div class="entry{' changed' if e['changed'] else ''}">
          <div class="entry-head"><span class="gen-tag">Gen {e['gen']}</span>{pill}
            <span class="pill">{rec['n_features']} features</span>
            <span class="pill">perf {rec['performance']:.3f}</span></div>
          <p class="narration">Best subset this generation, origin: {_esc(rec['origin_op'])}.</p>
          <div class="formula">{formulas_html}</div>
        </div>"""

    # --- final result table ---
    final_rows = "".join(
        f'<tr><td class="formula-cell">{_esc(f)}</td></tr>'
        for f in stage2_result["best_formulas"]
    )

    doc = f"""<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UEFDS Run Report — {_esc(dataset_name)}</title>
<style>{_CSS}</style>
<div class="wrap">
  <header class="masthead">
    <p class="eyebrow">UEFDS run report</p>
    <h1>{_esc(dataset_name)}</h1>
    <p class="subtitle">Generation-by-generation record of what Stage 1 discovery, compression, and
      Stage 2 selection actually did on this run — read top to bottom, or jump by stage.</p>
    <div class="stat-strip">{stat_html}</div>
  </header>

  <section class="stage">
    <div class="stage-head"><span class="stage-num">1</span><h2>Stage 1 — Feature Discovery</h2></div>
    <p class="stage-summary">Started from {stage1_result['n_raw_features']} raw feature(s){
      ' after the IV pre-filter' if iv_gen_history else ''
    }. Each generation breeds new formulas from the fittest survivors (subtree swap, merge, mutation) —
      a filled dot on the timeline marks generations where a new formula actually beat the reigning best;
      a hollow dot means the incumbent held.</p>
    {fig_html}
    <div class="timeline">{s1_html}</div>
  </section>

  <section class="stage">
    <div class="stage-head"><span class="stage-num">2</span><h2>Compression</h2></div>
    <p class="stage-summary">{len(hof.by_overall)} Hall of Fame formulas were correlation-clustered and
      reduced to <strong>{len(candidates)}</strong> distinct candidate feature(s) — near-duplicates
      (|correlation| above the clustering threshold) collapse down to their single fittest representative.</p>
  </section>

  <section class="stage">
    <div class="stage-head"><span class="stage-num">3</span><h2>Stage 2 — Feature Selection</h2></div>
    <p class="stage-summary">Each generation evaluates candidate subsets by actually training XGBoost with
      cross-validation, then breeds the next round's subsets from the fittest (crossover, union-merge, mutation).</p>
    <div class="timeline">{s2_html}</div>
  </section>

  <section class="stage">
    <div class="stage-head"><span class="stage-num">4</span><h2>Result</h2></div>
    <p class="stage-summary">Final selected feature set, {stage2_result['final_metrics']['n_features']} feature(s),
      {metric_name} {final_perf:.4f}{f" ({'+' if delta>=0 else ''}{delta:.4f} vs. the {baseline_perf:.4f} raw-feature baseline)" if delta is not None else ""}.</p>
    <div class="overflow-x">
      <table class="result-table"><thead><tr><th>Formula</th></tr></thead><tbody>{final_rows}</tbody></table>
    </div>
  </section>
</div>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return output_path

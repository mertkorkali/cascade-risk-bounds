#!/usr/bin/env python3
"""export_benchmark_tables.py records the data and the styling of five Matplotlib panels and writes them as plain-text
tables and a manifest, so that the panels can be drawn again with pgfplots (TikZ).

The letters a to e name the five recorded panels in this script. Panels b, c, and e belong to the summary figure, and
panels a and d do not.
  a  exceedance curves at 7, 12, and 19 h on the IEEE 118-bus system (a_h*.dat and a_curves_full_grid.dat), drawn by
     hourly_risk.py --figs-only from hourly_risk_results.json; not in the summary figure
  b  gain of one calibration across cascade generations (b_*.dat), drawn by joint_calibration.py; panel (b) of the
     summary figure
  c  surrogate bias and randomized routing (c_*.dat), drawn by surrogate_bias_and_cost.py; panel (c) of the summary
     figure
  d  warm starts against independent subset simulation (d_independent_sus.dat, d_warm_start.dat, d_returned_to_sus.dat,
     and d_fallbacks_by_hour.dat), drawn by warm_start.py; not in the summary figure
  e  false acceptances under optional stopping (e_anytime_valid.dat, e_known_v.dat, and e_estimated_variance.dat), drawn
     by early_stopping.py; panel (e) of the summary figure draws e_estimated_variance.dat
The other tables of the summary figure come from scripts that do not use Matplotlib: export_panel_a.py (panel (a)),
export_panel_d.py (panel (d)), variance_safeguard.py (panel (e)), and verified_actions.py, n1_dispatch.py, and
n1_dispatch_with_risk_limit.py (panel (f)).

Deletion. Before it writes, this script deletes manifest.json and the tables of the panels that it exports, which the
dictionary WRITTEN lists. It touches no other table, so the scripts can run in any order.

The PDFs in reference_figures/ are the Matplotlib renders of the five recorded panels. The panel scripts are not modified.
PANELS gives, for each recorded panel, its script and a title. The panel scripts set the sizes of their plots in inches, and
the manifest gives them as size_in.

Usage, from the repository folder (always with python3 -I):
  python3 -I summary_figure/export_benchmark_tables.py
      copy the repository to build/pgf_run/, run the five panel scripts there (about 2 minutes, one process each), and export
  python3 -I summary_figure/export_benchmark_tables.py --only a,e
      the same for a subset of the panels (the export covers every capture present)
  python3 -I summary_figure/export_benchmark_tables.py --export-only
      write the tables again from the captures in build/pgf_capture/
  python3 -I summary_figure/export_benchmark_tables.py --worker <p>
      (internal) run the script of panel p under the recorder

How the capture works
  * The panel scripts are run UNCHANGED with runpy.run_path(..., run_name="__main__") from build/pgf_run/, a fresh
    copy of the repository, with the working directory set there and the Agg backend. Each script runs in its own
    Python process, so that its rcParams start from Matplotlib's defaults exactly as in a standalone run. The thread
    variables that hourly_risk.py and warm_start.py set in their first lines are set before NumPy is imported
    (NumPy is already loaded by the recorder, so the scripts' own settings would come too late).
  * Matplotlib Axes and Figure methods (plot, semilogy, errorbar, boxplot, axhline, text, legend, set_*scale,
    set_*lim, set_*ticks, set_*ticklabels, set_*label, grid, tick_params, add_axes, savefig, ...) and
    Spine.set_visible are wrapped. Every top-level call a script makes is recorded with its arguments (data
    included) and the ids of the artists it returns; calls made inside other Matplotlib calls are not logged.
  * When a figure is saved, the call log and a dump of the resolved artists (data, colors, alpha, line styles and
    dash patterns, markers and their geometry, ticks and tick labels, axis labels, legend, texts, spines, grid,
    rcParams) are stored under the output file name. Only the outputs of the five recorded panels are kept.
  * A few values printed on the panels are computed by the scripts but reach Matplotlib only as formatted text
    (panel c's accurate-model shares). Those are taken from the script's namespace returned by runpy and written to
    tables of their own, so every printed number can be recomputed from the tables.

Outputs
  tables/summary_figure/         the tables of b, c, and e that the summary figure draws
  tables/method_benchmarks/      the other tables of b, c, d, and e
  tables/dc_model_studies/       the tables of a
      One plain-text table per plotted series (header row, space-separated columns), and further tables, which are not
      plotted, for the numbers printed on the panels.
  tables/manifest.json           axes, ticks, labels, series styles, reference lines, texts, legend, box-plot
                                 statistics, figure sizes, and notes on what each panel shows
  build/pgf_run/                 the copy of the repository in which the scripts ran (their PDFs land here)
  build/pgf_capture/             raw captures panel_<p>.json (call log, artist dump, namespace values), the logs
                                 panel_<p>.log, and run_vs_reference.json, which compares the PDFs in build/pgf_run/
                                 with summary_figure/reference_figures/ (needs PyMuPDF; left out if it is not installed)
"""
import functools
import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
if "--worker" not in sys.argv:                  # a worker uses the scripts and the folders.py of the copy in RUN
    sys.path.insert(0, HERE)
    import folders                              # paths of the tables
REPO = HERE                                     # the repository, which the workers use as a copy
RUN = os.path.join(HERE, "build", "pgf_run")
CAP = os.path.join(HERE, "build", "pgf_capture")
OUT = os.path.join(HERE, "tables")
REF_DIR = os.path.join(REPO, "summary_figure", "reference_figures")

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

PANELS = {
    "a": dict(script="dc_model_studies/hourly_risk.py", argv=["--figs-only"], output="hourly_risk.pdf",
              reference="hourly_risk.pdf",
              title="Hourly ENS exceedance at 7, 12, and 19 h (not in the summary figure)",
              env_setdefault={k: "1" for k in THREADS}),                 # as the script sets them (setdefault)
    "b": dict(script="method_benchmarks/joint_calibration.py", argv=[], output="joint_calibration.pdf",
              reference="joint_calibration.pdf",
              title="Joint calibration gain, synthetic errors"),
    "c": dict(script="method_benchmarks/surrogate_bias_and_cost.py", argv=[], output="surrogate_bias.pdf",
              reference="surrogate_bias.pdf",
              title="Random accurate runs remove the bias"),
    "d": dict(script="method_benchmarks/warm_start.py", argv=[], output="warm_start.pdf",
              reference="warm_start.pdf",
              title="Warm starts cut the sweep ninefold (not in the summary figure)",
              env_set={k: "1" for k in THREADS + ("NUMEXPR_NUM_THREADS",)}),  # as the script sets them (forced)
    "e": dict(script="method_benchmarks/early_stopping.py", argv=[], output="false_acceptances.pdf",
              reference="false_acceptances.pdf",
              title="Classical bounds fail at adaptive stops (the summary figure draws the curve with the estimated "
                    "variance next to those of variance_safeguard.py)"),
}

# tables that this script writes for each recorded panel, with their folder below tables/ if no panel of the summary
# figure draws them; before an export it deletes these tables of the exported panels and no others
WRITTEN = {
    "a": ("dc_model_studies", [f"a_h{h}_{c}.dat" for h in ("07", "12", "19") for c in ("hourly", "annual")] + ["a_curves_full_grid.dat"]),
    "b": ("method_benchmarks", [f"b_{c}_{k}.dat" for c in ("gauss_r05", "gauss_r08", "t3_r05", "t3_r08") for k in ("curve", "points")]
          + ["b_gain_by_seed.dat"]),
    "c": ("method_benchmarks", [f"c_relerr_{c}.dat" for c in ("surrogate_only", "preset_margin", "random_routing", "direct_mc")]
          + ["c_boxstats.dat", "c_means.dat", "c_shares.dat", "c_share_by_repetition.dat"]),
    "d": ("method_benchmarks", ["d_independent_sus.dat", "d_warm_start.dat", "d_returned_to_sus.dat", "d_fallbacks_by_hour.dat"]),
    "e": ("method_benchmarks", ["e_anytime_valid.dat", "e_known_v.dat", "e_estimated_variance.dat"]),
}
STUDY = {name: study for study, names in WRITTEN.values() for name in names}


# =====================================================================================================================
# generic helpers (no Matplotlib import at module level: the worker must set thread variables first)
# =====================================================================================================================
def fnum(v):
    v = float(v)
    if math.isfinite(v):
        return v
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


def sanitize(o, _d=0):
    """Convert to strict-JSON types: NumPy scalars and arrays, tuples, non-finite floats."""
    if _d > 60:
        return repr(o)[:200]
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, int):
        return int(o)
    if isinstance(o, float):
        return fnum(o)
    tname = type(o).__module__
    if tname == "numpy":
        import numpy as np
        if isinstance(o, np.ndarray):
            return sanitize(o.tolist(), _d + 1)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return fnum(o)
    if isinstance(o, dict):
        return {str(k): sanitize(v, _d + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple, range)):
        return [sanitize(x, _d + 1) for x in o]
    return repr(o)[:200]


# =====================================================================================================================
# recorder (worker process)
# =====================================================================================================================
_DEPTH = [0]


def transform_kind(tr, ax):
    if tr is None:
        return None
    if ax is not None:
        cands = (("data", ax.transData), ("axes", ax.transAxes), ("figure", ax.figure.transFigure),
                 ("x data, y axes (axvline/xaxis grid)", ax.get_xaxis_transform(which="grid")),
                 ("x axes, y data (axhline/yaxis grid)", ax.get_yaxis_transform(which="grid")))
        for name, t in cands:
            if tr is t:
                return name
    return "other:" + type(tr).__name__


def ser(o, ax=None, _d=0):
    """Serialize call arguments; artists become ids, transforms become names."""
    from matplotlib.artist import Artist
    from matplotlib.transforms import Transform
    if _d > 40:
        return {"__repr__": repr(o)[:200]}
    try:
        if o is None or isinstance(o, (bool, str, int, float)):
            return o
        if type(o).__module__ == "numpy":
            return sanitize(o)
        if isinstance(o, range):
            return list(o)
        if isinstance(o, Artist):
            return {"__artist__": type(o).__name__, "id": id(o)}
        if isinstance(o, Transform):
            return {"__transform__": transform_kind(o, ax)}
        if isinstance(o, (list, tuple)):
            return [ser(x, ax, _d + 1) for x in o]
        if isinstance(o, dict):
            return {str(k): ser(v, ax, _d + 1) for k, v in o.items()}
        if isinstance(o, os.PathLike):
            return os.fspath(o)
    except Exception as exc:                                   # the recorder must never break a script
        return {"__repr__": repr(o)[:200], "__error__": str(exc)}
    return {"__repr__": repr(o)[:200]}


def describe(ret, _d=0):
    """Describe a call's return value by artist ids (containers and dicts are walked)."""
    import numpy as np
    from matplotlib.artist import Artist
    from matplotlib.container import Container, ErrorbarContainer
    if _d > 10:
        return {"repr": repr(ret)[:200]}
    if ret is None or isinstance(ret, (bool, int, float, str)):
        return ret
    if isinstance(ret, Artist):
        return {"artist": type(ret).__name__, "id": id(ret)}
    if isinstance(ret, ErrorbarContainer):
        data_line, caplines, barlinecols = ret.lines
        return {"container": "ErrorbarContainer", "label": ret.get_label(), "has_xerr": bool(ret.has_xerr),
                "has_yerr": bool(ret.has_yerr), "data_line": id(data_line) if data_line is not None else None,
                "caplines": [id(c) for c in caplines], "barlinecols": [id(c) for c in barlinecols]}
    if isinstance(ret, Container):
        return {"container": type(ret).__name__, "label": ret.get_label(), "children": [describe(c, _d + 1) for c in ret]}
    if isinstance(ret, dict):
        return {str(k): describe(v, _d + 1) for k, v in ret.items()}
    if isinstance(ret, (list, tuple)):
        return [describe(x, _d + 1) for x in ret]
    if isinstance(ret, (np.ndarray, np.generic)):
        return sanitize(ret)
    return {"repr": repr(ret)[:200]}


def hexa(c):
    from matplotlib.colors import to_hex, to_rgba
    try:
        r = to_rgba(c)
    except Exception:
        return {"value": repr(c)}
    return {"hex": to_hex(r, keep_alpha=False), "alpha": float(r[3]), "rgba": [float(x) for x in r]}


def bbox_bp(bb, f72):
    return [bb.x0 * f72, bb.y0 * f72, bb.x1 * f72, bb.y1 * f72]


def marker_geometry(line):
    import numpy as np
    m = line._marker
    code = m.get_marker()
    if code in (None, "None", "none", "", " ") or line.get_markersize() == 0:
        return None
    path, tr = m.get_path(), m.get_transform()
    v = tr.transform(path.vertices) * line.get_markersize()          # Line2D.draw scales the marker path by ms (pt)
    return dict(filled=bool(m.is_filled()), vertices_bp=np.round(v, 6).tolist(),
                codes=path.codes.tolist() if path.codes is not None else None,
                xmin_bp=float(v[:, 0].min()), xmax_bp=float(v[:, 0].max()),
                ymin_bp=float(v[:, 1].min()), ymax_bp=float(v[:, 1].max()))


def dump_line(l, ax):
    import numpy as np
    x, y = l.get_xdata(orig=True), l.get_ydata(orig=True)
    dp = getattr(l, "_dash_pattern", None)
    return dict(id=id(l), type=type(l).__name__, label=l.get_label(), transform=transform_kind(l.get_transform(), ax),
                x=sanitize(np.asarray(x).tolist()), y=sanitize(np.asarray(y).tolist()),
                color=hexa(l.get_color()), alpha=l.get_alpha(), linestyle=l.get_linestyle(),
                dash_pattern=None if not dp else [float(dp[0]), None if dp[1] is None else [float(v) for v in dp[1]]],
                linewidth=float(l.get_linewidth()), drawstyle=l.get_drawstyle(), marker=str(l.get_marker()),
                markersize=float(l.get_markersize()), markeredgecolor=hexa(l.get_markeredgecolor()),
                markerfacecolor=hexa(l.get_markerfacecolor()), markeredgewidth=float(l.get_markeredgewidth()),
                fillstyle=l.get_fillstyle(), markevery=sanitize(l.get_markevery()), zorder=float(l.get_zorder()),
                visible=bool(l.get_visible()), clip_on=bool(l.get_clip_on()), solid_capstyle=str(l.get_solid_capstyle()),
                dash_capstyle=str(l.get_dash_capstyle()), solid_joinstyle=str(l.get_solid_joinstyle()),
                dash_joinstyle=str(l.get_dash_joinstyle()), marker_geometry=marker_geometry(l))


def dump_collection(c, ax):
    import numpy as np
    from matplotlib.collections import LineCollection
    d = dict(id=id(c), type=type(c).__name__, label=c.get_label(), transform=transform_kind(c.get_transform(), ax),
             zorder=float(c.get_zorder()), alpha=c.get_alpha(), visible=bool(c.get_visible()),
             linewidths=sanitize(np.asarray(c.get_linewidths())), linestyles=sanitize(c.get_linestyles()),
             edgecolors=[hexa(x) for x in c.get_edgecolors()], facecolors=[hexa(x) for x in c.get_facecolors()],
             capstyle=getattr(getattr(c, "_capstyle", None), "name", None),      # None = renderer default (butt)
             joinstyle=getattr(getattr(c, "_joinstyle", None), "name", None))
    if isinstance(c, LineCollection):
        d["segments"] = [sanitize(np.asarray(s)) for s in c.get_segments()]
    else:
        d["offsets"] = sanitize(np.asarray(c.get_offsets()))
        d["sizes"] = sanitize(np.asarray(c.get_sizes())) if hasattr(c, "get_sizes") else None
    return d


def dump_patch(p, ax):
    path = p.get_path()
    v = p.get_patch_transform().transform(path.vertices)
    return dict(id=id(p), type=type(p).__name__, label=p.get_label(),
                transform=transform_kind(p.get_data_transform(), ax), vertices=sanitize(v),
                codes=path.codes.tolist() if path.codes is not None else None, facecolor=hexa(p.get_facecolor()),
                edgecolor=hexa(p.get_edgecolor()), linewidth=float(p.get_linewidth()), linestyle=str(p.get_linestyle()),
                alpha=p.get_alpha(), zorder=float(p.get_zorder()), fill=bool(p.get_fill()), visible=bool(p.get_visible()),
                hatch=p.get_hatch(), joinstyle=str(p.get_joinstyle()), capstyle=str(p.get_capstyle()))


def dump_text(t, ax, renderer, f72):
    from matplotlib.text import Annotation
    d = dict(id=id(t), type=type(t).__name__, text=t.get_text(), position=sanitize(list(t.get_position())),
             transform=transform_kind(t.get_transform(), ax), ha=t.get_horizontalalignment(),
             va=t.get_verticalalignment(), multialignment=getattr(t, "_multialignment", None),
             rotation=float(t.get_rotation()), fontsize=float(t.get_fontsize()), fontfamily=sanitize(t.get_fontfamily()),
             fontname=t.get_fontname(), fontweight=sanitize(t.get_fontweight()), fontstyle=t.get_fontstyle(),
             color=hexa(t.get_color()), alpha=t.get_alpha(), zorder=float(t.get_zorder()), visible=bool(t.get_visible()),
             linespacing=getattr(t, "_linespacing", None), usetex=bool(t.get_usetex()), clip_on=bool(t.get_clip_on()),
             bbox_bp=bbox_bp(t.get_window_extent(renderer), f72))
    if isinstance(t, Annotation):
        d.update(xy=sanitize(list(t.xy)), xycoords=sanitize(t.xycoords), textcoords=sanitize(t.anncoords),
                 xytext=sanitize(list(t.xyann)))
    return d


def tick_props(t, f72=None):
    if t is None:
        return None
    return dict(length=float(t.tick1line.get_markersize()), width=float(t.tick1line.get_markeredgewidth()),
                color=hexa(t.tick1line.get_markeredgecolor()), direction=t.get_tickdir(), pad=float(t.get_pad()),
                tick1_visible=bool(t.tick1line.get_visible()), tick2_visible=bool(t.tick2line.get_visible()),
                label1_visible=bool(t.label1.get_visible()), label2_visible=bool(t.label2.get_visible()),
                label_fontsize=float(t.label1.get_fontsize()), label_color=hexa(t.label1.get_color()),
                label_fontname=t.label1.get_fontname(), grid_visible=bool(t.gridline.get_visible()),
                grid_color=hexa(t.gridline.get_color()), grid_linewidth=float(t.gridline.get_linewidth()),
                grid_linestyle=str(t.gridline.get_linestyle()), grid_alpha=t.gridline.get_alpha(),
                grid_zorder=float(t.gridline.get_zorder()))


def dump_axis(axis, ax, renderer, f72):
    drawn = axis._update_ticks()                   # the ticks Matplotlib draws (inside the view), labels set
    major_ids = {id(t) for t in axis.majorTicks}
    majors = [t for t in drawn if id(t) in major_ids]
    minors = [t for t in drawn if id(t) not in major_ids]

    def one(t):
        return dict(loc=float(t.get_loc()), label=t.label1.get_text(), label_visible=bool(t.label1.get_visible()),
                    label_bbox_bp=bbox_bp(t.label1.get_window_extent(renderer), f72) if t.label1.get_text() else None)
    lim = ax.get_xlim() if axis.axis_name == "x" else ax.get_ylim()
    return dict(name=axis.axis_name, scale=axis.get_scale(), limits=[float(lim[0]), float(lim[1])],
                axis_zorder=float(axis.get_zorder()),
                major=[one(t) for t in majors], minor=[one(t) for t in minors],
                major_tick=tick_props(majors[0] if majors else (axis.majorTicks[0] if axis.majorTicks else None)),
                minor_tick=tick_props(minors[0] if minors else (axis.minorTicks[0] if axis.minorTicks else None)),
                locator=type(axis.get_major_locator()).__name__, formatter=type(axis.get_major_formatter()).__name__,
                minor_locator=type(axis.get_minor_locator()).__name__,
                label=dict(text=axis.label.get_text(), fontsize=float(axis.label.get_fontsize()),
                           color=hexa(axis.label.get_color()), labelpad=float(axis.labelpad),
                           fontname=axis.label.get_fontname(), rotation=float(axis.label.get_rotation()),
                           bbox_bp=bbox_bp(axis.label.get_window_extent(renderer), f72)))


def dump_legend(leg, ax, renderer, f72):
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    codes = {v: k for k, v in Legend.codes.items()}
    handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
    bba = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
    return dict(texts=[t.get_text() for t in leg.get_texts()], text_colors=[hexa(t.get_color()) for t in leg.get_texts()],
                fontsize=float(leg.prop.get_size_in_points()),
                handles=[dump_line(h, ax) if isinstance(h, Line2D) else {"type": type(h).__name__} for h in handles],
                loc=codes.get(leg._loc, sanitize(leg._loc)), ncols=getattr(leg, "_ncols", getattr(leg, "_ncol", None)),
                frameon=bool(leg.get_frame_on()), handlelength=leg.handlelength, handleheight=leg.handleheight,
                handletextpad=leg.handletextpad, columnspacing=leg.columnspacing, labelspacing=leg.labelspacing,
                borderaxespad=leg.borderaxespad, borderpad=leg.borderpad, markerscale=leg.markerscale,
                numpoints=leg.numpoints, zorder=float(leg.get_zorder()),
                bbox_to_anchor_axes=[bba.x0, bba.y0, bba.x1, bba.y1],
                bbox_bp=bbox_bp(leg.get_window_extent(renderer), f72))


def rc_snapshot():
    import matplotlib as mpl
    out = {}
    for k, v in mpl.rcParams.items():
        if k in ("backend", "backend_fallback", "interactive"):
            continue
        try:
            if v != mpl.rcParamsDefault[k]:
                out[k] = sanitize(v)
        except Exception:
            pass
    return out


def dump_figure(fig):
    fig.canvas.draw()                              # Agg draw so that tick labels and extents are resolved
    renderer = fig.canvas.get_renderer()
    f72 = 72.0 / fig.dpi                            # display pixels -> PostScript points (bp)
    w, h = (float(x) for x in fig.get_size_inches())
    axes = []
    for i, ax in enumerate(fig.axes):
        pos = ax.get_position().bounds
        axes.append(dict(
            index=i, position=[float(x) for x in pos],
            box_bp=dict(left=pos[0] * w * 72, bottom=pos[1] * h * 72, width=pos[2] * w * 72, height=pos[3] * h * 72),
            facecolor=hexa(ax.get_facecolor()), axisbelow=sanitize(ax.get_axisbelow()), frame_on=bool(ax.get_frame_on()),
            title=ax.get_title(), xaxis=dump_axis(ax.xaxis, ax, renderer, f72), yaxis=dump_axis(ax.yaxis, ax, renderer, f72),
            spines={k: dict(visible=bool(s.get_visible()), color=hexa(s.get_edgecolor()), linewidth=float(s.get_linewidth()),
                            linestyle=str(s.get_linestyle()), zorder=float(s.get_zorder()), capstyle=str(s.get_capstyle()))
                    for k, s in ax.spines.items()},
            lines=[dump_line(l, ax) for l in ax.lines], collections=[dump_collection(c, ax) for c in ax.collections],
            patches=[dump_patch(p, ax) for p in ax.patches], texts=[dump_text(t, ax, renderer, f72) for t in ax.texts],
            legend=dump_legend(ax.get_legend(), ax, renderer, f72) if ax.get_legend() is not None else None,
            containers=[describe(c) for c in ax.containers],
            children_order=[dict(type=type(a).__name__, id=id(a), zorder=float(a.get_zorder())) for a in ax.get_children()]))
    return dict(size_in=[w, h], size_bp=[w * 72, h * 72], dpi=float(fig.dpi), facecolor=hexa(fig.get_facecolor()),
                edgecolor=hexa(fig.get_edgecolor()), rcparams_nondefault=rc_snapshot(), axes=axes,
                figure_texts=[t.get_text() for t in fig.texts], n_figure_legends=len(fig.legends))


class Recorder:
    AX_METHODS = ("plot", "semilogy", "semilogx", "loglog", "errorbar", "fill_between", "fill_betweenx", "boxplot", "bxp",
                  "violinplot", "scatter", "step", "stairs", "stem", "bar", "barh", "hist", "pie", "axhline", "axvline",
                  "axline", "axhspan", "axvspan", "hlines", "vlines", "text", "annotate", "arrow", "legend",
                  "set_xscale", "set_yscale", "set_xlim", "set_ylim", "set_xbound", "set_ybound", "set_xticks", "set_yticks",
                  "set_xticklabels", "set_yticklabels", "set_xlabel", "set_ylabel", "set_title", "grid", "tick_params",
                  "set_axisbelow", "minorticks_on", "minorticks_off", "locator_params", "ticklabel_format", "margins",
                  "autoscale", "invert_xaxis", "invert_yaxis", "set_aspect", "set_facecolor", "set_frame_on", "twinx",
                  "twiny", "secondary_xaxis", "secondary_yaxis", "inset_axes", "imshow", "matshow", "pcolormesh", "pcolor",
                  "contour", "contourf", "add_line", "add_patch", "add_collection", "add_artist", "label_outer")
    FIG_METHODS = ("add_axes", "add_subplot", "subplots", "text", "legend", "suptitle", "supxlabel", "supylabel",
                   "subplots_adjust", "set_size_inches", "tight_layout", "colorbar", "align_labels", "set_dpi")

    def __init__(self, wanted):
        self.wanted = set(wanted)
        self.captures = {}
        self.saved = []

    @staticmethod
    def log_of(fig):
        log = getattr(fig, "_capture_log", None)
        if log is None:
            log = []
            fig._capture_log = log
        return log

    def install(self):
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure
        from matplotlib.spines import Spine
        for name in self.AX_METHODS:
            if hasattr(Axes, name):
                setattr(Axes, name, self._wrap(getattr(Axes, name), name, "Axes"))
        for name in self.FIG_METHODS:
            if hasattr(Figure, name):
                setattr(Figure, name, self._wrap(getattr(Figure, name), name, "Figure"))
        Figure.savefig = self._wrap_savefig(Figure.savefig)
        Figure.__init__ = self._wrap_init(Figure.__init__)
        Spine.set_visible = self._wrap_spine(Spine.set_visible)

    def _wrap(self, orig, name, owner):
        rec = self

        @functools.wraps(orig)
        def wrapper(obj, *args, **kwargs):
            if _DEPTH[0]:
                return orig(obj, *args, **kwargs)
            ax = obj if owner == "Axes" else None
            fig = obj.figure if owner == "Axes" else obj
            entry = {"owner": owner, "method": name, "args": ser(list(args), ax), "kwargs": ser(kwargs, ax)}
            _DEPTH[0] += 1
            try:
                ret = orig(obj, *args, **kwargs)
            finally:
                _DEPTH[0] -= 1
            entry["returned"] = describe(ret)
            if owner == "Axes":
                entry["axes_index"] = fig.axes.index(obj) if obj in fig.axes else None
            log = rec.log_of(fig)
            entry["index"] = len(log)
            log.append(entry)
            return ret
        return wrapper

    def _wrap_init(self, orig):
        rec = self

        @functools.wraps(orig)
        def __init__(fig, *args, **kwargs):
            _DEPTH[0] += 1
            try:
                orig(fig, *args, **kwargs)
            finally:
                _DEPTH[0] -= 1
            fig._capture_log = [{"owner": "Figure", "method": "__init__", "args": ser(list(args)),
                                 "kwargs": ser(kwargs), "index": 0}]
        return __init__

    def _wrap_spine(self, orig):
        rec = self

        @functools.wraps(orig)
        def set_visible(sp, b):
            ret = orig(sp, b)
            ax = getattr(sp, "axes", None)
            if not _DEPTH[0] and ax is not None:
                name = next((k for k, v in ax.spines.items() if v is sp), None)
                log = rec.log_of(ax.figure)
                log.append({"owner": "Spine", "method": "set_visible", "args": [name, bool(b)],
                            "axes_index": ax.figure.axes.index(ax) if ax in ax.figure.axes else None, "index": len(log)})
            return ret
        return set_visible

    def _wrap_savefig(self, orig):
        rec = self

        @functools.wraps(orig)
        def savefig(fig, fname, *args, **kwargs):
            top = not _DEPTH[0]
            _DEPTH[0] += 1
            try:
                ret = orig(fig, fname, *args, **kwargs)
            finally:
                _DEPTH[0] -= 1
            if top:
                name = os.path.basename(os.fspath(fname)) if isinstance(fname, (str, os.PathLike)) else repr(fname)
                rec.saved.append(name)
                log = rec.log_of(fig)
                log.append({"owner": "Figure", "method": "savefig", "args": [name], "kwargs": ser(kwargs), "index": len(log)})
                if name in rec.wanted:
                    _DEPTH[0] += 1
                    try:
                        dump = dump_figure(fig)
                    finally:
                        _DEPTH[0] -= 1
                    rec.captures[name] = {"output_file": name, "savefig_kwargs": ser(kwargs),
                                          "calls": [dict(c) for c in log], "figure": dump}
            return ret
        return savefig


# ---------------------------------------------------------------- values that reach Matplotlib only as text, etc.
def _palette(g):
    return {k: g[k] for k in ("INK", "INK2", "MUTED", "GRID", "AXIS", "S1", "S2", "S3", "S4") if k in g}


def ns_a(g):
    main = g["main"]
    return dict(N_MAIN=int(g["N_MAIN"]), LGRID=g["LGRID"], HOURS=list(g["HOURS"]), L100=g.get("L100"),
                full_curves={k: main[k]["curve"] for k in sorted(main)}, palette=_palette(g),
                seed=g.get("SEED"))


def ns_b(g):
    gf = g["gains_fixed"]
    per_seed = {f"{c}_{r}": {repr(float(a)): gf((c, r), float(a)) for a in g["ALPHAS_TABLE"]} for c, r in g["cfgs"]}
    return dict(N_SEEDS=g["N_SEEDS"], N_CAL=g["N_CAL"], N_TEST=g["N_TEST"], K_FIX=g["K_FIX"], ALPHAS=g["ALPHAS"],
                ALPHAS_TABLE=list(g["ALPHAS_TABLE"]), cfgs=[list(c) for c in g["cfgs"]], per_seed_gain_alpha4=per_seed,
                ymax_curves=float(max(c.max() for c in g["curves"].values())), palette=_palette(g), seed=g.get("SEED0"))


def ns_c(g):
    cost = g["cost"]
    return dict(P_TRUE=g["P_TRUE"], N=g["N"], R=g["R"], GM=g["GM"], PIMIN=g["PIMIN"],
                share_by_rep={"hms": list(cost["hms"]), "hms2": list(cost["hms2"])},
                hf={k: float(v) for k, v in g["hf"].items()}, order=[k for k, _ in g["order"]],
                order_labels=[lab for _, lab in g["order"]], palette=_palette(g))


def ns_d(g):
    import numpy as np
    R, S = g["R"], g["S"]
    return dict(REPS=g["REPS"], FIG_CASE=g["FIG_CASE"], FIG_SPEED=g["FIG_SPEED"], INFL_MAIN=g["INFL_MAIN"],
                ratio_sweep=float(S["ratio_sweep"]), fb_hours=np.asarray(S["fb_hours"]).tolist(),
                fb_count_by_hour=R["fb"].sum(0).tolist(), fb_count=int(S["fb_count"]),
                C10_s=S["C10_s"], C10_w=S["C10_w"], palette=_palette(g), seed=g.get("SEED"),
                ESS_MIN=g["ESS_MIN"], N_FALLBACK=g["N_FALLBACK"])


def ns_e(g):
    import numpy as np
    return dict(R=g["R"], TMAX=g["TMAX"], V=g["V"], P=g["P"], N=g["N"], TSTAR=g["TSTAR"], DELTA=g["DELTA"],
                curve_at_tmax={k: float(v[-1]) for k, v in g["curve"].items()},
                median_hw_ratio_t100=float(np.median(g["hw_ratio"])), palette=_palette(g))


NAMESPACE = {"a": ns_a, "b": ns_b, "c": ns_c, "d": ns_d, "e": ns_e}


def run_worker(panel):
    cfg = PANELS[panel]
    for k, v in cfg.get("env_set", {}).items():
        os.environ[k] = v
    for k, v in cfg.get("env_setdefault", {}).items():
        os.environ.setdefault(k, v)
    os.environ["MPLBACKEND"] = "Agg"
    import numpy as np
    import scipy
    import matplotlib
    matplotlib.use("Agg")
    rec = Recorder(wanted=[cfg["output"]])
    rec.install()
    script = os.path.join(RUN, cfg["script"])
    os.chdir(RUN)
    sys.argv = [script] + list(cfg["argv"])
    t0 = time.time()
    g = runpy.run_path(script, run_name="__main__")
    runtime = time.time() - t0
    cap = rec.captures.get(cfg["output"])
    if cap is None:
        raise SystemExit(f"{cfg['script']} did not save {cfg['output']} (saved: {rec.saved})")
    out = dict(panel=panel, script=cfg["script"], argv=cfg["argv"], output=cfg["output"], runtime_s=round(runtime, 1),
               saved_files=rec.saved, kept=[cfg["output"]], capture=cap, namespace=NAMESPACE[panel](g),
               env={k: os.environ.get(k) for k in THREADS + ("NUMEXPR_NUM_THREADS", "MPLBACKEND")},
               versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                             matplotlib=matplotlib.__version__))
    os.makedirs(CAP, exist_ok=True)
    with open(os.path.join(CAP, f"panel_{panel}.json"), "w") as f:
        json.dump(sanitize(out), f, indent=1, allow_nan=False)
    print(f"[capture] panel {panel}: {cfg['script']} {' '.join(cfg['argv'])} ran in {runtime:.1f} s; "
          f"saved {rec.saved}; kept {cfg['output']}", flush=True)


# =====================================================================================================================
# export (main process)
# =====================================================================================================================
MARKERS = {"o": ("circle", "*"), "s": ("square", "square*"), "D": ("diamond (square rotated 45 deg)", "square*, rotate=45"),
           "^": ("triangle up (apex up, base width = size)", "triangle*"), "x": ("x cross", "x"),
           "_": ("horizontal bar (error-bar cap)", "-"), "|": ("vertical bar", "|")}
LINESTYLES = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdot", "None": "none", "none": "none", "": "none",
              " ": "none"}


def tex_text(s):
    """Matplotlib text -> LaTeX: drop \\mathdefault{..}, escape % outside math, Unicode minus -> -, newline -> \\\\."""
    if s is None:
        return None
    out, i = [], 0
    while True:
        j = s.find(r"\mathdefault{", i)
        if j < 0:
            out.append(s[i:])
            break
        out.append(s[i:j])
        k, depth = j + len(r"\mathdefault{"), 1
        start = k
        while k < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[k], 0)
            k += 1
        out.append(s[start:k - 1])
        i = k
    s = "".join(out)
    parts = s.split("$")
    for n in range(0, len(parts), 2):                      # even parts are outside math
        parts[n] = parts[n].replace("%", r"\%").replace("−", "$-$").replace("\n", r"\\")
    for n in range(1, len(parts), 2):
        parts[n] = parts[n].replace("−", "-")
    return "$".join(parts)


def fmt_val(v):
    if v is None:
        return "nan"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(float(v))                    # float(): NumPy 2 prints its own numbers as np.float64(...)
    if isinstance(v, str):
        if v in ("nan", "inf", "-inf"):
            return v
        if re.search(r"\s", v) or not v:
            raise ValueError(f"table string with whitespace: {v!r}")
        return v
    raise TypeError(type(v))


class Tables:
    def __init__(self):
        self.written = []

    def write(self, name, columns):
        n = {len(v) for _, v in columns}
        if len(n) != 1:
            raise ValueError(f"{name}: columns of unequal length {[(c, len(v)) for c, v in columns]}")
        for c, _ in columns:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", c):
                raise ValueError(f"{name}: column name {c!r} is not alphanumeric")
        path = folders.table(STUDY[name], name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(" ".join(c for c, _ in columns) + "\n")
            for row in zip(*(v for _, v in columns)):
                f.write(" ".join(fmt_val(x) for x in row) + "\n")
        rel = os.path.relpath(path, OUT)
        self.written.append(rel)
        return rel


def color_entry(h):
    return {"hex": h["hex"], "alpha": h["alpha"]}


def line_style(l):
    ls = l["linestyle"]
    dp = l.get("dash_pattern")
    dashes = dp[1] if dp and dp[1] else None
    pgf = None
    if dashes:
        pgf = "dash pattern=" + " ".join(f"{'on' if i % 2 == 0 else 'off'} {v:.4g}bp" for i, v in enumerate(dashes))
    return dict(style=LINESTYLES.get(ls, ls), matplotlib_linestyle=ls, width_bp=l["linewidth"],
                dash_pattern_bp=dashes, dash_offset_bp=dp[0] if dp else 0.0, pgfplots_dash=pgf,
                capstyle=l["solid_capstyle"] if not dashes else l["dash_capstyle"],
                joinstyle=l["solid_joinstyle"] if not dashes else l["dash_joinstyle"], drawstyle=l["drawstyle"])


def marker_entry(l):
    m = l["marker"]
    if m in ("None", "none", "", " ") or l["marker_geometry"] is None:
        return None
    geo = l["marker_geometry"]
    name, pgf = MARKERS.get(m, (m, None))
    half_w = max(abs(geo["xmin_bp"]), abs(geo["xmax_bp"]))
    half_h = max(abs(geo["ymin_bp"]), abs(geo["ymax_bp"]))
    size_note = {"o": "pgfplots mark size = radius = size_bp/2",
                 "s": "pgfplots mark size = half side = size_bp/2",
                 "D": "square of side size_bp rotated 45 deg: mark=square*, mark options={rotate=45}, mark size = size_bp/2",
                 "x": "arms reach +/- size_bp/2 in x and y: mark=x, mark size = size_bp/2",
                 "_": "cap half width = size_bp/2",
                 "^": "isosceles triangle, apex (0, +size/2), base (+/-size/2, -size/2): not pgfplots' equilateral "
                      "triangle*; declare a custom mark from vertices_bp"}.get(m)
    return dict(matplotlib_marker=m, shape=name, size_bp=l["markersize"], half_width_bp=half_w, half_height_bp=half_h,
                filled=geo["filled"], face=color_entry(l["markerfacecolor"]), edge=color_entry(l["markeredgecolor"]),
                edge_width_bp=l["markeredgewidth"], fillstyle=l["fillstyle"], pgfplots_mark=pgf,
                pgfplots_mark_size_bp=l["markersize"] / 2.0 if m in ("o", "s", "D", "x", "_") else None,
                size_note=size_note, vertices_bp=geo["vertices_bp"], path_codes=geo["codes"])


def axis_entry(a):
    def tk(t):
        if t is None:
            return None
        return dict(direction=t["direction"], length_bp=t["length"], width_bp=t["width"], color=color_entry(t["color"]),
                    on_low_side=t["tick1_visible"], on_high_side=t["tick2_visible"],
                    labels_low_side=t["label1_visible"], labels_high_side=t["label2_visible"],
                    label_fontsize_bp=t["label_fontsize"], label_color=color_entry(t["label_color"]),
                    label_font=t["label_fontname"], label_pad_bp=t["pad"])
    mt = a["major_tick"]
    d = dict(scale=a["scale"], limits=a["limits"],
             major_ticks=[t["loc"] for t in a["major"]],
             major_tick_labels=[t["label"] for t in a["major"]],
             major_tick_labels_tex=[tex_text(t["label"]) for t in a["major"]],
             major_tick_label_bbox_bp=[t["label_bbox_bp"] for t in a["major"]],
             minor_ticks=[t["loc"] for t in a["minor"]],
             minor_tick_labels=[t["label"] for t in a["minor"]] if any(t["label"] for t in a["minor"]) else None,
             major_tick_style=tk(mt), minor_tick_style=tk(a["minor_tick"]) if a["minor"] else None,
             matplotlib_locator=a["locator"], matplotlib_formatter=a["formatter"],
             label=dict(text=a["label"]["text"], tex=tex_text(a["label"]["text"]), fontsize_bp=a["label"]["fontsize"],
                        color=color_entry(a["label"]["color"]), labelpad_bp=a["label"]["labelpad"],
                        font=a["label"]["fontname"], rotation_deg=a["label"]["rotation"],
                        rendered_bbox_bp=a["label"]["bbox_bp"]))
    d["grid"] = None
    if mt and mt["grid_visible"]:
        d["grid"] = dict(on="major ticks", color=color_entry(mt["grid_color"]), width_bp=mt["grid_linewidth"],
                         linestyle=LINESTYLES.get(mt["grid_linestyle"], mt["grid_linestyle"]), alpha=mt["grid_alpha"],
                         zorder=a.get("axis_zorder"),
                         note="drawn with its axis (zorder = axis zorder; 0.5 with axisbelow=True, i.e., below all data)")
    return d


def axes_entry(axd):
    return dict(position_figure_fraction=axd["position"], box_bp=axd["box_bp"], facecolor=color_entry(axd["facecolor"]),
                axisbelow=axd["axisbelow"], x=axis_entry(axd["xaxis"]), y=axis_entry(axd["yaxis"]),
                spines={k: dict(visible=s["visible"], color=color_entry(s["color"]), width_bp=s["linewidth"],
                                linestyle=s["linestyle"], zorder=s["zorder"], capstyle=s["capstyle"])
                        for k, s in axd["spines"].items()})


def figure_entry(fig):
    w_in, h_in = fig["size_in"]
    return dict(size_in=[w_in, h_in], size_bp=fig["size_bp"], size_texpt=[w_in * 72.27, h_in * 72.27],
                facecolor=color_entry(fig["facecolor"]), dpi_for_layout=fig["dpi"],
                note="Matplotlib sizes are in PostScript points (1/72 in, TikZ unit bp); the saved PDF page is exactly "
                     "size_bp (no bbox_inches cropping).")


def text_entry(t, call=None):
    coords = {"data": "data", "axes": "axes fraction"}.get(t["transform"], t["transform"])
    return dict(text=t["text"], tex=tex_text(t["text"]), x=t["position"][0], y=t["position"][1], coords=coords,
                ha=t["ha"], va=t["va"], rotation_deg=t["rotation"], fontsize_bp=t["fontsize"],
                color=color_entry(t["color"]), zorder=t["zorder"], font=t["fontname"], rendered_bbox_bp=t["bbox_bp"],
                call_index=call["index"] if call else None, matplotlib_call=call["method"] if call else None)


def refline_entry(call, l):
    if call["method"] == "axhline":
        d = dict(kind="horizontal", y=l["y"][0], x_span_axes_fraction=[l["x"][0], l["x"][1]])
    else:
        d = dict(kind="vertical", x=l["x"][0], y_span_axes_fraction=[l["y"][0], l["y"][1]])
    d.update(color=color_entry(l["color"]), alpha=l["alpha"], line=line_style(l), zorder=l["zorder"],
             call_index=call["index"], matplotlib_call=call["method"], artist_id=l["id"])
    return d


def legend_entry(leg, call, series_by_label):
    entries = []
    for txt, h in zip(leg["texts"], leg["handles"]):
        sid = series_by_label.get(txt)
        entries.append(dict(label=txt, tex=tex_text(txt), series=sid,
                            handle=dict(line=line_style(h) if h.get("linestyle") else None,
                                        color=color_entry(h["color"]) if "color" in h else None,
                                        marker=marker_entry(h) if "marker" in h else None)))
    kw = {k: v for k, v in (call["kwargs"] if call else {}).items()}
    return dict(entries=entries, loc=leg["loc"], ncols=leg["ncols"], frameon=leg["frameon"],
                fontsize_bp=leg["fontsize"], handlelength_em=leg["handlelength"], handleheight_em=leg["handleheight"],
                handletextpad_em=leg["handletextpad"], columnspacing_em=leg["columnspacing"],
                labelspacing_em=leg["labelspacing"], borderaxespad_em=leg["borderaxespad"], borderpad_em=leg["borderpad"],
                numpoints=leg["numpoints"], markerscale=leg["markerscale"], zorder=leg["zorder"],
                bbox_to_anchor_axes=leg["bbox_to_anchor_axes"], rendered_bbox_bp=leg["bbox_bp"],
                fill_order="column-major (Matplotlib fills each column top to bottom)" if (leg["ncols"] or 1) > 1 else None,
                matplotlib_kwargs={k: v for k, v in kw.items()}, call_index=call["index"] if call else None,
                em_note="lengths in units of the legend font size (em), as Matplotlib uses them")


class PanelContext:
    def __init__(self, panel, cap):
        self.panel, self.cap = panel, cap
        self.cfg = PANELS[panel]
        c = cap["capture"]
        self.calls = c["calls"]
        self.fig = c["figure"]
        self.ax = self.fig["axes"][0]
        self.art = {}
        for kind in ("lines", "collections", "patches", "texts"):
            for a in self.ax[kind]:
                self.art[a["id"]] = a
        self.ns = cap["namespace"]

    def calls_of(self, *methods):
        return [c for c in self.calls if c["method"] in methods and c.get("owner") == "Axes"]

    def line_of(self, call, k=0):
        ret = call["returned"]
        if isinstance(ret, dict):                      # a single artist (axhline, axvline, text)
            return self.art[ret["id"]]
        return self.art[ret[k]["id"]]

    def base(self):
        cfg = self.cfg
        return dict(panel=f"panel ({self.panel})", title=cfg["title"],
                    script=" ".join([cfg["script"]] + cfg["argv"]), output_file=cfg["output"],
                    reference_pdf=os.path.join("summary_figure", "reference_figures", cfg["reference"]),
                    figure=figure_entry(self.fig), axes=axes_entry(self.ax),
                    rcparams_nondefault=self.fig["rcparams_nondefault"],
                    call_sequence=[dict(index=c["index"], owner=c.get("owner"), method=c["method"]) for c in self.calls])


def series_entry(sid, table, columns, l, call, description, units=None, plot_type=None):
    mk = marker_entry(l)
    ls = line_style(l)
    if plot_type is None:
        plot_type = ("line+markers" if mk else "line") if ls["style"] != "none" else "markers"
    lab = l["label"]
    return dict(id=sid, table=table, columns=columns, units=units or {}, rows=len(l["x"]), plot_type=plot_type,
                color=color_entry(l["color"]), alpha=l["alpha"], line=ls if ls["style"] != "none" else None, marker=mk,
                zorder=l["zorder"], legend_label=None if lab.startswith("_") else lab,
                legend_label_tex=None if lab.startswith("_") else tex_text(lab), clip_to_axes=l["clip_on"],
                coordinates=l["transform"], call_index=call["index"], matplotlib_call=call["method"],
                matplotlib_call_style={k: v for k, v in call["kwargs"].items() if k not in ("label", "xerr", "yerr")},
                matplotlib_fmt=next((a for a in call["args"] if isinstance(a, str)), None),
                artist_id=l["id"], description=description)


def common_extras(P, ctx, series):
    by_label = {s["legend_label"]: s["id"] for s in series if s.get("legend_label")}
    P["reference_lines"] = [refline_entry(c, ctx.line_of(c)) for c in ctx.calls_of("axhline", "axvline")]
    P["annotations"] = [text_entry(ctx.art[c["returned"]["id"]], c) for c in ctx.calls_of("text", "annotate")]
    lc = ctx.calls_of("legend")
    P["legend"] = legend_entry(ctx.ax["legend"], lc[-1] if lc else None, by_label) if ctx.ax["legend"] else None
    return P


def check(cond, msg, problems):
    if not cond:
        problems.append(msg)
    return cond


# --------------------------------------------------------------------------------------------------- panel (a)
def build_a(ctx, T, problems):
    P = ctx.base()
    pal = ctx.ns["palette"]
    hour_of_color = {pal["S1"]: 7, pal["S2"]: 12, pal["S3"]: 19}
    N = ctx.ns["N_MAIN"]
    series = []
    for c in ctx.calls_of("plot"):
        l = ctx.line_of(c)
        h = hour_of_color.get(l["color"]["hex"])
        cop = {"-": "hourly", "--": "annual"}.get(l["linestyle"])
        check(h is not None and cop is not None, f"a: unexpected plot style {l['color']} {l['linestyle']}", problems)
        sid = f"a_h{h:02d}_{cop}"
        tab = T.write(sid + ".dat", [("ell", l["x"]), ("prob", l["y"])])
        series.append(series_entry(
            sid, tab, {"x": "ell", "y": "prob"}, l, c,
            f"Pr(ENS > ell) at {h} h under the {'hourly copula C_h' if cop == 'hourly' else 'annual copula C_ann'} "
            f"(direct Monte Carlo, {N:g} samples, stored in hourly_risk_results.json main_mc['{h}_{'C_h' if cop == 'hourly' else 'C_ann'}'].curve); "
            "points with ell >= 10 MWh and at least 5 exceedances (prob * N >= 5) only",
            units={"ell": "MWh", "prob": "probability"}))
        check(l["label"] == (f"{h} h" if cop == "hourly" else l["label"]), f"a: label {l['label']}", problems)
        # the plotted points are the stored curve with the script's mask
        full = ctx.ns["full_curves"][f"{h}_{'C_h' if cop == 'hourly' else 'C_ann'}"]
        grid = ctx.ns["LGRID"]
        keep = [(x, y) for x, y in zip(grid, full) if x >= 10 and y * N >= 5]
        check([k[0] for k in keep] == l["x"] and [k[1] for k in keep] == l["y"], f"a: {sid} differs from hourly_risk_results.json mask", problems)
    P["series"] = series
    common_extras(P, ctx, series)
    curves = ctx.ns["full_curves"]
    cols = [("ell", ctx.ns["LGRID"])] + [(f"h{int(k.split('_')[0]):02d}{'hourly' if k.endswith('C_h') else 'annual'}", v)
                                          for k, v in sorted(curves.items(), key=lambda kv: (int(kv[0].split('_')[0]), kv[0].endswith('ann')))]
    P["support_tables"] = [dict(table=T.write("a_curves_full_grid.dat", cols),
                                description="unmasked exceedance curves on the full grid LGRID (ell = 0 and 97 log-spaced "
                                            "values from 1 to 4000 MWh), from hourly_risk_results.json; not plotted")]
    P["printed_numbers"] = [
        dict(text="100 MWh", where="label of the vertical dotted line", value=P["reference_lines"][0]["x"],
             rule="the line sits at ell = L100 = 100 MWh (hourly_risk.py), the text is placed at (110, 0.27)"),
        dict(text="7 h, 12 h, 19 h", where="legend", rule="hours of the solid C_h curves")]
    P["notes"] = [
        "Seed 20261021; N = 1e5 direct Monte Carlo samples for each hour and copula in the DC QSS cascade model of the "
        "IEEE 118-bus system (hourly_risk_results.json from hourly_risk.py; --figs-only redraws from it).",
        "Solid lines (width 1.3): hourly copula C_h; dashed lines (width 1.0): annual copula C_ann. Color by hour: "
        "7 h #2a78d6, 12 h #eb6834, 19 h #1baf7a. Only the solid lines have legend labels (one legend row, ncol = 3).",
        "Curves are cut where fewer than 5 of the 1e5 samples exceed ell (prob < 5e-5) and below ell = 10 MWh.",
        "Dotted vertical line at ell = 100 MWh (width 0.6, zorder 1) with the label '100 MWh' at data (110, 0.27), "
        "left/top aligned; note 'solid: C_h, dashed: C_ann' at axes (0.02, 0.02), left/bottom aligned.",
        "Both axes logarithmic; x ticks 10, 100, 1000 with plain labels; y ticks 1e-4 ... 1e-1 as powers of ten; "
        "Matplotlib's default log minor ticks (2..9 per decade) are drawn without labels."]
    return P


# --------------------------------------------------------------------------------------------------- panel (b)
B_NS_KEY = {"gauss_r05": "gauss_0.5", "gauss_r08": "gauss_0.8", "t3_r05": "t_0.5", "t3_r08": "t_0.8"}
B_CONFIG_NAME = {"gauss_0.5": "gaussr05", "gauss_0.8": "gaussr08", "t_0.5": "t3r05", "t_0.8": "t3r08"}


def build_b(ctx, T, problems):
    import numpy as np
    P = ctx.base()
    slug = {"Gauss $r$=0.5": "gauss_r05", "Gauss $r$=0.8": "gauss_r08", "$t_3$ $r$=0.5": "t3_r05", "$t_3$ $r$=0.8": "t3_r08"}
    plots, ebs = ctx.calls_of("plot"), ctx.calls_of("errorbar")
    check(len(plots) == 4 and len(ebs) == 4, "b: expected 4 plot and 4 errorbar calls", problems)
    series = []
    ns = ctx.ns
    for pc in plots:
        l = ctx.line_of(pc)
        s = slug.get(l["label"])
        check(s is not None, f"b: unexpected label {l['label']}", problems)
        tab = T.write(f"b_{s}_curve.dat", [("alpha", l["x"]), ("gain", l["y"])])
        series.append(series_entry(
            f"b_{s}_curve", tab, {"x": "alpha", "y": "gain"}, l, pc,
            f"mean over {ns['N_SEEDS']} seeds of the simulated gain alpha_4 / (alpha/4) at fixed depth K = 4 "
            f"({l['label']}), on the alpha grid np.unique(logspace(-3, -1, 13) U {{0.1, 0.05, 0.01, 0.001}})",
            units={"alpha": "miss level", "gain": "ratio"}))
        # the error-bar call that follows with the same color
        ec = next(c for c in ebs if c["index"] > pc["index"])
        cont = ec["returned"]
        dl = ctx.art[cont["data_line"]]
        x, y = ec["args"][0], ec["args"][1]
        yerr = ec["kwargs"].get("yerr")
        check(dl["color"]["hex"] == l["color"]["hex"], f"b: errorbar color mismatch for {s}", problems)
        check(list(x) == dl["x"] and list(y) == dl["y"], f"b: errorbar data mismatch for {s}", problems)
        sym = not (isinstance(yerr, list) and len(yerr) == 2 and isinstance(yerr[0], list))
        cols = [("alpha", list(x)), ("gain", list(y))] + ([("se", list(yerr))] if sym else [("seminus", yerr[0]), ("seplus", yerr[1])])
        tab = T.write(f"b_{s}_points.dat", cols)
        bars = [ctx.art[i] for i in cont["barlinecols"]]
        caps = [ctx.art[i] for i in cont["caplines"]]
        bar = bars[0]
        seg = bar["segments"]
        for (xi, yi, ei), sg in zip(zip(x, y, yerr), seg):
            check(abs(sg[0][1] - (yi - ei)) <= 1e-12 * max(1, abs(yi)) and abs(sg[1][1] - (yi + ei)) <= 1e-12 * max(1, abs(yi)),
                  f"b: error-bar segment mismatch for {s}", problems)
        cap = caps[0]
        e = series_entry(f"b_{s}_points", tab, {"x": "alpha", "y": "gain", "y_error": "se"}, dl, ec,
                         f"same mean gain at alpha in {{0.1, 0.05, 0.01, 0.001}} (marker) with +/- 1 standard error over "
                         f"the {ns['N_SEEDS']} seeds (sd with ddof = 1 divided by sqrt({ns['N_SEEDS']}))",
                         units={"alpha": "miss level", "gain": "ratio", "se": "ratio"}, plot_type="errorbar")
        e["error_bars"] = dict(direction="y", symmetric=sym, color=color_entry(bar["edgecolors"][0]),
                               width_bp=bar["linewidths"][0], zorder=bar["zorder"],
                               cap=dict(half_width_bp=cap["markersize"] / 2.0, line_width_bp=cap["markeredgewidth"],
                                        color=color_entry(cap["markeredgecolor"]), zorder=cap["zorder"],
                                        matplotlib_capsize_bp=ec["kwargs"].get("capsize")),
                               note="marker drawn above the bar and caps (marker zorder = errorbar zorder + 0.1)")
        series.append(e)
        # check of the means and standard errors over the seeds
        per = ns["per_seed_gain_alpha4"][B_NS_KEY[s]]
        for xi, yi, ei in zip(x, y, yerr):
            g = np.array(per[repr(float(xi))])
            check(abs(g.mean() - yi) <= 1e-12 and abs(g.std(ddof=1) / np.sqrt(len(g)) - ei) <= 1e-12,
                  f"b: mismatch of the mean/SE over the seeds for {s} at alpha={xi}", problems)
    P["series"] = series
    common_extras(P, ctx, series)
    rows = []
    for key, d in ns["per_seed_gain_alpha4"].items():
        for a, gl in d.items():
            for k, gv in enumerate(gl, 1):
                rows.append((B_CONFIG_NAME[key], float(a), k, gv))
    P["support_tables"] = [dict(
        table=T.write("b_gain_by_seed.dat", [("config", [r[0] for r in rows]), ("alpha", [r[1] for r in rows]),
                                             ("seed", [r[2] for r in rows]), ("gain", [r[3] for r in rows])]),
        description="gain alpha_4/(alpha/4) of each seed at the four tabulated alpha values (config gaussr05 = "
                    "Gaussian copula r = 0.5, t3r05 = t_3 copula r = 0.5, and so on); the markers and error bars are "
                    "the mean and the standard error of these 20 values; not plotted")]
    P["printed_numbers"] = [dict(text="union bound", where="label of the dashed line at gain 1",
                                 value=P["reference_lines"][0]["y"], rule="gain 1 = the union bound alpha/4")]
    ylim = P["axes"]["y"]["limits"]
    P["notes"] = [
        "Copula benchmark (not a power-grid result): K = 4 generations, one calibration on n = 1e5 cascades, test on "
        "1e6, 20 seeds (SeedSequence [20261021, s]).",
        "Lines: mean gain over seeds on 14 alpha values; markers with error bars: the same mean at alpha = 0.001, "
        "0.01, 0.05, 0.1 with +/- 1 standard error over the 20 seeds; error-bar caps are 2 x 1.2 bp wide.",
        "Styles: Gauss r = 0.5 #eb6834 solid, square marker; Gauss r = 0.8 #1baf7a solid, triangle; t3 r = 0.5 #8a5cc7 "
        "dashed, circle; t3 r = 0.8 #2a78d6 dashed, diamond. Markers have white edges of 0.5 bp.",
        "Legend: two columns filled column by column (column 1: Gauss r=0.5, t3 r=0.5; column 2: Gauss r=0.8, "
        "t3 r=0.8); the legend handles are lines without markers.",
        "Dashed gray line at gain 1 (union bound, width 0.7, zorder 1) labeled 'union bound' at data (0.105, 1.025), "
        "right/bottom aligned, in #898781.",
        f"x logarithmic from 8e-4 to 0.125 (ticks 1e-3, 1e-2, 1e-1); y linear from 0.85 to {ylim[1]:g} = "
        f"ceil((max curve + 0.4) * 2) / 2 with max curve {ns['ymax_curves']:.4f}."]
    return P


# --------------------------------------------------------------------------------------------------- panel (c)
def build_c(ctx, T, problems):
    import numpy as np
    from matplotlib import cbook
    P = ctx.base()
    ns = ctx.ns
    bp = ctx.calls_of("boxplot")
    check(len(bp) == 1, "c: expected one boxplot call", problems)
    bp = bp[0]
    data = [np.asarray(d, float) for d in bp["args"][0]]
    kw = bp["kwargs"]
    whis = kw.get("whis", 1.5)
    stats = cbook.boxplot_stats(data, whis=whis)
    slug = {"surr": "surrogate_only", "hms": "preset_margin", "hms2": "random_routing", "mc": "direct_mc"}
    names = [slug[k] for k in ns["order"]]
    labels = [lab.replace("\n", " ") for lab in ns["order_labels"]]
    ret = bp["returned"]
    boxes = [ctx.art[r["id"]] for r in ret["boxes"]]
    meds = [ctx.art[r["id"]] for r in ret["medians"]]
    whisk = [ctx.art[r["id"]] for r in ret["whiskers"]]
    caps = [ctx.art[r["id"]] for r in ret["caps"]]
    check(len(ret.get("fliers", [])) == 0 and len(ret.get("means", [])) == 0, "c: unexpected fliers or means artists", problems)
    widths = kw.get("widths", 0.5)
    raw_tabs, box_entries = [], []
    for i, (st, nm, lab, d) in enumerate(zip(stats, names, labels, data)):
        pos = i + 1
        tab = T.write(f"c_relerr_{nm}.dat", [("rep", list(range(1, len(d) + 1))), ("relerr", d.tolist())])
        raw_tabs.append(tab)
        bx = np.array(boxes[i]["vertices"])
        q1a, q3a = bx[:, 1].min(), bx[:, 1].max()
        left, right = bx[:, 0].min(), bx[:, 0].max()
        meda = meds[i]["y"][0]
        lo, hi = whisk[2 * i], whisk[2 * i + 1]
        capl, caph = caps[2 * i], caps[2 * i + 1]
        ok = (q1a == st["q1"] and q3a == st["q3"] and meda == st["med"] and lo["y"] == [st["q1"], st["whislo"]]
              and hi["y"] == [st["q3"], st["whishi"]] and capl["y"][0] == st["whislo"] and caph["y"][0] == st["whishi"])
        check(ok, f"c: drawn box {nm} differs from boxplot_stats of the captured data", problems)
        nlow = int((d < st["whislo"]).sum())
        nhigh = int((d > st["whishi"]).sum())
        check(nlow + nhigh == len(st["fliers"]), f"c: flier count mismatch for {nm}", problems)
        fc, ec = boxes[i]["facecolor"], boxes[i]["edgecolor"]
        box_entries.append(dict(
            name=lab, id=f"c_box_{nm}", position=pos, raw_table=tab, n=len(d), q1=st["q1"], median=st["med"], q3=st["q3"],
            iqr=st["iqr"], whislo=st["whislo"], whishi=st["whishi"], mean=st["mean"], min=float(d.min()), max=float(d.max()),
            n_beyond_low_whisker=nlow, n_beyond_high_whisker=nhigh, box_left=float(left), box_right=float(right),
            cap_left=float(min(capl["x"])), cap_right=float(max(capl["x"])),
            face=color_entry(fc), edge=color_entry(ec), edge_width_bp=boxes[i]["linewidth"], patch_alpha=boxes[i]["alpha"],
            zorder=boxes[i]["zorder"]))
    st_cols = [("pos", [b["position"] for b in box_entries]), ("q1", [b["q1"] for b in box_entries]),
               ("median", [b["median"] for b in box_entries]), ("q3", [b["q3"] for b in box_entries]),
               ("whislo", [b["whislo"] for b in box_entries]), ("whishi", [b["whishi"] for b in box_entries]),
               ("mean", [b["mean"] for b in box_entries]), ("n", [b["n"] for b in box_entries]),
               ("nlow", [b["n_beyond_low_whisker"] for b in box_entries]),
               ("nhigh", [b["n_beyond_high_whisker"] for b in box_entries]),
               ("min", [b["min"] for b in box_entries]), ("max", [b["max"] for b in box_entries])]
    stats_tab = T.write("c_boxstats.dat", st_cols)
    med, wl, cp = meds[0], whisk[0], caps[0]
    P["boxplots"] = dict(
        stats_table=stats_tab, boxes=box_entries, positions=[b["position"] for b in box_entries], widths=widths,
        cap_width=box_entries[0]["cap_right"] - box_entries[0]["cap_left"], whis=whis, notch=False, vertical=True,
        rule="matplotlib.cbook.boxplot_stats (Axes.boxplot defaults): q1, median, q3 by np.percentile (linear "
             "interpolation); IQR = q3 - q1; whiskers end at the most extreme data point within 1.5 IQR of the box "
             "(Tukey); caps span half the box width; showfliers=False, so the points beyond the whiskers (counts "
             "n_beyond_*) are not drawn; no notches; boxes at x = 1..4, width 0.55",
        median_line=dict(color=color_entry(med["color"]), line=line_style(med), zorder=med["zorder"]),
        whisker_line=dict(color=color_entry(wl["color"]), line=line_style(wl), zorder=wl["zorder"]),
        cap_line=dict(color=color_entry(cp["color"]), line=line_style(cp), zorder=cp["zorder"]),
        box_style_note="each box: face color at alpha 0.55 and edge #52514e also at alpha 0.55 (Patch.set_alpha "
                       "after set_facecolor applies to both), edge width 0.6 bp",
        matplotlib_call=dict(method="boxplot", kwargs=kw), call_index=bp["index"])
    series = []
    # means (four single-point plot calls with the same style)
    mcalls = [c for c in ctx.calls_of("plot") if ctx.line_of(c)["marker"] == "D"]
    mlines = [ctx.line_of(c) for c in mcalls]
    for k, (ml, b) in enumerate(zip(mlines, box_entries)):
        check(ml["x"] == [b["position"]] and ml["y"] == [b["mean"]], f"c: mean marker {k} differs from the box mean", problems)
    tab = T.write("c_means.dat", [("pos", [ml["x"][0] for ml in mlines]), ("mean", [ml["y"][0] for ml in mlines])])
    e = series_entry("c_means", tab, {"x": "pos", "y": "mean"}, mlines[0], mcalls[0],
                     "mean relative error (%) of each estimator over the 400 repetitions (black diamond); the script "
                     "draws the four diamonds with four single-point plot calls of identical style, merged here",
                     units={"pos": "box position 1..4", "mean": "percent"}, plot_type="markers")
    e["call_indices"] = [c["index"] for c in mcalls]
    series.append(e)
    # accurate-model shares printed above the boxes
    texts = [ctx.art[c["returned"]["id"]] for c in ctx.calls_of("text")]
    reps = ns["share_by_rep"]
    share = {"surr": 0.0, "hms": float(np.mean(reps["hms"])), "hms2": float(np.mean(reps["hms2"])), "mc": 1.0}
    hf = ns["hf"]
    for k in share:
        check(share[k] == hf[k], f"c: share {k} recomputed {share[k]} != script {hf[k]}", problems)
    fmt = [(f"{100 * share[k]:.1f}%" if 0 < share[k] < 0.01 else f"{100 * share[k]:.0f}%") for k in ns["order"]]
    check([t["text"] for t in texts] == fmt, f"c: share labels {[t['text'] for t in texts]} != {fmt}", problems)
    stab = T.write("c_shares.dat", [("pos", [1, 2, 3, 4]), ("share", [share[k] for k in ns["order"]])])
    P["series"] = series
    common_extras(P, ctx, series)
    P["share_labels"] = dict(table=stab, labels=fmt, labels_tex=[tex_text(s) for s in fmt],
                             rule="100 x share with one decimal when 0 < share < 1%, otherwise no decimals",
                             annotation_call_indices=[c["index"] for c in ctx.calls_of("text")])
    P["support_tables"] = [dict(
        table=T.write("c_share_by_repetition.dat", [("rep", list(range(1, len(reps["hms"]) + 1))),
                                                    ("preset", reps["hms"]), ("random", reps["hms2"])]),
        description="fraction of the 2e4 samples sent to the accurate model in each of the 400 repetitions: preset "
                    "margin (|g_lo| <= 0.30) and randomized routing (margin samples plus each other sample with "
                    "probability 0.10); their means are the printed shares; not plotted")]
    P["printed_numbers"] = [dict(text=s, where=f"above box {i + 1} ({labels[i]})", value=share[k],
                                 rule="share of samples evaluated with the accurate model, mean over the 400 repetitions"
                                      + (" (0 by construction)" if k == "surr" else " (1 by construction)" if k == "mc" else
                                         f" = mean of c_share_by_repetition.dat column "
                                         f"{'preset' if k == 'hms' else 'random'}"))
                            for i, (k, s) in enumerate(zip(ns["order"], fmt))]
    P["notes"] = [
        f"Four-branch series-system benchmark with two standard normal inputs, p_true = {ns['P_TRUE']:.6g} from 1e7 "
        "samples; 400 repetitions of N = 2e4 samples; seed 20261018 (shared with surrogate_bias_and_cost.py panels a-b, which run first).",
        "Each box summarizes 100 x (p_hat / p_true - 1) over the 400 repetitions; the raw values are in "
        "c_relerr_*.dat and the drawn statistics in c_boxstats.dat.",
        "Box plots use Matplotlib defaults except widths=0.55, patch_artist=True and showfliers=False: whiskers at "
        "the most extreme point within 1.5 IQR, no outlier markers. Medians #0b0b0b width 0.9; whiskers and caps "
        "#52514e width 0.6.",
        "Black diamonds (marker size 3 bp, edge width 1.0 bp, zorder 5) mark the mean of each box.",
        "Dashed line at 0 (#52514e, width 0.7, zorder 1). The x axis has no tick marks (length 0, pad 1.5) and "
        "two-line category labels at font size 6.8; x limits 0.5 to 4.5 come from boxplot's own autoscaling.",
        "Numbers at y = 70 (top aligned, 6.5 bp, #52514e) give the share of samples sent to the accurate model."]
    return P


# --------------------------------------------------------------------------------------------------- panel (d)
def build_d(ctx, T, problems):
    import numpy as np
    P = ctx.base()
    ns = ctx.ns
    slug = {"Independent SuS": "d_independent_sus", "Warm start": "d_warm_start", "Returned to SuS": "d_returned_to_sus"}
    desc = {"d_independent_sus": "evaluations for a 10% CoV in each hour, independent fixed-level SuS each hour "
                                 "(work-normalized C10 = mean fixed cost + mean variable cost x (CoV / 0.1)^2 over the 30 sweeps)",
            "d_warm_start": "the same for the warm-started importance-sampling sweep (hour 0 runs SuS)",
            "d_returned_to_sus": "hours in which at least one of the 30 warm-start sweeps returned to SuS (pilot ESS "
                                 "below 3.92, i.e., a predicted batch above 5000 samples), drawn at that hour's "
                                 "warm-start value; the number of sweeps per hour is in d_fallbacks_by_hour.dat"}
    series = []
    for c in ctx.calls_of("semilogy", "plot"):
        l = ctx.line_of(c)
        sid = slug.get(l["label"])
        check(sid is not None, f"d: unexpected label {l['label']}", problems)
        tab = T.write(sid + ".dat", [("hour", l["x"]), ("evals", l["y"])])
        series.append(series_entry(sid, tab, {"x": "hour", "y": "evals"}, l, c, desc[sid],
                                   units={"hour": "hour of day", "evals": "limit-state evaluations"}))
    s_sus = next(s for s in series if s["id"] == "d_independent_sus")
    s_w = next(s for s in series if s["id"] == "d_warm_start")
    s_x = next(s for s in series if s["id"] == "d_returned_to_sus")
    lsus = ctx.art[s_sus["artist_id"]]
    lw = ctx.art[s_w["artist_id"]]
    lx = ctx.art[s_x["artist_id"]]
    ratio = sum(lsus["y"]) / sum(lw["y"])
    check(ratio == ns["ratio_sweep"] or abs(ratio / ns["ratio_sweep"] - 1) < 1e-14,
          f"d: ratio from tables {ratio} != script {ns['ratio_sweep']}", problems)
    check(lx["x"] == ns["fb_hours"] and lx["y"] == [lw["y"][h] for h in ns["fb_hours"]], "d: crosses mismatch", problems)
    check(lsus["y"] == ns["C10_s"] and lw["y"] == ns["C10_w"], "d: plotted series differ from S['C10_*']", problems)
    P["series"] = series
    common_extras(P, ctx, series)
    fbt = T.write("d_fallbacks_by_hour.dat", [("hour", list(range(24))), ("nfallback", ns["fb_count_by_hour"])])
    P["support_tables"] = [dict(table=fbt, description=f"number of the {ns['REPS']} warm-start sweeps that returned to "
                                                       "SuS in each hour (R['fb'].sum(0)); hours with nfallback > 0 have a "
                                                       "cross; not plotted")]
    ann = next(a for a in P["annotations"] if a["text"].startswith("sweep"))
    P["printed_numbers"] = [dict(text=ann["text"], where="annotation at the lower right", value=ratio,
                                 rule="sum over the 24 hours of d_independent_sus.evals divided by the sum of "
                                      "d_warm_start.evals, formatted %.1f")]
    P["notes"] = [
        f"Ten-dimensional four-branch benchmark whose failure region rotates 5 deg an hour (speed {ns['FIG_SPEED']}x, "
        f"about 0.3 sigma an hour), std inflation {ns['INFL_MAIN']}, {ns['REPS']} repetitions of the 24-hour sweep, "
        "seed 20261021; p_F(h) from 1e-4 (7 h) to 1e-3 (19 h).",
        "Independent SuS: #eb6834 solid line with circles; warm start: #2a78d6 solid line with squares (markers 2.6 bp "
        "with white 0.5-bp edges; lines 1.4 bp).",
        f"Crosses (#0b0b0b, 4 bp, edge 0.8 bp, zorder 6, label 'Returned to SuS') mark the hours {ns['fb_hours']} in "
        f"which at least one sweep fell back to SuS ({ns['fb_count']} of {ns['REPS'] * 23} warm hours in all).",
        "The annotation 'sweep 9.1x fewer evaluations' is right/bottom aligned at data (23.3, 130), 6.8 bp, #52514e.",
        "y logarithmic from 1e2 to 1e6 with ticks at every decade (default log minor ticks); x linear from -0.5 to 23.5 "
        "with ticks 0, 6, 12, 18, 23."]
    return P


# --------------------------------------------------------------------------------------------------- panel (e)
def build_e(ctx, T, problems):
    P = ctx.base()
    ns = ctx.ns
    slug = {"Nonsequential, estimated variance": ("e_estimated_variance", "sd"),
            "Nonsequential, same $v$": ("e_known_v", "kv"), "Anytime-valid sequence": ("e_anytime_valid", "cs")}
    desc = {"sd": "fixed-sample bound with the sample standard deviation and Student-t quantiles",
            "kv": "fixed-sample bound with the known relative variance v: Zbar_n / (1 - 1.96 sqrt(v/n))",
            "cs": "anytime-valid Catoni-style confidence sequence (bets tuned to n* = 100)"}
    series = []
    for c in ctx.calls_of("plot"):
        l = ctx.line_of(c)
        base = re.sub(r" \([0-9.]+%\)$", "", l["label"])
        sid, key = slug[base]
        tab = T.write(sid + ".dat", [("n", l["x"]), ("pct", l["y"])])
        series.append(series_entry(sid, tab, {"x": "n", "y": "pct"}, l, c,
                                   f"percentage of the {ns['R']} sequences whose upper bound has fallen below the true "
                                   f"p_F by repetition n (cumulative), n = 2..{ns['TMAX']}: {desc[key]}",
                                   units={"n": "repetitions", "pct": "percent"}))
        check(abs(l["y"][-1] - 100 * ns["curve_at_tmax"][key]) < 1e-12, f"e: last value of {sid} mismatch", problems)
        check(l["label"] == f"{base} ({l['y'][-1]:.1f}%)", f"e: legend label {l['label']} not from the table", problems)
    P["series"] = series
    common_extras(P, ctx, series)
    P["support_tables"] = []
    P["printed_numbers"] = [dict(text=s["legend_label"], where="legend", value=ctx.art[s["artist_id"]]["y"][-1],
                                 rule="last row (n = 400) of the series table, formatted %.1f%%") for s in series]
    P["printed_numbers"].append(dict(text="nominal 2.5%", where="label of the dashed line",
                                     value=P["reference_lines"][0]["y"], rule="the dashed line's y value"))
    P["notes"] = [
        f"Known p_F = {ns['P']:g}, relative variance v = {ns['V']:.4f}, {ns['R']} sequences of up to {ns['TMAX']} "
        f"repetitions of n = {ns['N']} importance samples each; seed 20261018.",
        "Lines (1.4 bp, no markers): anytime-valid sequence #2a78d6, fixed-sample bound with known v #eb6834, "
        "Student-t bound #8a5cc7; plotted for n = 2..400 on a log x axis (minor ticks without labels).",
        "Legend entries are in reverse plotting order (the script passes h[::-1], l[::-1]); the percentages in the "
        "legend are each curve's value at n = 400 (44, 437 and 599 of the 2000 sequences). The legend shows 21.9 and 29.9 "
        "for 21.85 and 29.95, since their binary values round that way.",
        "Dashed line at 2.5% (#52514e, width 0.7, default zorder 2, drawn before the curves) labeled 'nominal 2.5%' at "
        "data (400, 3.7), right/bottom aligned, 6.5 bp.",
        "This panel uses Matplotlib's default tick widths (major 0.8 bp, minor 0.6 bp), unlike panels a-d (0.6 and 0.4), "
        "since early_stopping.py does not set them."]
    return P


BUILDERS = {"a": build_a, "b": build_b, "c": build_c, "d": build_d, "e": build_e}


def export(panels_present):
    import matplotlib
    import numpy as np
    for path in [os.path.join(OUT, "manifest.json")] + [folders.table(WRITTEN[p][0], f) for p in panels_present for f in WRITTEN[p][1]]:
        if os.path.exists(path):
            os.remove(path)
    T = Tables()
    problems = []
    manifest = dict(
        title="Data and styling of five Matplotlib panels for drawing them again with pgfplots; panels b, c, and e belong to the "
              "summary figure, and panels a and d do not",
        generated_by="export_benchmark_tables.py",
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        source=dict(scripts="repository folder", run_dir="build/pgf_run", captures="build/pgf_capture"),
        table_format="plain text; first row = column names; space-separated; no comment lines; floats in Python repr "
                     "(round-trip exact); read with \\addplot table[x=<col>, y=<col>] {tables/<file>}",
        units=dict(bp="PostScript point, 1/72 in: Matplotlib's point; use bp (or in) in TikZ for exact sizes",
                   texpt="TeX point, 1/72.27 in", fontsize_bp="font sizes in bp (8 bp = 8.03 TeX pt)",
                   em="legend spacings are in units of the legend font size",
                   coordinates="positions are data coordinates unless 'coords' says 'axes fraction' (0..1 of the axes box)",
                   rendered_bbox_bp="[x0, y0, x1, y1] from the figure's lower left corner, measured by Matplotlib (Agg)"),
        fonts="Matplotlib used Times New Roman (TimesNewRomanPSMT) for text and STIX for math (mathtext.fontset stix).",
        panels={})
    versions = None
    for p in sorted(panels_present):
        with open(os.path.join(CAP, f"panel_{p}.json")) as f:
            cap = json.load(f)
        versions = cap.get("versions", versions)
        ctx = PanelContext(p, cap)
        P = BUILDERS[p](ctx, T, problems)
        P["capture"] = dict(file=os.path.relpath(os.path.join(CAP, f"panel_{p}.json"), HERE), runtime_s=cap["runtime_s"],
                            files_saved_by_script=cap["saved_files"], kept=cap["kept"], thread_env=cap["env"])
        manifest["panels"][p] = P
        if "palette" not in manifest:
            manifest["palette"] = dict(cap["namespace"].get("palette", {}),
                                       roles="INK text/median, INK2 secondary text/ticks/reference lines, MUTED muted "
                                             "text, GRID grid lines, AXIS axis spines, S1-S4 series colors")
    manifest["environment"] = versions
    manifest["tables"] = T.written
    check(sorted(map(os.path.basename, T.written)) == sorted(f for p in panels_present for f in WRITTEN[p][1]),
          "the tables differ from the list WRITTEN", problems)
    manifest["capture_problems"] = problems
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(sanitize(manifest), f, indent=1, allow_nan=False)
    print(f"[export] {len(T.written)} tables and manifest.json written to {OUT}")
    if problems:
        print("[export] PROBLEMS:\n  " + "\n  ".join(problems))
    else:
        print("[export] all internal consistency checks passed")
    return problems


def compare_run_with_reference(panels_present):
    try:
        import fitz
    except ImportError:
        print("[run vs reference] skipped: PyMuPDF (fitz) is not installed")
        return {}
    import numpy as np
    out = {}
    for p in sorted(panels_present):
        cfg = PANELS[p]
        a, b = os.path.join(RUN, cfg["output"]), os.path.join(REF_DIR, cfg["reference"])
        da, db = fitz.open(a), fitz.open(b)
        ra = re.sub(rb"/CreationDate \(D:[^)]*\)", b"", open(a, "rb").read())
        rb_ = re.sub(rb"/CreationDate \(D:[^)]*\)", b"", open(b, "rb").read())
        ia = np.frombuffer(da[0].get_pixmap(matrix=fitz.Matrix(6, 6), alpha=False).samples, np.uint8)
        ib = np.frombuffer(db[0].get_pixmap(matrix=fitz.Matrix(6, 6), alpha=False).samples, np.uint8)
        out[p] = dict(run_pdf=a, reference_pdf=b, page_bp=[da[0].rect.width, da[0].rect.height],
                      same_page_size=tuple(da[0].rect) == tuple(db[0].rect),
                      same_content_stream=da[0].read_contents() == db[0].read_contents(),
                      same_file_except_creation_date=ra == rb_,
                      identical_render_zoom6=bool(ia.shape == ib.shape and np.array_equal(ia, ib)))
        print(f"[run vs reference] {p}: content stream identical {out[p]['same_content_stream']}, file identical except "
              f"CreationDate {out[p]['same_file_except_creation_date']}, render identical {out[p]['identical_render_zoom6']}")
    with open(os.path.join(CAP, "run_vs_reference.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main(argv):
    if "--worker" in argv:
        run_worker(argv[argv.index("--worker") + 1])
        return 0
    panels = list(PANELS)
    if "--only" in argv:
        panels = [p.strip() for p in argv[argv.index("--only") + 1].split(",") if p.strip()]
    if "--export-only" not in argv:
        if os.path.isdir(RUN):
            shutil.rmtree(RUN)
        shutil.copytree(REPO, RUN, ignore=shutil.ignore_patterns(".git", "build", "tables", "dl", "__pycache__",
                                                                "*.pyc", ".DS_Store"))
        os.makedirs(CAP, exist_ok=True)
        for p in panels:
            cf = os.path.join(CAP, f"panel_{p}.json")
            if os.path.exists(cf):
                os.remove(cf)
        procs = {}
        t0 = time.time()
        for p in panels:
            log = open(os.path.join(CAP, f"panel_{p}.log"), "w")
            procs[p] = (subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--worker", p], cwd=RUN,
                                         stdout=log, stderr=subprocess.STDOUT), log)
            print(f"[run] panel {p}: {PANELS[p]['script']} {' '.join(PANELS[p]['argv'])} started", flush=True)
        failed = []
        for p, (proc, log) in procs.items():
            rc = proc.wait()
            log.close()
            print(f"[run] panel {p}: exit {rc} after {time.time() - t0:.0f} s", flush=True)
            if rc:
                failed.append(p)
        if failed:
            print(f"[run] FAILED panels: {failed}; see {CAP}/panel_<p>.log")
            return 1
    present = [p for p in PANELS if os.path.exists(os.path.join(CAP, f"panel_{p}.json"))]
    problems = export(present)
    if all(os.path.exists(os.path.join(RUN, PANELS[p]["output"])) for p in present):
        compare_run_with_reference(present)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

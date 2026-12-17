# Plot tables

Each table (`.dat`) is a text file with one header line and columns separated by blanks, as pgfplots reads it. In Python, `numpy.genfromtxt(path, names=True)` reads it, with `dtype=None` for the few tables that also have text columns.

| Folder | Tables | Contents |
|---|---|---|
| [`summary_figure/`](summary_figure/) | 20 | The data of the six plots, (a) to (f), of the [summary figure](../README.md#summary-figure) |
| [`method_benchmarks/`](method_benchmarks/) | 77 | Other tables of the benchmarks with known answers |
| [`dc_model_studies/`](dc_model_studies/) | 44 | Other tables of the studies with the DC model |
| [`ac_model_studies/`](ac_model_studies/) | 52 | Other tables of the studies with the AC model |

The READMEs of the folders with scripts name the script that writes each table. A table of the summary figure is in `summary_figure/` only, whichever script writes it. In the other folders, the first letter of a name, such as `d_` or `f_`, does not name a panel.

The file [`manifest.json`](manifest.json) holds the axes, ticks, labels, and styles of the five plots that [`export_benchmark_tables.py`](../summary_figure/export_benchmark_tables.py) records. Its letters a to e name these plots. Only its plots b, c, and e belong to panels of the summary figure.

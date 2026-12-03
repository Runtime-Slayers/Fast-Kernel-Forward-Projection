# Manuscript Sources — Fast-Kernel Forward Projection v2

LaTeX source files (two-column *Nature Communications* layout) for the study:
**"Fast-Kernel Forward Projection v2: higher-accuracy, generalised closed-form learning without backpropagation"** — Team 8, Semester 6, Amrita Vishwa Vidyapeetham.

Grounded in O'Shea & Rajendran, *Nature Communications* (2026) 17:2414 (`doi:10.1038/s41467-026-69161-1`).

## Contents

| Path | Purpose |
| :--- | :--- |
| `paper.tex` (`paper_preamble.tex`, `paper_results.tex`, `paper_methods.tex`) | Full LaTeX source of the main two-column manuscript |
| `si.tex` | Supplementary Information: nomenclature, derivations, proofs, algorithms, complexity & extended tables |
| `figures/` | Programmatically generated PNG figures (`fig2`–`fig6`) from `../results/` |
| `tables/` | Auto-generated LaTeX tables (`table1.tex`–`table4_fewshot.tex`, `numbers.tex` macros) |
| `make_tables.py`, `make_figures.py` | Build scripts — every table macro and plot is generated directly from `../results/` |
| `references/` | Preceding Fast-Kernel FP v1 theoretical report (`dual_kernel_and_whitened_forward_projection_fast_kernel_fp.tex`) and v1 benchmark report (`v1_benchmarks_report.tex`) |

## Building the Manuscript & Regenerating Assets

> Note: Compiled PDFs are excluded from version control by repository policy (`.gitignore`). You can compile locally with `tectonic` or `pdflatex`.

```bash
python make_tables.py   # regenerate tables/ from ../results/
python make_figures.py  # regenerate figures/*.png from ../results/
tectonic paper.tex      # or: pdflatex paper && pdflatex paper
tectonic si.tex
```

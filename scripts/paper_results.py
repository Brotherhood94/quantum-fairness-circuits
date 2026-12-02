"""Generate Table 3 and Figure 11 from the finite-shot experiment summary."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATASETS = {
    "balanced": ("#245b78", "o"),
    "unequal": ("#a45925", "s"),
    "minority": ("#58773c", "^"),
}
PRECISIONS = (0.08, 0.04, 0.02)
PANELS = (
    ("dp_difference_mae", "(a) Demographic parity difference"),
    ("dp_ratio_mae", "(b) Demographic parity ratio"),
    ("eop_difference_mae", "(c) Equal opportunity difference"),
    ("eo_difference_mae", "(d) Equalized odds difference"),
)
TABLE_FIELDS = ("dp_difference_mae", "eo_difference_mae", "eo_difference_mean_width")


def load_settings(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    indexed = {(row["example"], row["precision"]): row for row in rows}
    expected = {(dataset, epsilon) for dataset in DATASETS for epsilon in PRECISIONS}
    if len(indexed) != len(rows) or indexed.keys() != expected:
        raise ValueError(f"{path} must contain one entry for each of the nine paper settings")
    return {
        dataset: [indexed[dataset, epsilon] for epsilon in PRECISIONS]
        for dataset in DATASETS
    }


def write_table(settings, output_dir):
    tex = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Dataset & $\epsilon$ & \shortstack{MAE of\\$\Delta_{\mathrm{DP}}$}"
        r" & \shortstack{MAE of\\$\Delta_{\mathrm{EO}}$} & \shortstack{EOD\\width} \\",
        r"\midrule",
    ]
    with (output_dir / "table-3.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "epsilon", *TABLE_FIELDS))
        for dataset, rows in settings.items():
            values = [
                [format(row[key], fmt) for key, fmt in zip(TABLE_FIELDS, (".4f", ".4f", ".3f"))]
                for row in rows
            ]
            # The paper marks all minima tied at the reported precision.
            minima = [min(column, key=float) for column in zip(*values)]
            if dataset != "balanced":
                tex.append(r"\addlinespace")
            for index, (row, cells) in enumerate(zip(rows, values)):
                epsilon = f"{row['precision']:.2f}"
                writer.writerow((dataset.capitalize(), epsilon, *cells))
                label = r"\multirow{3}{*}{" + dataset.capitalize() + "}" if index == 0 else ""
                result = [
                    r"\textbf{" + value + "}" if value == minimum else value
                    for value, minimum in zip(cells, minima)
                ]
                tex.append(" & ".join((label, epsilon, *result)) + r" \\")
    tex.extend((r"\bottomrule", r"\end{tabular}"))
    (output_dir / "table-3.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def write_figure(settings, output_dir):
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.7))
    for ax, (metric, title) in zip(axes.flat, PANELS):
        for dataset, rows in settings.items():
            color, marker = DATASETS[dataset]
            ax.plot(PRECISIONS, [row[metric] for row in rows], label=dataset.capitalize(),
                    color=color, marker=marker, markersize=4, linewidth=1)
        ax.set_xticks(PRECISIONS)
        ax.invert_xaxis()
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"Probability precision $\epsilon$")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean absolute error")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=0.6, w_pad=1.6, h_pad=1.5)
    fig.savefig(output_dir / "figure-11.pdf", bbox_inches="tight", pad_inches=0.03,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="directory with summary.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="destination for the table and figure")
    args = parser.parse_args()
    settings = load_settings(args.results_dir / "summary.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(settings, args.output_dir)
    write_figure(settings, args.output_dir)


if __name__ == "__main__":
    main()

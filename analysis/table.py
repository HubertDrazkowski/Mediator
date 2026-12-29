"""Generate the plain online-estimation table from computed, one-decimal reductions."""

HEADER = r"""\begin{table}[!htbp]
\centering
\caption{Percentage reduction in median cumulative pseudo-regret
of CTsallis-INF relative to Tsallis-INF. The last two columns
use online estimates initialized with 500 or $2{,}000$
action--mediator pairs. Dimensions give the numbers of actions
and mediators, respectively. The number of vertices is $v$.
For the 70 random graphs we normalize regret on each graph
before taking the median.}
\label{tab:online-summary}
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}
\toprule
Experiment & Setting & Known $\mathbf{M}$ & 500 pairs & $2{,}000$ pairs \\
\midrule"""
FOOTER = r"""\bottomrule
\end{tabular*}
\end{table}
"""


def render(rows):
    lines = [HEADER]
    previous = None
    for row in rows:
        key = row["setting"]
        if key.startswith("random_"):
            family = "70 random graphs"
            condition = "Stationary" if key.endswith("_stationary") else "Switching"
        elif key.startswith("transpose_"):
            family = "Vertex actions" if "_vertex_" in key else "Edge actions"
            condition = "$v=" + key.split("_n")[-1] + "$"
        elif key.startswith("star_"):
            family, condition = "Project STAR", "5 paired runs"
        else:
            family = "Stationary" if key.endswith("_stationary") else "Deterministic switching"
            condition = "$" + key.split("_")[0].replace("x", r"\times") + "$"
        if previous is not None and family != previous:
            lines.append(r"\addlinespace")
        cells = [family if family != previous else "", condition,
                 row["known"], row["500"], row["2000"]]
        lines.append(" & ".join(cells) + r" \\")
        previous = family
    return "\n".join([*lines, FOOTER])


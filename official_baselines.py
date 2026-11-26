"""Rankings from the authors' own code, on the same windows as every other method.

CIRCA (Li et al., KDD 2022): https://github.com/NetManAIOps/CIRCA (commit in baselines/README). We call its
RHTScorer (regression-based hypothesis testing with the linear additive-noise regressor, the authors' default)
followed by its DAScorer (descendant adjustment, threshold 3, as in the authors' RHT-DA model). The graph is our G;
the scorers regress each node on its graph parents and their lags up to tau_max, learn the normal pattern on the
case's history before the window, and score the window.

BARO (Pham et al., FSE 2024): https://github.com/phamquiluan/baro. We call its RobustScorer, the root-cause module
(robust_scorer); its change-point detector is replaced by the window every method receives, so all methods analyze
the same steps. Columns that BARO's preprocessing drops (constant in the history or in the window) get the lowest
ranks, in index order.

Only the data plumbing is ours: CIRCA's CaseData is replaced by a duck-typed object that hands the scorers the same
series, train-window and test-window lengths that CaseData would (no timestamps needed).
"""
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

_BASE = os.environ.get("CULPRIT_BASELINES", "./baselines")
sys.path.insert(0, os.path.join(_BASE, "circa_src"))   # NetManAIOps/CIRCA @ 0215e18
sys.path.insert(0, os.path.join(_BASE, "baro_src"))    # phamquiluan/baro @ e35f4ec
sys.path.insert(0, os.path.join(_BASE, "tqdm_src"))    # tqdm/tqdm @ 9cf5a12 (BARO imports it for progress bars)

from sklearn.linear_model import LinearRegression  # noqa: E402

from circa.alg.ci import DAScorer, RHTScorer  # noqa: E402
from circa.alg.ci.anm import ANMRegressor  # noqa: E402
from circa.model.graph import MemoryGraph, Node  # noqa: E402
from baro.root_cause_analysis import robust_scorer  # noqa: E402


class _Case:
    """What CIRCA's scorers read from circa.model.case.CaseData."""

    def __init__(self, series, train_window, test_window):
        self._series, self.train_window, self.test_window = series, train_window, test_window

    def load_data(self, graph=None, current=None):
        return self._series


class _IndexNode(Node):
    """CIRCA's Node with its hash fixed to the node's index. CIRCA keeps nodes in sets, and its descendant adjustment
    visits each topological level in set order; on graphs with feedback loops (HAI, SWaT) that order changes the
    scores, and with string hashes it changes with Python's per-process hash seed. Fixed hashes make runs repeat."""

    def __init__(self, j):
        super().__init__("c%d" % j, "x")
        self._j = j

    def __hash__(self):
        return self._j


class CircaRanker:
    def __init__(self, parents, tau_max=1, da=True):
        """parents[j]: indices of j's graph parents (contemporaneous edges; cycles are allowed by CIRCA)."""
        self.d = len(parents)
        self.nodes = [_IndexNode(j) for j in range(self.d)]
        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        for j, ps in enumerate(parents):
            for p in ps:
                if p != j:
                    g.add_edge(self.nodes[p], self.nodes[j])
        self.graph = MemoryGraph(g)
        self.tau_max, self.da = tau_max, da
        self.index = {n: j for j, n in enumerate(self.nodes)}

    def rank(self, history, window):
        """history (T, d) normal steps before the window, window (L, d) -> node indices, most suspicious first."""
        X = np.vstack([history, window])
        # CIRCA's CaseData drops constant series (prune=True); we do the same
        series = {self.nodes[j]: X[:, j] for j in range(self.d) if np.ptp(X[:, j]) > 0}
        case = _Case(series, train_window=len(history), test_window=len(window))
        scores = RHTScorer(tau_max=self.tau_max, regressor=ANMRegressor(regressor=LinearRegression())).score(
            graph=self.graph, data=case, current=0.0)
        if self.da:
            scores = DAScorer(threshold=3).score(graph=self.graph, data=case, current=0.0, scores=scores)
        items = sorted(scores.items(), key=lambda item: self.index[item[0]])       # exact ties: by node index
        ranked = [self.index[n] for n, _ in sorted(items, key=lambda item: item[1].key, reverse=True)]
        return ranked + [j for j in range(self.d) if j not in set(ranked)]


def baro_rank(history, window):
    """BARO's RobustScorer on the same history and window -> node indices, most suspicious first."""
    d = history.shape[1]
    df = pd.DataFrame(np.vstack([history, window]), columns=["c%d" % j for j in range(d)])
    df.insert(0, "time", np.arange(len(df)))
    ranked = [int(c[1:]) for c in robust_scorer(df, inject_time=len(history))["ranks"]]
    return ranked + [j for j in range(d) if j not in set(ranked)]

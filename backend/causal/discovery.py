"""Real Causal Discovery Engine for CausalTwin.

Implements observational causal discovery without equating correlation with causation:
1. DirectLiNGAM (Linear Non-Gaussian Acyclic Model; Shimizu et al., 2011)
   - Uses `causallearn` if installed, with an exact pure-NumPy/SciPy implementation
     built in so discovery is always fast, deterministic, and dependency-resilient.
2. PC Algorithm (Constraint-based with Fisher-Z partial correlation CI tests,
   separating sets, v-structure orientation, and Meek rules R1-R3).
3. Hybrid BIC Score Search (greedy DAG orientation using BIC-penalized Ridge scores).

Every discovered edge is quantified with:
- Structural path coefficient (raw and standardized)
- Partial correlation and Fisher-Z p-value given parents
- Empirical bootstrap edge stability across resamples
- Explicit origin tagging (`discovered` vs `domain_assumption`)
"""

from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


# ---------------------------------------------------------------------------
# Lightweight DAG helpers (works seamlessly with or without NetworkX)
# ---------------------------------------------------------------------------

def topological_sort(nodes: List[str], edges: List[Tuple[str, str]]) -> Optional[List[str]]:
    """Return topological ordering of nodes, or None if a cycle exists."""
    in_deg = {n: 0 for n in nodes}
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for u, v in edges:
        if u in adj and v in in_deg:
            adj[u].append(v)
            in_deg[v] += 1

    queue = deque([n for n in nodes if in_deg[n] == 0])
    order: List[str] = []
    while queue:
        curr = queue.popleft()
        order.append(curr)
        for nxt in adj[curr]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    return order if len(order) == len(nodes) else None


def get_ancestors(nodes: List[str], edges: List[Tuple[str, str]], target: str) -> Set[str]:
    """Return all proper ancestors of target in directed graph."""
    parents: Dict[str, List[str]] = {n: [] for n in nodes}
    for u, v in edges:
        if v in parents:
            parents[v].append(u)

    visited: Set[str] = set()
    stack = list(parents.get(target, []))
    while stack:
        curr = stack.pop()
        if curr not in visited:
            visited.add(curr)
            stack.extend(parents.get(curr, []))
    return visited


def get_descendants(nodes: List[str], edges: List[Tuple[str, str]], source: str) -> Set[str]:
    """Return all proper descendants of source in directed graph."""
    children: Dict[str, List[str]] = {n: [] for n in nodes}
    for u, v in edges:
        if u in children:
            children[u].append(v)

    visited: Set[str] = set()
    stack = list(children.get(source, []))
    while stack:
        curr = stack.pop()
        if curr not in visited:
            visited.add(curr)
            stack.extend(children.get(curr, []))
    return visited


def shortest_directed_distance(
    nodes: List[str], edges: List[Tuple[str, str]], start: str, target: str
) -> Optional[int]:
    """BFS shortest directed path length from start to target."""
    if start == target:
        return 0
    children: Dict[str, List[str]] = {n: [] for n in nodes}
    for u, v in edges:
        if u in children:
            children[u].append(v)
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        node, dist = queue.popleft()
        for ch in children.get(node, []):
            if ch == target:
                return dist + 1
            if ch not in visited:
                visited.add(ch)
                queue.append((ch, dist + 1))
    return None


def _ensure_dag(
    nodes: List[str], weighted_edges: List[Tuple[str, str, float]]
) -> List[Tuple[str, str]]:
    """Break any cycles by removing the weakest edges in cycles."""
    sorted_edges = sorted(weighted_edges, key=lambda item: abs(item[2]), reverse=True)
    kept: List[Tuple[str, str]] = []
    for u, v, _ in sorted_edges:
        if u == v:
            continue
        candidate = kept + [(u, v)]
        if topological_sort(nodes, candidate) is not None:
            kept = candidate
    return kept


# ---------------------------------------------------------------------------
# Statistical primitives (Fisher-Z partial correlation & DirectLiNGAM measure)
# ---------------------------------------------------------------------------

def fisher_z_test(
    X: np.ndarray, i: int, j: int, cond_set: Tuple[int, ...]
) -> Tuple[float, float]:
    """Compute partial correlation r_{ij | S} and two-sided Fisher-Z p-value."""
    n = X.shape[0]
    if len(cond_set) == 0:
        xi, xj = X[:, i], X[:, j]
        if np.std(xi) < 1e-12 or np.std(xj) < 1e-12:
            return 0.0, 1.0
        r = float(np.corrcoef(xi, xj)[0, 1])
    else:
        idx = [i, j] + list(cond_set)
        sub = X[:, idx]
        cov = np.cov(sub, rowvar=False)
        # Regularize slightly to prevent singular matrix under collinearity
        cov = cov + np.eye(cov.shape[0]) * 1e-8
        try:
            prec = np.linalg.pinv(cov)
            denom = np.sqrt(max(prec[0, 0] * prec[1, 1], 1e-15))
            r = float(-prec[0, 1] / denom)
        except np.linalg.LinAlgError:
            return 0.0, 1.0

    r = float(np.clip(r, -0.999999, 0.999999))
    dof = n - len(cond_set) - 3
    if dof <= 1:
        return r, 1.0
    z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return r, p_val


def _diff_mutual_info(xi_std: np.ndarray, xj_std: np.ndarray, ri_j: np.ndarray, rj_i: np.ndarray) -> float:
    """Shimizu et al. (2011) kernel-free differential entropy proxy M(xi -> xj).

    Positive value favors xi -> xj (residual of xj on xi is more independent of xi
    than residual of xi on xj is of xj) via Hyvarinen's non-Gaussian negentropy approximation.
    """
    k1 = 79.047
    k2 = 7.4129
    gamma = 0.37457

    def negentropy(u: np.ndarray) -> float:
        u = u / max(float(np.std(u)), 1e-12)
        t1 = float(np.mean(np.log(np.cosh(u)))) - gamma
        t2 = float(np.mean(u * np.exp(-0.5 * (u ** 2))))
        return k1 * (t1 ** 2) + k2 * (t2 ** 2)

    ri_j_std = ri_j / max(float(np.std(ri_j)), 1e-12)
    rj_i_std = rj_i / max(float(np.std(rj_i)), 1e-12)

    # T(xi -> xj) = H(xi) + H(rj_i) - (H(xj) + H(ri_j))
    # Since H(u) = H_gauss(u) - J(u), for standardized variables H_gauss is equal,
    # so difference in mutual information proxy reduces to negentropy difference + log-std ratio.
    mi_diff = (
        (negentropy(xi_std) + negentropy(rj_i_std))
        - (negentropy(xj_std) + negentropy(ri_j_std))
    )
    return float(mi_diff)


def build_prior_knowledge_matrix(
    cols: List[str],
    outcome: Optional[str] = None,
    outcome_as_sink: bool = True,
    semantic_roles: Optional[Dict[str, str]] = None,
    forbidden_edges: Optional[List[Dict[str, str]]] = None,
) -> Tuple[np.ndarray, Set[Tuple[str, str]], List[str]]:
    """Build lingam/causal-learn prior_knowledge matrix PK (p x p).

    Convention:
      PK[target, source] == 0   -> directed path source -> target is FORBIDDEN
      PK[target, source] == -1  -> unconstrained
    """
    p = len(cols)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    pk = -1 * np.ones((p, p), dtype=int)
    forbidden_pairs: Set[Tuple[str, str]] = set()
    exogenous_nodes: List[str] = []

    roles = semantic_roles or {}

    # 1. Forbid all incoming edges into exogenous_context nodes
    for col in cols:
        if roles.get(col) == "exogenous_context":
            exogenous_nodes.append(col)
            exo_i = col_to_idx[col]
            for src_i, src_col in enumerate(cols):
                if src_i != exo_i:
                    pk[exo_i, src_i] = 0
                    forbidden_pairs.add((src_col, col))

    # 2. Forbid all outgoing edges from outcome_kpi when terminal sink constraint is enabled
    if outcome_as_sink and outcome in col_to_idx:
        out_i = col_to_idx[outcome]
        for tgt_i, tgt_col in enumerate(cols):
            if tgt_i != out_i:
                pk[tgt_i, out_i] = 0
                forbidden_pairs.add((outcome, tgt_col))

    # 3. Forbid all explicit & semantic forbidden_edges
    for edge in forbidden_edges or []:
        if isinstance(edge, dict):
            src, tgt = edge.get("source"), edge.get("target")
        elif isinstance(edge, (list, tuple)) and len(edge) == 2:
            src, tgt = edge[0], edge[1]
        else:
            continue
        if src in col_to_idx and tgt in col_to_idx and src != tgt:
            pk[col_to_idx[tgt], col_to_idx[src]] = 0
            forbidden_pairs.add((str(src), str(tgt)))

    np.fill_diagonal(pk, -1)
    return pk, forbidden_pairs, exogenous_nodes


def _run_direct_lingam_matrix(
    X_std: np.ndarray,
    alpha: float = 0.05,
    prior_sink_idx: Optional[int] = None,
    prior_knowledge: Optional[np.ndarray] = None,
) -> Tuple[List[int], np.ndarray]:
    """Pure NumPy/SciPy DirectLiNGAM causal ordering + sparse adjacency estimation.

    Strictly respects prior_knowledge matrix PK where PK[target, source] == 0
    forbids any directed edge source -> target.
    Returns (causal_order, B_std) where B_std[target, source] is standardized effect.
    """
    n, p = X_std.shape
    pk = (
        prior_knowledge
        if (prior_knowledge is not None and prior_knowledge.shape == (p, p))
        else -1 * np.ones((p, p), dtype=int)
    )
    if prior_sink_idx is not None and 0 <= prior_sink_idx < p:
        pk = pk.copy()
        for tgt_i in range(p):
            if tgt_i != prior_sink_idx:
                pk[tgt_i, prior_sink_idx] = 0

    remaining = list(range(p))
    order: List[int] = []
    X_work = X_std.copy()

    while len(remaining) > 1:
        # 1. Exogenous roots (all incoming from remaining forbidden, not pure sink)
        exo_roots = [
            i
            for i in remaining
            if all(pk[i, j] == 0 for j in remaining if j != i)
            and not all(pk[j, i] == 0 for j in remaining if j != i)
        ]
        # 2. Exclude pure sinks (all outgoing to remaining forbidden) while non-sinks exist
        non_sinks = [
            i for i in remaining if not all(pk[j, i] == 0 for j in remaining if j != i)
        ]

        if exo_roots:
            candidates = exo_roots
        elif non_sinks:
            candidates = non_sinks
        else:
            candidates = list(remaining)

        m_scores: Dict[int, float] = {}
        for i in candidates:
            xi = X_work[:, i]
            std_i = max(float(np.std(xi)), 1e-12)
            xi_s = xi / std_i
            m_val = 0.0
            for j in remaining:
                if i == j:
                    continue
                # If j -> i is forbidden by prior knowledge, j cannot be an ancestor of i
                if pk[i, j] == 0:
                    continue
                # If i -> j is forbidden while j -> i is allowed, i should come after j
                if pk[j, i] == 0:
                    m_val -= 1.0
                    continue
                xj = X_work[:, j]
                std_j = max(float(np.std(xj)), 1e-12)
                xj_s = xj / std_j
                cov_ij = float(np.dot(xi_s, xj_s) / n)
                rj_i = xj_s - cov_ij * xi_s
                ri_j = xi_s - cov_ij * xj_s
                diff = _diff_mutual_info(xi_s, xj_s, ri_j, rj_i)
                m_val += -min(0.0, diff) ** 2
            m_scores[i] = m_val

        best_root = max(candidates, key=lambda idx: m_scores[idx])
        order.append(best_root)
        remaining.remove(best_root)

        # Regress out best_root from remaining variables that are allowed to be its descendants
        xr = X_work[:, best_root]
        denom = float(np.dot(xr, xr))
        if denom > 1e-12:
            for j in remaining:
                if pk[j, best_root] == 0:
                    continue
                beta = float(np.dot(X_work[:, j], xr) / denom)
                X_work[:, j] = X_work[:, j] - beta * xr

    if remaining:
        order.append(remaining[0])

    # Estimate sparse DAG edges respecting both causal order AND prior_knowledge
    B = np.zeros((p, p), dtype=float)
    pos_map = {node_idx: pos for pos, node_idx in enumerate(order)}

    for target_idx in range(p):
        preds = [
            idx
            for idx in range(p)
            if pos_map[idx] < pos_map[target_idx] and pk[target_idx, idx] != 0
        ]
        if not preds:
            continue
        y = X_std[:, target_idx]

        active = list(preds)
        while active:
            Xa = X_std[:, active]
            XtX = Xa.T @ Xa + 1e-4 * np.eye(len(active))
            coef = np.linalg.solve(XtX, Xa.T @ y)
            resid = y - Xa @ coef
            dof = max(1, n - len(active) - 1)
            sigma2 = float(np.dot(resid, resid) / dof)
            cov_b = sigma2 * np.linalg.inv(XtX)
            se = np.sqrt(np.maximum(np.diag(cov_b), 1e-15))
            t_stats = np.abs(coef / se)
            p_vals = 2.0 * (1.0 - stats.t.cdf(t_stats, df=dof))

            worst_i = int(np.argmax(p_vals))
            if p_vals[worst_i] > alpha or abs(coef[worst_i]) < 0.06:
                active.pop(worst_i)
            else:
                for k, src_idx in enumerate(active):
                    B[target_idx, src_idx] = float(coef[k])
                break

    return order, B


def _run_pc_algorithm_matrix(
    X_std: np.ndarray,
    alpha: float = 0.05,
    max_cond_size: int = 3,
    prior_sink_idx: Optional[int] = None,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Constraint-based PC algorithm (Fisher-Z CI tests, v-structures, Meek R1-R3).

    Returns (directed_edges, undirected_edges).
    """
    n, p = X_std.shape
    adj: List[Set[int]] = [set(range(p)) - {i} for i in range(p)]
    sep_sets: Dict[Tuple[int, int], Set[int]] = {}

    # Phase 1: Skeleton discovery via increasing conditioning set size
    for l in range(0, min(max_cond_size, p - 2) + 1):
        # Snapshot adjacency for order-independent PC-stable behavior
        adj_snapshot = [set(s) for s in adj]
        for i in range(p):
            for j in list(adj[i]):
                if i >= j or j not in adj[i]:
                    continue
                neighbors = sorted(adj_snapshot[i] - {j})
                if len(neighbors) < l:
                    continue
                removed = False
                for cond in combinations(neighbors, l):
                    _, p_val = fisher_z_test(X_std, i, j, cond)
                    if p_val > alpha:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sep_sets[(i, j)] = set(cond)
                        sep_sets[(j, i)] = set(cond)
                        removed = True
                        break
                if removed:
                    continue

    # Phase 2: Orient v-structures (unshielded colliders i -> k <- j)
    directed: Set[Tuple[int, int]] = set()
    undirected: Set[Tuple[int, int]] = set()
    for i in range(p):
        for j in adj[i]:
            if i < j:
                undirected.add((i, j))

    def is_undirected(a: int, b: int) -> bool:
        return (min(a, b), max(a, b)) in undirected

    def orient(src: int, dst: int) -> None:
        if prior_sink_idx is not None and src == prior_sink_idx:
            return
        key = (min(src, dst), max(src, dst))
        if key in undirected and (dst, src) not in directed:
            undirected.discard(key)
            directed.add((src, dst))

    for k in range(p):
        nbrs = sorted(adj[k])
        for i, j in combinations(nbrs, 2):
            if j not in adj[i]:  # unshielded triple i - k - j
                sep = sep_sets.get((i, j), set())
                if k not in sep:
                    orient(i, k)
                    orient(j, k)

    # Optional domain assumption: outcome variable is a terminal sink
    if prior_sink_idx is not None:
        for nbr in list(adj[prior_sink_idx]):
            if is_undirected(nbr, prior_sink_idx):
                orient(nbr, prior_sink_idx)

    # Phase 3: Meek orientation rules R1, R2, R3 until convergence
    changed = True
    while changed:
        changed = False
        for a, b in list(undirected):
            # R1: if exists c -> a and c not adj b, orient a -> b
            for u, v in [(a, b), (b, a)]:
                if not is_undirected(u, v):
                    continue
                r1 = any((c, u) in directed and v not in adj[c] for c in adj[u])
                if r1:
                    orient(u, v)
                    changed = True
                    break
                # R2: if exists c such that u -> c -> v, orient u -> v
                r2 = any((u, c) in directed and (c, v) in directed for c in range(p))
                if r2:
                    orient(u, v)
                    changed = True
                    break
                # R3: if exist non-adjacent c, d with u - c, u - d, c -> v, d -> v, orient u -> v
                cands = [c for c in adj[u] if is_undirected(u, c) and (c, v) in directed]
                r3 = any(
                    d not in adj[c]
                    for c, d in combinations(cands, 2)
                )
                if r3:
                    orient(u, v)
                    changed = True
                    break

    return sorted(directed), sorted(undirected)


def _run_bic_hill_climb_matrix(
    X_std: np.ndarray,
    prior_sink_idx: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Greedy BIC-penalized score-based DAG search."""
    n, p = X_std.shape
    nodes = [str(i) for i in range(p)]

    def local_bic(target: int, parents: List[int]) -> float:
        y = X_std[:, target]
        if not parents:
            rss = float(np.sum((y - y.mean()) ** 2))
        else:
            Xp = X_std[:, parents]
            coef, _, _, _ = np.linalg.lstsq(Xp, y, rcond=None)
            resid = y - Xp @ coef
            rss = float(np.sum(resid ** 2))
        rss = max(rss, 1e-10)
        k = len(parents) + 1
        return n * np.log(rss / n) + k * np.log(n)

    parents_map: Dict[int, List[int]] = {i: [] for i in range(p)}
    scores = {i: local_bic(i, []) for i in range(p)}
    edges: List[Tuple[int, int]] = []

    improved = True
    while improved:
        improved = False
        best_delta = -1.5  # Require meaningful BIC reduction
        best_action: Optional[Tuple[str, int, int]] = None

        # Consider adding an edge u -> v
        for u in range(p):
            if prior_sink_idx is not None and u == prior_sink_idx:
                continue
            for v in range(p):
                if u == v or u in parents_map[v] or len(parents_map[v]) >= 4:
                    continue
                cand_edges = [(str(a), str(b)) for a, b in edges] + [(str(u), str(v))]
                if topological_sort(nodes, cand_edges) is None:
                    continue
                new_score = local_bic(v, parents_map[v] + [u])
                delta = new_score - scores[v]
                if delta < best_delta:
                    best_delta = delta
                    best_action = ("add", u, v)

        if best_action is not None:
            _, u, v = best_action
            parents_map[v].append(u)
            scores[v] = local_bic(v, parents_map[v])
            edges.append((u, v))
            improved = True

    return edges


# ---------------------------------------------------------------------------
# Main public causal discovery interface
# ---------------------------------------------------------------------------

def discover_causal_graph(
    clean_df: pd.DataFrame,
    outcome: str,
    method: str = "direct_lingam",
    alpha: float = 0.05,
    n_bootstrap: int = 20,
    outcome_as_sink: bool = True,
    domain_edges: Optional[List[Dict[str, str]]] = None,
    forbidden_edges: Optional[List[Any]] = None,
    semantic_roles: Optional[Dict[str, str]] = None,
    ground_truth: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run causal discovery, compute edge metrics & bootstrap stability, and identify root causes."""
    cols = list(clean_df.columns)
    n_rows, p = clean_df.shape
    if p < 2 or n_rows < 15:
        raise ValueError(
            f"Insufficient data for causal discovery ({n_rows} rows, {p} usable variables)."
        )

    X_raw = clean_df.to_numpy(dtype=float)
    means = X_raw.mean(axis=0)
    stds = np.where(X_raw.std(axis=0, ddof=0) > 1e-12, X_raw.std(axis=0, ddof=0), 1.0)
    X_std = (X_raw - means) / stds

    col_to_idx = {c: i for i, c in enumerate(cols)}
    outcome_idx = col_to_idx.get(outcome)
    prior_sink_idx = outcome_idx if outcome_as_sink else None

    # Build formal DirectLiNGAM prior_knowledge matrix combining exogenous_context,
    # terminal outcome sink, and semantic/user forbidden edges.
    prior_knowledge, forbidden_set, exogenous_nodes = build_prior_knowledge_matrix(
        cols=cols,
        outcome=outcome,
        outcome_as_sink=outcome_as_sink,
        semantic_roles=semantic_roles,
        forbidden_edges=forbidden_edges,
    )
    has_prior_knowledge = bool(np.any(prior_knowledge == 0))

    domain_set: Set[Tuple[str, str]] = {
        (e["source"], e["target"])
        for e in (domain_edges or [])
        if e["source"] in col_to_idx and e["target"] in col_to_idx and e["source"] != e["target"]
    }

    method_norm = method.lower().strip()
    if method_norm not in {"direct_lingam", "pc", "bic_score"}:
        method_norm = "direct_lingam"

    # Run primary discovery algorithm
    undirected_pairs: List[Tuple[str, str]] = []
    discovered_idx_edges: List[Tuple[int, int]] = []
    engine_note = ""

    if method_norm == "direct_lingam":
        used_external_lingam = False
        # 1. Try lingam.DirectLiNGAM or causal-learn DirectLiNGAM with prior_knowledge
        for pkg_name in ("lingam", "causallearn"):
            if used_external_lingam:
                break
            try:
                if pkg_name == "lingam":
                    import lingam  # type: ignore

                    model = lingam.DirectLiNGAM(
                        prior_knowledge=prior_knowledge if has_prior_knowledge else None
                    )
                else:
                    from causallearn.search.FCMBased.lingam import DirectLiNGAM  # type: ignore

                    model = DirectLiNGAM(
                        prior_knowledge=prior_knowledge if has_prior_knowledge else None
                    )
                model.fit(X_std)
                adj_mat = model.adjacency_matrix_
                for tgt in range(p):
                    for src in range(p):
                        if (
                            abs(adj_mat[tgt, src]) >= 0.08
                            and src != tgt
                            and prior_knowledge[tgt, src] != 0
                        ):
                            discovered_idx_edges.append((src, tgt))
                used_external_lingam = True
                engine_note = f"DirectLiNGAM via {pkg_name} with semantic prior knowledge matrix."
            except Exception:
                used_external_lingam = False

        if not used_external_lingam:
            _, B = _run_direct_lingam_matrix(
                X_std,
                alpha=alpha,
                prior_sink_idx=prior_sink_idx,
                prior_knowledge=prior_knowledge,
            )
            for tgt in range(p):
                for src in range(p):
                    if (
                        abs(B[tgt, src]) >= 0.06
                        and src != tgt
                        and prior_knowledge[tgt, src] != 0
                    ):
                        discovered_idx_edges.append((src, tgt))
            engine_note = (
                "DirectLiNGAM (Linear Non-Gaussian Acyclic Model with semantic prior knowledge constraints)."
                if has_prior_knowledge
                else "DirectLiNGAM (Linear Non-Gaussian Acyclic Model via pairwise negentropy independence)."
            )

    elif method_norm == "pc":
        dir_edges, undir_edges = _run_pc_algorithm_matrix(
            X_std, alpha=alpha, max_cond_size=3, prior_sink_idx=prior_sink_idx
        )
        discovered_idx_edges = list(dir_edges)
        # For undirected Markov-equivalent edges, record them explicitly as undirected
        # and orient using non-Gaussian asymmetry only if needed for DAG construction,
        # tagging their orientation uncertainty clearly.
        for a, b in undir_edges:
            undirected_pairs.append((cols[a], cols[b]))
            # Orient heuristically via pairwise LiNGAM score so SCM can still operate,
            # while marking `orientation_uncertain=True`.
            xa, xb = X_std[:, a], X_std[:, b]
            cov_ab = float(np.dot(xa, xb) / n_rows)
            diff = _diff_mutual_info(xa, xb, xa - cov_ab * xb, xb - cov_ab * xa)
            if diff >= 0:
                discovered_idx_edges.append((a, b))
            else:
                discovered_idx_edges.append((b, a))
        engine_note = "PC Algorithm (Fisher-Z conditional independence tests, v-structures, and Meek rules)."

    else:
        discovered_idx_edges = _run_bic_hill_climb_matrix(X_std, prior_sink_idx=prior_sink_idx)
        engine_note = "Greedy BIC-penalized score-based DAG search."

    # Filter forbidden edges and integrate explicit domain edges
    undirected_lookup = {tuple(sorted(pair)) for pair in undirected_pairs}
    raw_edges: Dict[Tuple[str, str], str] = {}
    for src_i, tgt_i in discovered_idx_edges:
        u, v = cols[src_i], cols[tgt_i]
        if (u, v) in forbidden_set:
            continue
        origin = "discovered"
        if outcome_as_sink and v == outcome and tuple(sorted((u, v))) in undirected_lookup:
            origin = "domain_assumption"
        raw_edges[(u, v)] = origin

    for u, v in domain_set:
        if (u, v) not in forbidden_set:
            raw_edges[(u, v)] = "domain_assumption"

    # Bootstrap stability estimation
    rng = np.random.default_rng(seed)
    boot_counts: Dict[Tuple[str, str], int] = {e: 0 for e in raw_edges}
    actual_boots = min(n_bootstrap, 20) if n_rows >= 30 else 0
    for _ in range(actual_boots):
        sample_idx = rng.integers(0, n_rows, size=n_rows)
        Xb = X_std[sample_idx]
        if method_norm == "pc":
            b_dir, b_undir = _run_pc_algorithm_matrix(
                Xb, alpha=alpha, max_cond_size=2, prior_sink_idx=prior_sink_idx
            )
            b_set = {(cols[a], cols[b]) for a, b in b_dir}
            for a, b in b_undir:
                b_set.add((cols[a], cols[b]))
                b_set.add((cols[b], cols[a]))
        elif method_norm == "bic_score":
            b_edges = _run_bic_hill_climb_matrix(Xb, prior_sink_idx=prior_sink_idx)
            b_set = {(cols[a], cols[b]) for a, b in b_edges}
        else:
            _, Bb = _run_direct_lingam_matrix(
                Xb,
                alpha=alpha,
                prior_sink_idx=prior_sink_idx,
                prior_knowledge=prior_knowledge,
            )
            b_set = {
                (cols[s], cols[t])
                for t in range(p)
                for s in range(p)
                if abs(Bb[t, s]) >= 0.06 and s != t and prior_knowledge[t, s] != 0
            }
        for e in boot_counts:
            if e in b_set:
                boot_counts[e] += 1

    # Compute standardized & raw structural path weights and conditional p-values
    # First ensure strict acyclicity (DAG)
    prelim_weighted: List[Tuple[str, str, float]] = []
    for (u, v) in raw_edges:
        r_uv, _ = fisher_z_test(X_std, col_to_idx[u], col_to_idx[v], ())
        boost = 2.0 if raw_edges[(u, v)] == "domain_assumption" else 1.0
        prelim_weighted.append((u, v, abs(r_uv) * boost))

    dag_edges = _ensure_dag(cols, prelim_weighted)
    dag_edge_set = set(dag_edges)

    # Fit per-node Ridge regressions on DAG parents to get true direct structural weights
    parents_of: Dict[str, List[str]] = {c: [] for c in cols}
    children_of: Dict[str, List[str]] = {c: [] for c in cols}
    for u, v in dag_edges:
        parents_of[v].append(u)
        children_of[u].append(v)

    std_weights: Dict[Tuple[str, str], float] = {}
    raw_weights: Dict[Tuple[str, str], float] = {}
    node_r2: Dict[str, float] = {}

    for tgt in cols:
        ps = parents_of[tgt]
        if not ps:
            node_r2[tgt] = 0.0
            continue
        p_idxs = [col_to_idx[p_name] for p_name in ps]
        t_idx = col_to_idx[tgt]

        reg_std = Ridge(alpha=1e-2)
        reg_std.fit(X_std[:, p_idxs], X_std[:, t_idx])
        node_r2[tgt] = round(float(max(0.0, reg_std.score(X_std[:, p_idxs], X_std[:, t_idx]))), 4)

        reg_raw = Ridge(alpha=1e-2)
        reg_raw.fit(X_raw[:, p_idxs], X_raw[:, t_idx])

        for k, src in enumerate(ps):
            std_weights[(src, tgt)] = float(reg_std.coef_[k])
            raw_weights[(src, tgt)] = float(reg_raw.coef_[k])

    # Compute total standardized causal effect of each variable on the outcome via
    # path-sum over the linear standardized structural matrix W_std:
    # (I - W_std)^{-1} gives total causal effect from every source to every target!
    W_std = np.zeros((p, p), dtype=float)
    for (u, v), w in std_weights.items():
        W_std[col_to_idx[v], col_to_idx[u]] = w
    try:
        total_effect_mat = np.linalg.inv(np.eye(p) - W_std)
    except np.linalg.LinAlgError:
        total_effect_mat = np.eye(p)

    # Build rich edge list
    gt_edge_set: Set[Tuple[str, str]] = set()
    if ground_truth:
        gt_edge_set = {(e["source"], e["target"]) for e in ground_truth.get("edges", [])}

    edges_out: List[Dict[str, Any]] = []
    for u, v in dag_edges:
        u_i, v_i = col_to_idx[u], col_to_idx[v]
        other_parents = tuple(col_to_idx[par] for par in parents_of[v] if par != u)
        part_r, p_val = fisher_z_test(X_std, u_i, v_i, other_parents)
        stability = (
            round(boot_counts.get((u, v), 0) / actual_boots, 2)
            if actual_boots > 0
            else None
        )
        origin = raw_edges.get((u, v), "discovered")
        is_undir = tuple(sorted((u, v))) in undirected_lookup and origin == "discovered"

        edge_rec: Dict[str, Any] = {
            "id": f"{u}->{v}",
            "source": u,
            "target": v,
            "standardized_weight": round(std_weights.get((u, v), 0.0), 4),
            "raw_weight": round(raw_weights.get((u, v), 0.0), 5),
            "partial_correlation": round(part_r, 4),
            "p_value": round(p_val, 6),
            "bootstrap_stability": stability,
            "origin": origin,
            "orientation_uncertain": is_undir,
            "direction_sign": "positive" if std_weights.get((u, v), 0.0) >= 0 else "negative",
        }
        if ground_truth:
            edge_rec["matches_ground_truth"] = (u, v) in gt_edge_set
            edge_rec["reversed_ground_truth"] = (v, u) in gt_edge_set
        edges_out.append(edge_rec)

    # Identify causal ancestors, root causes, mediators, and non-causal correlates
    ancestors = get_ancestors(cols, dag_edges, outcome) if outcome in col_to_idx else set()

    nodes_out: List[Dict[str, Any]] = []
    root_causes: List[Dict[str, Any]] = []
    topo_order = topological_sort(cols, dag_edges) or cols

    # Compute layered DAG layout coordinates (left-to-right by topological depth)
    depth_map: Dict[str, int] = {c: 0 for c in cols}
    for node in topo_order:
        if parents_of[node]:
            depth_map[node] = max(depth_map[par] + 1 for par in parents_of[node])
    # Place outcome at rightmost layer if it's a sink
    max_depth = max(depth_map.values()) if depth_map else 0
    if outcome in depth_map and not children_of[outcome]:
        depth_map[outcome] = max(depth_map[outcome], max_depth)

    for col in cols:
        idx = col_to_idx[col]
        corr_with_outcome = (
            float(np.corrcoef(X_std[:, idx], X_std[:, outcome_idx])[0, 1])
            if (outcome_idx is not None and col != outcome)
            else 1.0
        )
        total_std_effect = (
            float(total_effect_mat[outcome_idx, idx])
            if (outcome_idx is not None and col != outcome)
            else 1.0
        )
        dist = (
            shortest_directed_distance(cols, dag_edges, col, outcome)
            if outcome in col_to_idx
            else None
        )
        is_ancestor = col in ancestors
        in_degree = len(parents_of[col])
        out_degree = len(children_of[col])

        if col == outcome:
            role = "outcome"
        elif is_ancestor and in_degree == 0:
            role = "root_cause"
        elif is_ancestor:
            role = "mediator"
        else:
            role = "non_causal"

        # If no ancestor has in_degree == 0 (rare), treat furthest ancestors with strong effect as candidate root causes
        node_info = {
            "id": col,
            "label": col,
            "role": role,
            "in_degree": in_degree,
            "out_degree": out_degree,
            "parents": parents_of[col],
            "children": children_of[col],
            "distance_to_outcome": dist,
            "total_standardized_effect": round(total_std_effect, 4),
            "pearson_correlation_with_outcome": round(corr_with_outcome, 4),
            "explained_r2": node_r2.get(col, 0.0),
            "layer": depth_map.get(col, 0),
            "mean": round(float(means[idx]), 4),
            "std": round(float(stds[idx]), 4),
        }
        nodes_out.append(node_info)

        if role == "root_cause":
            root_causes.append(
                {
                    "variable": col,
                    "role": "root_cause",
                    "total_standardized_effect": round(total_std_effect, 4),
                    "direction": "increases_outcome" if total_std_effect > 0 else "decreases_outcome",
                    "distance_to_outcome": dist,
                    "downstream_children": children_of[col],
                    "explanation": (
                        f"Upstream exogenous candidate root cause with total standardized causal effect "
                        f"{total_std_effect:+.2f}σ on {outcome} across {dist} causal hop(s)."
                    ),
                }
            )

    # Fallback: if there are ancestors but none had in_degree == 0, surface top upstream ancestors
    if not root_causes and ancestors:
        anc_nodes = [n for n in nodes_out if n["id"] in ancestors]
        anc_nodes.sort(key=lambda n: (n["in_degree"], -abs(n["total_standardized_effect"])))
        for n in anc_nodes[:2]:
            n["role"] = "root_cause"
            root_causes.append(
                {
                    "variable": n["id"],
                    "role": "root_cause",
                    "total_standardized_effect": n["total_standardized_effect"],
                    "direction": "increases_outcome" if n["total_standardized_effect"] > 0 else "decreases_outcome",
                    "distance_to_outcome": n["distance_to_outcome"],
                    "downstream_children": n["children"],
                    "explanation": (
                        f"Primary upstream ancestor with total standardized causal effect "
                        f"{n['total_standardized_effect']:+.2f}σ on {outcome}."
                    ),
                }
            )

    root_causes.sort(key=lambda r: abs(r["total_standardized_effect"]), reverse=True)

    # Optional post-hoc ground-truth comparison (ONLY for synthetic demo verification)
    ground_truth_comparison: Optional[Dict[str, Any]] = None
    if ground_truth:
        discovered_only = {e for e, orig in raw_edges.items() if orig == "discovered" and e in dag_edge_set}
        tp = len(discovered_only & gt_edge_set)
        fp = len(discovered_only - gt_edge_set)
        fn = len(gt_edge_set - discovered_only)
        reversed_cnt = sum(1 for (u, v) in discovered_only if (v, u) in gt_edge_set)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2 * precision * recall) / max(1e-9, precision + recall)
        shd = fp + fn - reversed_cnt  # Reversals count once in standard SHD
        ground_truth_comparison = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "reversed_edges": reversed_cnt,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1_score": round(f1, 3),
            "structural_hamming_distance": shd,
            "ground_truth_edges": ground_truth.get("edges", []),
            "note": (
                "Post-hoc comparison against known synthetic structural equations. "
                "Ground truth was NOT exposed to the discovery algorithm."
            ),
        }

    # Explicit scientific assumptions and caveats
    assumptions = [
        "Causal Sufficiency: Assumes no unmeasured confounders simultaneously influence two or more observed variables.",
        "Acyclicity (DAG): Assumes no instantaneous feedback loops among variables in the same time slice.",
        "Faithfulness & Parametric Form: Observational discovery estimates candidate causal structure under statistical independence / non-Gaussianity assumptions — observational data alone cannot prove causation without experimental validation.",
    ]
    if outcome_as_sink:
        assumptions.append(
            f"Domain Assumption Applied: '{outcome}' was constrained as a terminal sink variable (cannot cause upstream features)."
        )
    if domain_set:
        assumptions.append(
            f"Domain Assumptions Applied: {len(domain_set)} user-specified causal edge(s) included and visually distinguished from discovered edges."
        )
    if exogenous_nodes:
        assumptions.append(
            f"Semantic Guardrails: Incoming causal edges forbidden into exogenous context variable(s) ({', '.join(exogenous_nodes)})."
        )
    if forbidden_set:
        assumptions.append(
            f"Prior Knowledge Matrix: {len(forbidden_set)} physically/semantically forbidden directed edge(s) constrained to 0."
        )

    limitations: List[str] = []
    if n_rows < 100:
        limitations.append(
            f"Moderate/small sample size (n={n_rows}) increases bootstrap variance and risk of orientation errors."
        )
    if undirected_pairs:
        limitations.append(
            f"{len(undirected_pairs)} edge(s) were Markov-equivalent under PC conditional independence alone and carry orientation uncertainty."
        )
    if not ancestors:
        limitations.append(
            f"No statistically supported causal ancestors were discovered for '{outcome}' at alpha={alpha}. Consider adjusting alpha, changing discovery method, or verifying domain variables."
        )

    return {
        "method": method_norm,
        "engine_description": engine_note,
        "alpha": alpha,
        "n_samples": int(n_rows),
        "n_variables": int(p),
        "n_bootstrap": actual_boots,
        "outcome": outcome,
        "outcome_as_sink": outcome_as_sink,
        "topological_order": topo_order,
        "nodes": nodes_out,
        "edges": edges_out,
        "root_causes": root_causes,
        "ancestors_of_outcome": sorted(ancestors),
        "assumptions": assumptions,
        "limitations": limitations,
        "prior_knowledge_summary": {
            "exogenous_nodes": exogenous_nodes,
            "forbidden_edge_count": len(forbidden_set),
        },
        "ground_truth_comparison": ground_truth_comparison,
    }

from flask import Flask, jsonify, Response, request
import threading
import time
import math
import numpy as np

SEED = 43
np.random.seed(SEED)

RHO=998.2
MU=1.002e-3
G=9.81
H0=45
A_P=500

Enable_Random_Pumps=False
Pump_Fraction=0.08
Pump_Candidate_Percentile=60
Pump_Scale=1
Pump_ramp_Steps=(0.0, 0.2, 0.45, 0.7, 1)
Pump_reshuffle=0

def apply_random_pumps_from_reference(cache,Q_ref,pump_fraction=Pump_Fraction,candidate_percentile=Pump_Candidate_Percentile,seed=SEED):
    A = cache["A"]
    E_used = cache["E"]
    Q_ref = np.asarray(Q_ref, dtype=float)
    rng = np.random.default_rng(seed + 12345)
    absQ = np.abs(Q_ref)
    thr = np.percentile(absQ, candidate_percentile) if np.any(absQ > 0) else 0
    candidates = np.where(absQ >= max(thr, 1e-10))[0]
    if candidates.size == 0:
        A[:, 6] = 0
        return np.zeros(E_used, dtype=int)
    n_pumps = int(round(pump_fraction * E_used))
    n_pumps = max(1, min(n_pumps, candidates.size))
    chosen = rng.choice(candidates, size=n_pumps, replace=False)
    Pflag = np.zeros(E_used, dtype=int)
    Pflag[chosen] = np.where(Q_ref[chosen] >= 0, 1, -1)
    A[:, 6] = Pflag
    return Pflag

class HydraulicNetwork:
    def __init__(self):
        self._cache = None
    def generate_network(self, N, E=None, seed=SEED):
        if (self._cache is not None and
            self._cache["N"] == N and
            self._cache["seed"] == seed and
            ((E is None and self._cache["E"] is not None) or
             (E is not None and self._cache["E"] == E))):
            return self._cache
        rng = np.random.default_rng(seed)
        if N < 5:
            raise ValueError("Need at least 5 nodes to satisfy N_int > N_dem > N_src.")
        if E is None:
            E_used = int(rng.integers(N - 1, max(N, int(1.5 * N)) + 1))
        else:
            E_used = E
        if E_used < N - 1:
            raise ValueError("E must be >= N-1 to allow a connected graph.")
        nodes = np.arange(N)
        rng.shuffle(nodes)
        edges = []
        for k in range(1, N):
            j = nodes[k]
            i = nodes[int(rng.integers(0, k))]
            edges.append((i, j))
        existing = set()
        for (ii, jj) in edges:
            key = (min(ii, jj), max(ii, jj))
            existing.add(key)
        while len(edges) < E_used:
            ii = int(rng.integers(0, N))
            jj = int(rng.integers(0, N))
            if ii == jj:
                continue
            key = (min(ii, jj), max(ii, jj))
            if key in existing:
                continue
            existing.add(key)
            edges.append((ii, jj))
        deg = np.zeros(N, dtype=int)
        adj = [set() for _ in range(N)]
        for (ii, jj) in edges:
            ii = int(ii); jj = int(jj)
            deg[ii] += 1
            deg[jj] += 1
            adj[ii].add(jj)
            adj[jj].add(ii)
        eligible_internal = np.where(deg >= 2)[0]
        for _ in range(1000):
            Ns = int(rng.integers(1, max(2, (N // 4)/3)))
            Nd_min = Ns + 1
            Nd_max = int((N - Ns - 1) // 2)
            if Nd_max < Nd_min:
                continue
            Nd = int(rng.integers(Nd_min, Nd_max + 1))
            N_int = N - Ns - Nd
            if not (N_int > Nd > Ns):
                continue
            if eligible_internal.size < N_int:
                continue
            internal = rng.choice(eligible_internal, size=N_int, replace=False)
            remaining = [num for num in range(N) if num not in set(internal)]
            rng.shuffle(remaining)
            sources_list = []
            forbidden_s = set()
            for v in remaining:
                vv = int(v)
                if vv in forbidden_s:
                    continue
                sources_list.append(vv)
                forbidden_s.add(vv)
                forbidden_s.update(adj[vv])
                if len(sources_list) == Ns:
                    break
            if len(sources_list) != Ns:
                continue
            sources = np.array(sources_list, dtype=int)
            sources_set = set(int(s) for s in sources)
            demand_candidates = [int(v) for v in remaining if int(v) not in sources_set]
            demands_list = []
            forbidden = set()
            for v in demand_candidates:
                vv = int(v)
                if vv in forbidden:
                    continue
                demands_list.append(vv)
                forbidden.add(vv)
                forbidden.update(adj[vv])
                if len(demands_list) == Nd:
                    break
            if len(demands_list) != Nd:
                continue
            demands = np.array(demands_list, dtype=int)
            break
        else:
            raise RuntimeError("Failed to find Ns, Nd with N_int > N_dem > N_src; try larger N.")
        D = rng.uniform(0.3, 0.6, size=E_used)
        eps = rng.uniform(1e-6, 1e-4, size=E_used)
        L = rng.uniform(100, 800, size=E_used)
        alpha = rng.uniform(-0.02, 0.02, size=E_used)
        Pflag = np.zeros(E_used, dtype=int)
        p_src = rng.uniform(3e6, 6e6, size=Ns)
        p_dem = 1e6
        A = np.zeros((E_used, 7), dtype=float)
        for k, (ii, jj) in enumerate(edges):
            A[k, 0] = ii
            A[k, 1] = jj
            A[k, 2] = D[k]
            A[k, 3] = eps[k]
            A[k, 4] = L[k]
            A[k, 5] = alpha[k]
            A[k, 6] = Pflag[k]
        B = np.zeros((N, E_used), dtype=float)
        i_nodes = A[:, 0].astype(int)
        j_nodes = A[:, 1].astype(int)
        pipe_idx = np.arange(E_used)
        B[i_nodes, pipe_idx] = 1
        B[j_nodes, pipe_idx] = -1
        cache = {"N": N, "E": E_used, "seed": seed,"A": A, "B": B,"sources": sources, "demands": demands, "internal": internal,"p_src": p_src, "p_dem": p_dem}
        self._cache = cache
        return cache

network_manager = HydraulicNetwork()

def fast_dot_product(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def fast_matvec(A, x):
    m, n = A.shape
    result = np.zeros(m)
    for i in range(m):
        total = 0.0
        row = A[i]
        for j in range(n):
            total += row[j] * x[j]
        result[i] = total
    return result

def fast_matmat(A, B):
    m, n = A.shape
    p = B.shape[1]
    result = np.zeros((m, p))
    for i in range(m):
        row_A = A[i]
        for j in range(p):
            total = 0.0
            for k in range(n):
                total += row_A[k] * B[k, j]
            result[i, j] = total
    return result

def fast_vecmat(x, A):
    n = A.shape[1]
    result = np.zeros(n)
    for j in range(n):
        total = 0.0
        for i in range(len(x)):
            total += x[i] * A[i, j]
        result[j] = total
    return result

def hydraulic_residu(p, Q, N, E=None,rho=RHO, mu=MU, g=G,H0_pump=H0, a_p=A_P,seed=SEED,pump_lambda=1.0,pump_scale=1.0):
    cache = network_manager.generate_network(N, E,seed)
    A = cache["A"];B = cache["B"];sources= cache["sources"]
    demands= cache["demands"];internal= cache["internal"]
    p_src= cache["p_src"];p_dem= cache["p_dem"];E_used= cache["E"]
    p = np.asarray(p,dtype=float)
    Q = np.asarray(Q,dtype=float)
    p_full = p.copy()
    p_full[sources] = p_src
    p_full[demands] = p_dem
    i_nodes = A[:, 0].astype(int)
    j_nodes = A[:, 1].astype(int)
    r_all = np.zeros(B.shape[0])
    for k, q_val in enumerate(Q):
        r_all[i_nodes[k]] += q_val
        r_all[j_nodes[k]] -= q_val
    r_int = r_all[internal]
    D = A[:, 2]
    eps = A[:, 3]
    L = A[:, 4]
    alpha = A[:, 5]
    Pflag = A[:, 6]
    A_cs = 0.25 * np.pi * D**2
    Re = 4 * rho * np.abs(Q) / (np.pi * D * mu + 1e-30)
    f = np.zeros_like(Q)
    laminar   = Re < 2100
    turbulent = ~laminar
    f[laminar] = 64 / np.maximum(Re[laminar], 1e-30)
    if np.any(turbulent):
        term = (eps[turbulent] / 3.7)**1.11 + 6.9 / np.maximum(Re[turbulent], 1e-30)
        f[turbulent] = 1 / (-1.8 * np.log10(term))**2
    h_loss = f * (L / D) * (Q * np.abs(Q)) / (2 * g * A_cs**2)
    delta_z = -L * np.sin(alpha)
    H_p = (H0_pump - a_p * Q**2)
    H_p_eff = float(pump_lambda) * float(pump_scale) * H_p
    p_i = p_full[i_nodes]
    p_j = p_full[j_nodes]
    r_energy = p_i - p_j + rho * g * delta_z + Pflag * rho * g * H_p_eff - rho * g * h_loss
    return r_int, r_energy

def _finite_diff_jacobian(f, x, eps=1e-8):
    x = np.asarray(x, dtype=float)
    n = x.size
    f0 = np.asarray(f(x), dtype=float)
    m = f0.size
    J = np.zeros((m, n), dtype=float)
    for j in range(n):
        x_step = x.copy()
        eps_adaptive = eps * max(1, abs(x_step[j]))
        x_step[j] += eps_adaptive
        fj = np.asarray(f(x_step), dtype=float)
        J[:, j] = (fj - f0) / eps_adaptive
    return J

def inverse_matrix_gauss_jordan(A, pivot_eps=1e-18):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    Aug = np.zeros((n, 2 * n), dtype=float)
    Aug[:, :n] = A
    Aug[:, n:] = np.eye(n, dtype=float)
    for col in range(n):
        pivot_row = col + int(np.argmax(np.abs(Aug[col:, col])))
        pivot_val = Aug[pivot_row, col]
        if pivot_row != col:
            Aug[[col, pivot_row], :] = Aug[[pivot_row, col], :]
        pivot_val = Aug[col, col]
        Aug[col, :] = Aug[col, :] / pivot_val
        for r in range(n):
            if r == col:
                continue
            factor = Aug[r, col]
            if factor != 0:
                Aug[r, :] = Aug[r, :] - factor * Aug[col, :]
    A_inv = Aug[:, n:]
    return A_inv

def householder_solve(f, x0, tol=1e-8, max_iter=50, max_ls=20, s_min=1e-6, verbose=False):
    x  = np.asarray(x0, dtype=float)
    fk = np.asarray(f(x),  dtype=float)
    H = None
    recompute_J = True
    for k in range(max_iter):
        norm_f = math.sqrt(fast_dot_product(fk, fk))
        if verbose:
            print(f"Iter {k:3d}  ||f|| = {norm_f:.3e}")
        if norm_f <= tol:
            return x, fk, True, k
        if recompute_J or H is None:
            J = _finite_diff_jacobian(f, x)
            if J.shape[0] != J.shape[1]:
                raise ValueError("Jacobian is not square. Manual inverse requires square matrix.")
            H = -inverse_matrix_gauss_jordan(J)
            recompute_J = False
        fk_norm2 = fast_dot_product(fk, fk)
        dx = fast_matvec(H, fk)
        s = 1
        step_accepted = False
        for ell in range(max_ls):
            x_trial = x + s * dx
            f_trial = np.asarray(f(x_trial), dtype=float)
            trial_norm2 = fast_dot_product(f_trial, f_trial)
            if trial_norm2 < fk_norm2:
                step_accepted = True
                break
            eta = trial_norm2 / fk_norm2
            s = (math.sqrt(1 + 6* eta) - 1) / (3 * eta)
            if s < s_min:
                break
        if not step_accepted:
            recompute_J = True
            if verbose:
                print("  Line search failed; recomputing J next iteration.")
            continue
        Y   = f_trial - fk
        HKY = fast_matvec(H, Y)
        denom = fast_dot_product(dx, HKY)
        if abs(denom) < 1e-14:
            x, fk = x_trial, f_trial
            recompute_J = True
            continue
        numerator_vec = HKY + s * dx
        row = fast_vecmat(dx, H)
        for i in range(len(numerator_vec)):
            ni = numerator_vec[i]
            ri = row[i]
            for j in range(len(row)):
                H[i, j] -= (ni * row[j]) / denom
        x, fk = x_trial, f_trial
    return x, fk, False, max_iter

def solve_hydraulic_householder(N, E, p0, Q0,tol=1e-6, max_iter=50, verbose=False,pump_lambda=1, pump_scale=1):
    cache=network_manager.generate_network(N, E)
    sources=cache["sources"];demands=cache["demands"];internal=cache["internal"]
    p0 = np.asarray(p0, dtype=float)
    Q0 = np.asarray(Q0, dtype=float)
    unknown_nodes=internal
    N_unknown=len(unknown_nodes)
    p_unknown_0=p0[unknown_nodes]
    x0=np.concatenate([p_unknown_0, Q0])
    def F(x):
        p_unknown = x[:N_unknown]
        Q = x[N_unknown:]
        p_full=np.zeros(N)
        p_full[sources]=cache["p_src"]
        p_full[demands]=cache["p_dem"]
        p_full[unknown_nodes]=p_unknown
        r_int, r_energy =hydraulic_residu(p_full, Q, N, E,pump_lambda=pump_lambda,pump_scale=pump_scale)
        scale_mass   = 1
        scale_energy = 1 / (RHO * G * 10)
        return np.concatenate([scale_mass * r_int,scale_energy * r_energy])
    x_star, F_star, ok, iters = householder_solve(F, x0, tol=tol, max_iter=max_iter, verbose=verbose)
    p_unknown_sol= x_star[:N_unknown]
    Q_sol= x_star[N_unknown:]
    p_sol = np.zeros(N)
    p_sol[sources] =cache["p_src"]
    p_sol[demands] =cache["p_dem"]
    p_sol[unknown_nodes] =p_unknown_sol
    return p_sol, Q_sol, F_star, ok, iters

app = Flask(__name__)
latest_state = {"version": 0,"nodes": [],"edges": [],"convergence": {"status": "idle", "progress": 0.0, "iter": 0, "max_iter": 0, "norm": float("nan"), "tol": float("nan")},"config": {"N": 80, "E": 100, "version": 0}}
node_positions = {}
state_lock = threading.Lock()
_state_version = 0

def _bump_version():
    global _state_version
    _state_version += 1
    return _state_version

def _set_convergence(**kwargs):
    with state_lock:
        if "convergence" not in latest_state or not isinstance(latest_state["convergence"], dict):
            latest_state["convergence"] = {}
        latest_state["convergence"].update(kwargs)

def _set_network_state(state_obj):
    with state_lock:
        conv = latest_state.get("convergence", {"status": "idle", "progress": 0.0})
        cfg  = latest_state.get("config", {"N": 80, "E": 100, "version": 0})
        latest_state.clear()
        latest_state.update(state_obj)
        latest_state["convergence"] = conv
        latest_state["config"] = cfg
        latest_state["version"] = _bump_version()

_config_lock = threading.Lock()
_sim_config = {"N": 80, "E": 100, "version": 0}

def _get_sim_config():
    with _config_lock:
        return int(_sim_config["N"]), int(_sim_config["E"]), int(_sim_config["version"])

def _set_sim_config(N_new, E_new):
    N_new = int(N_new); E_new = int(E_new)
    if N_new < 5:
        raise ValueError("N must be >= 5")
    if E_new < N_new - 1:
        raise ValueError("E must be >= N-1 (connected graph)")
    with _config_lock:
        _sim_config["N"] = N_new
        _sim_config["E"] = E_new
        _sim_config["version"] += 1
        return int(_sim_config["version"])

@app.route("/config", methods=["GET", "POST"])
def config():
    if request.method == "GET":
        N, E, ver = _get_sim_config()
        return jsonify({"N": N, "E": E, "version": ver})
    data = request.get_json(silent=True) or {}
    if "N" not in data or "E" not in data:
        return jsonify({"ok": False, "error": "JSON must include N and E"}), 400
    try:
        ver = _set_sim_config(data["N"], data["E"])
        with state_lock:
            latest_state["config"] = {"N": int(data["N"]), "E": int(data["E"]), "version": int(ver)}
        return jsonify({"ok": True, "version": ver})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

def build_layout(cache, width=1400, height=700):
    global node_positions
    rng = np.random.default_rng(cache["seed"])
    sources  = cache["sources"]
    demands  = cache["demands"]
    internal = cache["internal"]
    node_positions = {}
    y_min = 0.1 * height
    y_max = 0.9 * height
    x_left    = 0.1 * width
    x_right   = 0.9 * width
    x_mid_min = 0.3 * width
    x_mid_max = 0.7 * width
    if len(sources) > 0:
        y_s = np.linspace(y_min, y_max, len(sources))
        for idx, node in enumerate(np.sort(sources)):
            node_positions[int(node)] = (float(x_left), float(y_s[idx]))
    if len(demands) > 0:
        y_d = np.linspace(y_min, y_max, len(demands))
        for idx, node in enumerate(np.sort(demands)):
            node_positions[int(node)] = (float(x_right), float(y_d[idx]))
    for node in internal:
        x = rng.uniform(x_mid_min, x_mid_max)
        y = rng.uniform(y_min, y_max)
        node_positions[int(node)] = (float(x), float(y))

def compute_node_elevations(cache):
    A = cache["A"]
    B = cache["B"]
    N = cache["N"]
    L = A[:, 4]
    alpha = A[:, 5]
    delta_z = -L * np.sin(alpha)
    m, n = B.shape
    M = fast_matmat(B, B.T)
    rhs = np.zeros(m)
    for k, dz in enumerate(delta_z):
        i = int(A[k, 0])
        j = int(A[k, 1])
        rhs[i] += dz
        rhs[j] -= dz
    ref = 0
    idx = [i for i in range(N) if i != ref]
    Mr = np.zeros((N - 1, N - 1), dtype=float)
    br = np.zeros(N - 1, dtype=float)
    for rr, i in enumerate(idx):
        br[rr] = float(rhs[i])
        for cc, j in enumerate(idx):
            Mr[rr, cc] = float(M[i, j])
    try:
        zr = fast_matvec(inverse_matrix_gauss_jordan(Mr), br)
    except Exception:
        zr = np.zeros(N - 1, dtype=float)
    z_nodes = np.zeros(N, dtype=float)
    for rr, i in enumerate(idx):
        z_nodes[i] = float(zr[rr])
    z_nodes[ref] = 0
    mean_val = sum(z_nodes) / N
    for i in range(N):
        z_nodes[i] = float(z_nodes[i]) - float(mean_val)
    return z_nodes

def network_to_state(cache, p_sol, Q_sol):
    A       = cache["A"]
    B       = cache["B"]
    sources = set(int(i) for i in cache["sources"])
    demands = set(int(i) for i in cache["demands"])
    N       = cache["N"]
    z_nodes = compute_node_elevations(cache)
    Q_sol = np.asarray(Q_sol, dtype=float)
    m, n = B.shape
    q_net_nodes = np.zeros(m)
    for k, q_val in enumerate(Q_sol):
        i = int(A[k, 0])
        j = int(A[k, 1])
        q_net_nodes[i] -= q_val
        q_net_nodes[j] += q_val
    nodes = []
    for i in range(N):
        if i in sources:
            t = "source"
        elif i in demands:
            t = "demand"
        else:
            t = "internal"
        x, y = node_positions.get(i, (0, 0))
        nodes.append({"id": int(i),"type": t,"p": float(p_sol[i]),"p_bar": float(p_sol[i] / 1e5),"x": float(x),"y": float(y),"z": float(z_nodes[i]),"q_net": float(q_net_nodes[i]),"q_unit": "m^3/s"})
    edges = []
    E_used = len(Q_sol)
    for k in range(E_used):
        i = int(A[k, 0])
        j = int(A[k, 1])
        pump = int(A[k, 6])
        edges.append({"id": int(k),"i": int(i),"j": int(j),"Q": float(Q_sol[k]),"pump": int(pump),"q_unit": "m^3/s"})
    return {"nodes": nodes, "edges": edges}

@app.route("/state")
def state():
    with state_lock:
        return jsonify(latest_state)

INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Hydraulic Network - Realtime Visualization</title>
<style>
  body {
    background: #020617;
    color: #e5e7eb;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 16px;
  }
  h1 { margin-bottom: 4px; font-size: 20px; }
  #info { font-size: 13px; opacity: 0.8; margin-bottom: 10px; text-align:center; max-width: 1100px; }

  .top-panels {
    width: 1400px;
    display: flex;
    gap: 10px;
    margin-bottom: 10px;
  }
  .panel {
    flex: 1;
    border-radius: 12px;
    border: 1px solid #1f2937;
    background: radial-gradient(circle at top, #111827, #020617);
    padding: 10px 12px;
  }
  .panel-title {
    font-size: 12px;
    opacity: 0.85;
    display:flex;
    justify-content: space-between;
    align-items:center;
    margin-bottom: 8px;
    gap: 10px;
    flex-wrap: wrap;
  }

  .progress {
    height: 10px;
    background: #0b1220;
    border: 1px solid #1f2937;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-bar {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #38bdf8, #22c55e);
    transition: width 120ms linear;
  }

  #convText {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    font-size: 11px;
    opacity: 0.85;
    white-space: nowrap;
  }

  .controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .control {
    display:flex;
    align-items:center;
    gap: 6px;
    font-size: 12px;
    opacity: 0.95;
  }
  .control input {
    width: 90px;
    background: #0b1220;
    border: 1px solid #1f2937;
    color: #e5e7eb;
    border-radius: 10px;
    padding: 6px 8px;
    outline: none;
    font-size: 12px;
  }
  .btn {
    background: #0b1220;
    border: 1px solid #1f2937;
    color: #e5e7eb;
    border-radius: 10px;
    padding: 6px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .btn:hover { border-color: #334155; }
  #cfgMsg {
    font-size: 12px;
    opacity: 0.85;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  }

  .network-wrapper {
    border-radius: 12px;
    border: 1px solid #1f2937;
    background: radial-gradient(circle at top, #111827, #020617);
    padding: 8px;
  }
  svg { background: transparent; }

  .node { stroke: #020617; stroke-width: 1.2; }
  .node.source { fill: #22c55e; filter: drop-shadow(0 0 6px rgba(34,197,94,0.9)); }
  .node.internal { fill: #3b82f6; filter: drop-shadow(0 0 5px rgba(59,130,246,0.8)); }
  .node.demand { fill: #ef4444; filter: drop-shadow(0 0 6px rgba(239,68,68,0.9)); }

  .node-label {
    fill: #e5e7eb;
    font-size: 10px;
    text-anchor: middle;
    pointer-events: none;
  }

  .pipe {
    stroke: #38bdf8;
    stroke-width: 3;
    stroke-linecap: round;
    stroke-dasharray: 10 8;
    animation: flow 1.2s linear infinite;
  }
  @keyframes flow { from { stroke-dashoffset: 0; } to { stroke-dashoffset: -18; } }

  .pipe.pump { stroke: #f9fafb; filter: drop-shadow(0 0 6px rgba(249,250,251,0.95)); }

  .legend {
    margin-top: 10px;
    font-size: 12px;
    display: flex;
    gap: 16px;
  }
  .legend-item { display: flex; align-items: center; gap: 5px; }
  .legend-dot { width: 10px; height: 10px; border-radius: 50%; }
  .legend-dot.source { background: #22c55e; }
  .legend-dot.internal { background: #3b82f6; }
  .legend-dot.demand { background: #ef4444; }

  #status { margin-top: 6px; font-size: 11px; opacity: 0.7; }
</style>
</head>
<body>
  <h1>Hydraulic Network - Realtime</h1>

  <div id="info">
    Pressures in bar, flow direction by moving dashes.
    Hover a node to see detailed pressure, elevation, and Q_net (m^3/s).
  </div>

  <div class="top-panels">
    <div class="panel">
      <div class="panel-title">
        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
          <div>Convergence</div>
          <div id="convText">idle</div>
        </div>

        <div class="controls">
          <div class="control">
            <span>N</span>
            <input id="NInput" type="number" min="5" step="1" value="80" />
          </div>
          <div class="control">
            <span>E</span>
            <input id="EInput" type="number" min="4" step="1" value="100" />
          </div>
          <button id="applyBtn" class="btn">Apply</button>
          <span id="cfgMsg"></span>
        </div>
      </div>
      <div class="progress"><div id="convBar" class="progress-bar"></div></div>
    </div>
  </div>

  <div class="network-wrapper">
    <svg id="networkSvg" width="1400" height="700"></svg>
  </div>

  <div class="legend">
    <div class="legend-item"><div class="legend-dot source"></div>Source node</div>
    <div class="legend-item"><div class="legend-dot internal"></div>Internal node</div>
    <div class="legend-item"><div class="legend-dot demand"></div>Demand node</div>
  </div>

  <div id="status">Waiting for data…</div>

<script>
const svg = document.getElementById("networkSvg");
const statusEl = document.getElementById("status");
const convBar  = document.getElementById("convBar");
const convText = document.getElementById("convText");

const NInput = document.getElementById("NInput");
const EInput = document.getElementById("EInput");
const applyBtn = document.getElementById("applyBtn");
const cfgMsg = document.getElementById("cfgMsg");

let lastCfgVersion = null;

function syncInputsFromServer(cfg) {
  if (!cfg || cfg.N == null || cfg.E == null) return;
  const ver = (cfg.version !== undefined && cfg.version !== null) ? Number(cfg.version) : null;
  if (lastCfgVersion === null) {
    NInput.value = cfg.N;
    EInput.value = cfg.E;
    lastCfgVersion = ver;
    EInput.min = Math.max(0, Number(cfg.N) - 1);
    return;
  }
  if (ver !== null && ver !== lastCfgVersion) {
    if (document.activeElement !== NInput) NInput.value = cfg.N;
    if (document.activeElement !== EInput) EInput.value = cfg.E;
    lastCfgVersion = ver;
    EInput.min = Math.max(0, Number(cfg.N) - 1);
  }
}

function createSvgElement(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function updateConvergence(conv) {
  if (!conv) {
    convBar.style.width = "0%";
    convText.textContent = "idle";
    return;
  }
  const pct = Math.max(0, Math.min(100, Math.round(100 * (conv.progress || 0))));
  convBar.style.width = pct + "%";
  const status = conv.status || "running";
  const iter = (conv.iter !== undefined) ? conv.iter : "-";
  const maxit = (conv.max_iter !== undefined) ? conv.max_iter : "-";
  const norm = (conv.norm !== undefined && isFinite(conv.norm)) ? Number(conv.norm).toExponential(2) : "-";
  const tol  = (conv.tol !== undefined && isFinite(conv.tol)) ? Number(conv.tol).toExponential(1) : "-";
  convText.textContent = `${status} | iter ${iter}/${maxit} | ||F||=${norm} | tol=${tol} | ${pct}%`;
}

let built = false;
let signature = "";
let lastVersion = -1;

const nodeEls = new Map();
const edgeEls = new Map();

const smoothNodeP = new Map();
const smoothEdgeQ = new Map();
const SMOOTH_ALPHA = 0.35;

function smooth(map, key, value) {
  if (!map.has(key)) { map.set(key, value); return value; }
  const prev = map.get(key);
  const next = prev + SMOOTH_ALPHA * (value - prev);
  map.set(key, next);
  return next;
}

function buildSvg(data) {
  svg.innerHTML = "";
  nodeEls.clear();
  edgeEls.clear();
  smoothNodeP.clear();
  smoothEdgeQ.clear();
  const nodeById = new Map();
  for (const n of data.nodes) nodeById.set(n.id, n);
  for (const e of data.edges) {
    const ni = nodeById.get(e.i);
    const nj = nodeById.get(e.j);
    if (!ni || !nj) continue;
    const line = createSvgElement("line", {
      x1: ni.x, y1: ni.y,
      x2: nj.x, y2: nj.y
    });
    line.classList.add("pipe");
    if (e.pump) line.classList.add("pump");
    line.style.animationDirection = (e.Q >= 0) ? "normal" : "reverse";
    svg.appendChild(line);
    edgeEls.set(e.id, line);
  }
  for (const n of data.nodes) {
    const circle = createSvgElement("circle", { cx: n.x, cy: n.y, r: 7 });
    circle.classList.add("node", n.type);
    const titleEl = createSvgElement("title", {});
    circle.appendChild(titleEl);
    svg.appendChild(circle);
    const idLabel = createSvgElement("text", { x: n.x, y: n.y + 3, class: "node-label" });
    idLabel.textContent = n.id;
    svg.appendChild(idLabel);
    const pLabel = createSvgElement("text", { x: n.x, y: n.y + 18, class: "node-label" });
    svg.appendChild(pLabel);
    const zLabel = createSvgElement("text", { x: n.x, y: n.y + 30, class: "node-label" });
    svg.appendChild(zLabel);
    const qLabel = createSvgElement("text", { x: n.x, y: n.y + 42, class: "node-label" });
    svg.appendChild(qLabel);
    nodeEls.set(n.id, { circle, titleEl, idLabel, pLabel, zLabel, qLabel });
  }
  built = true;
}

function updateSvg(data) {
  let pMin = Infinity, pMax = -Infinity;
  for (const n of data.nodes) {
    const pBar = smooth(smoothNodeP, n.id, n.p_bar);
    pMin = Math.min(pMin, pBar);
    pMax = Math.max(pMax, pBar);
  }
  if (!isFinite(pMin) || !isFinite(pMax)) { pMin = 0.0; pMax = 4.0; }
  const pRange = Math.max(0.1, pMax - pMin);
  const nodeById = new Map();
  for (const n of data.nodes) nodeById.set(n.id, n);
  for (const e of data.edges) {
    const line = edgeEls.get(e.id);
    if (!line) continue;
    const Qs = smooth(smoothEdgeQ, e.id, e.Q);
    const Qmag = Math.abs(Qs);
    const w = 1 + 4 * Math.min(Qmag / 0.02, 1.0);
    const ni = nodeById.get(e.i);
    const nj = nodeById.get(e.j);
    if (ni && nj) {
      line.setAttribute("x1", ni.x); line.setAttribute("y1", ni.y);
      line.setAttribute("x2", nj.x); line.setAttribute("y2", nj.y);
    }
    line.style.animationDirection = (Qs >= 0) ? "normal" : "reverse";
    line.setAttribute("stroke-width", w);
    if (e.pump && e.pump !== 0) line.classList.add("pump");
    else line.classList.remove("pump");
  }
  for (const n of data.nodes) {
    const els = nodeEls.get(n.id);
    if (!els) continue;
    const pBar = smoothNodeP.get(n.id);
    const pressureNorm = (pBar - pMin) / pRange;
    const clamped = Math.min(Math.max(pressureNorm, 0), 1);
    const r = 7 + 4 * clamped;
    els.circle.setAttribute("cx", n.x);
    els.circle.setAttribute("cy", n.y);
    els.circle.setAttribute("r", r);
    els.idLabel.setAttribute("x", n.x);
    els.idLabel.setAttribute("y", n.y + 3);
    const hue = 240 - 240 * clamped;
    els.pLabel.setAttribute("x", n.x);
    els.pLabel.setAttribute("y", n.y + 18);
    els.pLabel.setAttribute("fill", `hsl(${hue}, 90%, 60%)`);
    els.pLabel.textContent = pBar.toFixed(2) + " bar";
    els.zLabel.setAttribute("x", n.x);
    els.zLabel.setAttribute("y", n.y + 30);
    els.zLabel.textContent = Number(n.z).toFixed(2) + " m";
    els.qLabel.setAttribute("x", n.x);
    els.qLabel.setAttribute("y", n.y + 42);
    if (n.type === "demand") {
      const qn = (n.q_net !== undefined && isFinite(n.q_net)) ? Number(n.q_net) : NaN;
      els.qLabel.textContent = isFinite(qn) ? ("Qnet=" + qn.toExponential(2) + " m^3/s") : "";
    } else {
      els.qLabel.textContent = "";
    }
    const qnTip = (n.q_net !== undefined && isFinite(n.q_net)) ? Number(n.q_net).toExponential(3) : "N/A";
    els.titleEl.textContent =
      `Node ${n.id}\nPressure = ${pBar.toFixed(2)} bar (${Number(n.p).toExponential(2)} Pa)\nElevation ≈ ${Number(n.z).toFixed(2)} m\nQ_net(in) = ${qnTip} m^3/s`;
  }
  statusEl.textContent = "Nodes: " + data.nodes.length + " | Edges: " + data.edges.length;
}

async function fetchState() {
  try {
    const res = await fetch("/state", { cache: "no-store" });
    if (!res.ok) { statusEl.textContent = "Error fetching state: " + res.status; return; }
    const data = await res.json();
    updateConvergence(data?.convergence);
    syncInputsFromServer(data?.config);
    if (!data || !data.nodes || !data.edges || data.nodes.length === 0) {
      statusEl.textContent = "Solving... (no graph yet)";
      return;
    }
    const sig = `${data.nodes.length}-${data.edges.length}`;
    if (!built || sig !== signature) {
      signature = sig;
      buildSvg(data);
      updateSvg(data);
      lastVersion = data.version ?? lastVersion;
      return;
    }
    const v = data.version ?? -1;
    if (v !== lastVersion) {
      updateSvg(data);
      lastVersion = v;
    }
  } catch (err) {
    statusEl.textContent = "Error: " + err;
  }
}

setInterval(fetchState, 250);
fetchState();

function parseIntSafe(v) {
  const x = Number(v);
  if (!Number.isFinite(x)) return null;
  return Math.floor(x);
}

function validateNE(N, E) {
  if (N === null || E === null) return "N and E must be numbers";
  if (N < 5) return "N must be >= 5";
  if (E < N - 1) return "E must be >= N-1";
  return null;
}

let debounceTimer = null;

async function applyNE() {
  const N = parseIntSafe(NInput.value);
  const E = parseIntSafe(EInput.value);
  const err = validateNE(N, E);
  if (err) { cfgMsg.textContent = "❌ " + err; return; }
  cfgMsg.textContent = "Applying...";
  try {
    const res = await fetch("/config", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({N, E})
    });
    const out = await res.json().catch(() => ({}));
    if (!res.ok || !out.ok) {
      cfgMsg.textContent = "❌ " + (out.error || ("HTTP " + res.status));
      return;
    }
    cfgMsg.textContent = `✅ Set N=${N}, E=${E}`;
    if (out.version !== undefined && out.version !== null) lastCfgVersion = Number(out.version);
  } catch (e) {
    cfgMsg.textContent = "❌ " + e;
  }
}

applyBtn.addEventListener("click", applyNE);

function scheduleAutoApply() {
  if (debounceTimer) clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => applyNE(), 700);
  const nNow = parseIntSafe(NInput.value);
  if (nNow !== null) EInput.min = Math.max(0, nNow - 1);
}
NInput.addEventListener("input", scheduleAutoApply);
EInput.addEventListener("input", scheduleAutoApply);

(async function initConfig() {
  try {
    const res = await fetch("/config", { cache: "no-store" });
    const out = await res.json();
    if (out && out.N != null && out.E != null) {
      NInput.value = out.N;
      EInput.value = out.E;
      EInput.min = Math.max(0, Number(out.N) - 1);
      lastCfgVersion = (out.version !== undefined) ? Number(out.version) : lastCfgVersion;
      cfgMsg.textContent = `Server: N=${out.N}, E=${out.E}`;
    }
  } catch (e) {}
})();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")

def householder_solve_progress(f, x0, tol=1e-8, max_iter=50, max_ls=20, s_min=1e-6, progress_cb=None):
    x  = np.asarray(x0, dtype=float)
    fk = np.asarray(f(x),  dtype=float)
    H = None
    recompute_J = True
    norm0 = math.sqrt(fast_dot_product(fk, fk))
    if norm0 < 1e-30:
        norm0 = 1e-30
    def _progress(k, norm_f, status):
        if norm_f <= tol:
            prog = 1
        else:
            try:
                denom = math.log(norm0 / tol) if norm0 > tol else 1
                numer = math.log(norm_f / tol)
                prog = 1- (numer / denom) if denom != 0 else 0
            except Exception:
                prog = 0
        prog = max(0, min(1, prog))
        if progress_cb:
            progress_cb(k, float(norm_f), float(prog), status)
    _progress(0, float(norm0), "running")
    for k in range(max_iter):
        norm_f = math.sqrt(fast_dot_product(fk, fk))
        _progress(k, norm_f, "running")
        if norm_f <= tol:
            _progress(k, norm_f, "converged")
            return x, fk, True, k
        if recompute_J or H is None:
            J = _finite_diff_jacobian(f, x)
            if J.shape[0] != J.shape[1]:
                raise ValueError("Jacobian is not square. Manual inverse requires square J.")
            H = -inverse_matrix_gauss_jordan(J)
            recompute_J = False
        fk_norm2 = fast_dot_product(fk, fk)
        dx = fast_matvec(H, fk)
        s = 1
        step_accepted = False
        for _ in range(max_ls):
            x_trial = x + s * dx
            f_trial = np.asarray(f(x_trial), dtype=float)
            trial_norm2 = fast_dot_product(f_trial, f_trial)
            if trial_norm2 < fk_norm2:
                step_accepted = True
                break
            eta = trial_norm2 / fk_norm2 if fk_norm2 > 0 else 1
            s = (math.sqrt(1 + 6 * eta) - 1) / (3 * eta) if eta > 0 else 0.5
            if s < s_min:
                break
        if not step_accepted:
            recompute_J = True
            continue
        Y   = f_trial - fk
        HKY = fast_matvec(H, Y)
        denom = fast_dot_product(dx, HKY)
        if abs(denom) < 1e-14:
            x, fk = x_trial, f_trial
            recompute_J = True
            continue
        numerator_vec = HKY + s * dx
        row = fast_vecmat(dx, H)
        for i in range(len(numerator_vec)):
            ni = numerator_vec[i]
            for j in range(len(row)):
                H[i, j] -= (ni * row[j]) / denom
        x, fk = x_trial, f_trial
    _progress(max_iter, float(math.sqrt(fast_dot_product(fk, fk))), "max_iter")
    return x, fk, False, max_iter

def solve_hydraulic_householder_progress(N, E, p0, Q0, tol=1e-6, max_iter=50, progress_cb=None,
                                        pump_lambda=1.0, pump_scale=1.0):
    cache    = network_manager.generate_network(N, E)
    sources  = cache["sources"]
    demands  = cache["demands"]
    internal = cache["internal"]
    p0 = np.asarray(p0, dtype=float)
    Q0 = np.asarray(Q0, dtype=float)
    unknown_nodes = internal
    N_unknown = len(unknown_nodes)
    p_unknown_0 = p0[unknown_nodes]
    x0 = np.concatenate([p_unknown_0, Q0])
    def F(x):
        p_unknown = x[:N_unknown]
        Q         = x[N_unknown:]
        p_full = np.zeros(N)
        p_full[sources]        = cache["p_src"]
        p_full[demands]        = cache["p_dem"]
        p_full[unknown_nodes]  = p_unknown
        r_int, r_energy = hydraulic_residu(p_full, Q, N, E,pump_lambda=pump_lambda,pump_scale=pump_scale)
        scale_mass   = 1
        scale_energy = 1 / (RHO * G * 10)
        return np.concatenate([scale_mass * r_int, scale_energy * r_energy])
    x_star, F_star, ok, iters = householder_solve_progress(F, x0, tol=tol, max_iter=max_iter, progress_cb=progress_cb)
    p_unknown_sol = x_star[:N_unknown]
    Q_sol         = x_star[N_unknown:]
    p_sol = np.zeros(N)
    p_sol[sources]        = cache["p_src"]
    p_sol[demands]        = cache["p_dem"]
    p_sol[unknown_nodes]  = p_unknown_sol
    return p_sol, Q_sol, F_star, ok, iters

def simulation_loop():
    global latest_state
    cache = None;p0 = None;Q0 = None;pumps_initialized = False;cycle = 0;last_cfg_ver = -1
    while True:
        N, E, cfg_ver = _get_sim_config()
        if cfg_ver != last_cfg_ver:
            cache = network_manager.generate_network(N, E)
            build_layout(cache, width=1400, height=700)
            p0 = np.zeros(N)
            p0[cache["sources"]] = cache["p_src"]
            p0[cache["demands"]] = cache["p_dem"]
            internal_mask = np.ones(N, dtype=bool)
            internal_mask[cache["sources"]] = False
            internal_mask[cache["demands"]] = False
            p0[internal_mask] = 1.5e5
            Q0 = 0.01 * np.ones(E)
            pumps_initialized = False
            cycle = 0
            last_cfg_ver = cfg_ver
            with state_lock:
                latest_state["config"] = {"N": int(N), "E": int(E), "version": int(cfg_ver)}
            _set_convergence(status=f"rebuild N={N}, E={E}", progress=0.0, iter=0, max_iter=120, norm=float("nan"), tol=1e-4)
            _set_network_state({"nodes": [], "edges": []})
        try:
            if Enable_Random_Pumps and (not pumps_initialized or (Pump_reshuffle and cycle % Pump_reshuffle == 0)):
                cache["A"][:, 6] = 0
                def cb0(it, norm, prog, status):
                    _set_convergence(status=f"baseline(no pumps) {status} | N={N} E={E}",progress=0.10 * prog,iter=int(it),max_iter=120,norm=float(norm),tol=1e-4)
                p_base, Q_base, F_base, ok_base, it_base = solve_hydraulic_householder_progress(N, E, p0, Q0, tol=1e-4, max_iter=120, progress_cb=cb0,pump_lambda=1.0, pump_scale=1.0)
                p0 = p_base.copy()
                Q0 = Q_base.copy()
                apply_random_pumps_from_reference(cache, Q0,pump_fraction=Pump_Fraction,candidate_percentile=Pump_Candidate_Percentile,seed=cache["seed"] + cycle)
                pumps_initialized = True
                nsteps = max(1, len(Pump_ramp_Steps))
                for si, lam in enumerate(Pump_ramp_Steps):
                    def make_cb(step_idx, lam_val):
                        def cb(it, norm, prog, status):
                            overall = 0.1 + 0.9 * ((step_idx + prog) / nsteps)
                            _set_convergence(status=f"ramping λ={lam_val:.2f} {status} | N={N} E={E}",progress=float(overall),iter=int(it),max_iter=120,norm=float(norm),tol=1e-4)
                        return cb
                    p_sol, Q_sol, F_sol, ok, iters = solve_hydraulic_householder_progress(N, E, p0, Q0, tol=1e-4, max_iter=120, progress_cb=make_cb(si, lam),pump_lambda=float(lam),pump_scale=float(Pump_Scale))
                    p0 = p_sol.copy()
                    Q0 = Q_sol.copy()
                state_obj =network_to_state(cache, p0, Q0)
                _set_network_state(state_obj)
                _set_convergence(
                    status="converged(with pumps)" if ok else "not_converged(with pumps)",progress=1 if ok else latest_state.get("convergence", {}).get("progress", 0),iter=int(iters),max_iter=120,norm=float(math.sqrt(fast_dot_product(F_sol, F_sol))),tol=1e-4)
            else:
                def cb(it, norm, prog, status):
                    _set_convergence(status=f"running(with pumps) {status} | N={N} E={E}",progress=float(prog),iter=int(it),max_iter=120,norm=float(norm),tol=1e-4)
                p_sol, Q_sol, F_sol, ok, iters = solve_hydraulic_householder_progress(N, E, p0, Q0, tol=1e-4, max_iter=120, progress_cb=cb,pump_lambda=1, pump_scale=float(Pump_Scale))
                state_obj = network_to_state(cache, p_sol, Q_sol)
                _set_network_state(state_obj)
                _set_convergence(status=("converged" if ok else "not_converged"),progress=(1 if ok else latest_state.get("convergence", {}).get("progress", 0)),iter=int(iters),max_iter=120,norm=float(math.sqrt(fast_dot_product(F_sol, F_sol))),tol=1e-4)
                p0 = p_sol.copy()
                Q0 = Q_sol.copy()
        except Exception as e:
            _set_convergence(status="error", progress=0.0)
            with state_lock:
                latest_state["error"] = str(e)
        cycle += 1
        time.sleep(0.8)

if __name__ == "__main__":
    sim_thread = threading.Thread(target=simulation_loop, daemon=True)
    sim_thread.start()
    print("Starting Flask server on http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False)
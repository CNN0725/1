# benders_cplex_only.py
from docplex.mp.model import Model
import random
import math
import cplex
import os
import math
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
import matplotlib

matplotlib.use('Agg')  # 强制使用非交互式后端
import matplotlib.pyplot as plt

try:
    import networkx as nx
except Exception as _e:
    nx = None  # will error at call time if missing


# print("CPLEX version:", cplex.Cplex().get_version())
# print("ILOG_LICENSE_FILE:", os.environ.get("ILOG_LICENSE_FILE"))
# print("CPLEX_STUDIO_KEY:", os.environ.get("CPLEX_STUDIO_KEY"))

# ----------------------------
# Data generation
# ----------------------------
def generate_random_data(N: int, T: int, seed: int = 42):
    random.seed(seed)
    A = [(i, j) for i in range(N) for j in range(N) if i != j]  # arcs
    D = [(i, j) for i in range(N) for j in range(N) if i != j]  # OD pairs
    W = {(t, i, j): random.randint(1, 9) for t in range(T) for (i, j) in D}
    C = {(i, j): 1 for (i, j) in A}  # random.uniform(1.0, 10.0)
    Q = {(i, j): random.uniform(10.0, 50.0) for (i, j) in A}
    return A, D, W, C, Q


# ----------------------------
# Master problem (CPLEX only)
# ----------------------------
class Master:
    def __init__(self, N, T, D, cplex_params=None):
        self.N, self.T, self.D = N, T, D
        # In Master.__init__
        self.ub_cap = None

        self.log_output = True

        self.m = Model(name="master_benders", log_output=self.log_output)
        # variables: P[t,i,j] in [0,1], eta >= 0
        self.P = {(t, i, j): self.m.continuous_var(lb=0, ub=1, name=f"P_{t}_{i}_{j}")
                  for t in range(T) for i in range(N) for j in range(N)}
        self.eta = self.m.continuous_var(lb=0, name="eta")
        self.cuts = []  # store DOcplex constraint refs (optional)

        # bistochastic constraints per t
        for t in range(T):
            for i in range(N):
                self.m.add_constraint(self.m.sum(self.P[(t, i, j)] for j in range(N)) == 1,
                                      ctname=f"row_{t}_{i}")
            for j in range(N):
                self.m.add_constraint(self.m.sum(self.P[(t, i, j)] for i in range(N)) == 1,
                                      ctname=f"col_{t}_{j}")
            # NEW: no self-routing p_{ii}^t = 0
            for i in range(N):
                self.m.add_constraint(self.P[(t, i, i)] == 0, ctname=f"noself_{t}_{i}")
        # objective: minimize eta
        # (optional) tiny regularizer to stabilize P selection
        # eps = 1e-6
        # self.m.minimize(self.eta + eps * self.m.sum(self.P.values()))
        self.m.minimize(self.eta)

        # optional parameters
        self._apply_params(cplex_params)

    def set_eta_cap(self, ub):
        # create or update a single cap: eta <= ub
        if ub is None or math.isinf(ub):
            # remove if present
            if self.ub_cap is not None:
                try:
                    self.m.remove_constraint(self.ub_cap)
                except Exception:
                    pass
                self.ub_cap = None
            return
        if self.ub_cap is None:
            self.ub_cap = self.m.add_constraint(self.eta <= float(ub), ctname="eta_cap")
        else:
            # DOCplex: easiest is to remove & recreate (constraints are immutable)
            try:
                self.m.remove_constraint(self.ub_cap)
            except Exception:
                pass
            self.ub_cap = self.m.add_constraint(self.eta <= float(ub), ctname="eta_cap")

    # --- add this helper to Master (optional) ---
    def reset_cuts(self):
        """Remove all previously added Benders cuts from the MP."""
        for ct in self.cuts:
            try:
                self.m.remove_constraint(ct)
            except Exception:
                pass
        self.cuts = []

    def _apply_params(self, params):
        if not params:
            return
        for dotted, value in params.items():
            try:
                p = self.m.parameters
                for part in dotted.split("."):
                    p = getattr(p, part)
                p.set(value)
            except Exception as e:
                print(f"Warning: could not set CPLEX param {dotted} -> {value}: {e}")

    def add_benders_cut(self, theta, alpha):
        # eta >= theta + sum_{t,i,j} alpha[t,i,j] * P[t,i,j]
        # -> eta - sum(alpha * P) >= theta
        expr = self.eta
        for (t, i, j), coeff in alpha.items():
            expr -= coeff * self.P[(t, i, j)]
        ct = self.m.add_constraint(expr >= theta, ctname=f"bcut_{len(self.cuts) + 1}")
        self.cuts.append(ct)

    def solve(self, timelimit=None, export_lp_path=None):
        if timelimit is not None:
            self.m.context.cplex_parameters.timelimit = float(timelimit)
        sol = self.m.solve(log_output=self.log_output)
        if export_lp_path:
            self.m.export_as_lp(export_lp_path)
        if not sol:
            raise RuntimeError("Master problem infeasible or no solution.")
        P_val = {}
        for t in range(self.T):
            mat = [[sol.get_value(self.P[(t, i, j)]) for j in range(self.N)]
                   for i in range(self.N)]
            P_val[t] = mat
        return P_val, sol.get_value(self.eta)

    def set_prox(self, Pbar, weight):
        """Set a quadratic proximal term: eta + weight * ||P - Pbar||_F^2."""
        # base objective is eta
        obj = self.eta
        if Pbar is not None and weight is not None and weight > 0:
            quad = 0
            for t in range(self.T):
                for i in range(self.N):
                    for j in range(self.N):
                        quad += (self.P[(t, i, j)] - float(Pbar[t][i][j])) ** 2
            obj = obj + weight * quad
        self.m.set_objective("min", obj)

    def clear_prox(self):
        """Back to plain eta objective (no proximal term)."""
        self.m.set_objective("min", self.eta)




# ----------------------------
# Subproblem with static/dynamic split
# ----------------------------
# class Subproblem:
#     def __init__(self, N, T, A, D, W, C, Q, lambda_cost=1.0, cplex_params=None):
#         self.N, self.T = N, T
#         self.A, self.D, self.W, self.C, self.Q = A, D, W, C, Q
#         self.lambda_cost = lambda_cost
#         self.cplex_params = cplex_params

#         self.m: Model = None
#         self.xt = {}
#         self.ft = {}
#         self.q  = {}
#         self.phi = None

#         # constraints by group
#         self.pi = {}  # dynamic: f_tkl == sum_{ij} W_tij * P_tij * x_tijkl
#         self.mu = {}  # static: flow balance
#         self.gamma = {}  # static: capacity accumulation
#         self.rho = {}  # static: f_tkl <= phi

#         self._built = False

#     def _apply_params(self):
#         if not self.cplex_params:
#             return
#         for dotted, value in self.cplex_params.items():
#             try:
#                 p = self.m.parameters
#                 for part in dotted.split("."):
#                     p = getattr(p, part)
#                 p.set(value)
#             except Exception as e:
#                 print(f"Warning: could not set CPLEX param {dotted} -> {value}: {e}")

#     def build_static(self):
#         """Build variables and static constraints (mu,gamma,rho). Create placeholder pi."""
#         self.m = Model(name="sp", log_output=False)
#         self._apply_params()

#         self.xt, self.ft, self.q = {}, {}, {}
#         self.phi = self.m.continuous_var(lb=0, name="phi")

#         # variables
#         for t in range(self.T):
#             for (k, l) in self.A:
#                 self.ft[(t, k, l)] = self.m.continuous_var(lb=0, name=f"f_{t}_{k}_{l}")
#                 self.q[(t, k, l)]  = self.m.continuous_var(lb=0, name=f"q_{t}_{k}_{l}")
#             for (i, j) in self.D:
#                 for (k, l) in self.A:
#                     self.xt[(t, i, j, k, l)] = self.m.continuous_var(lb=0, name=f"x_{t}_{i}_{j}_{k}_{l}")

#         # mu: flow conservation (static)
#         self.mu.clear()
#         for t in range(self.T):
#             for (i, j) in self.D:
#                 for n in range(self.N):
#                     inflow = self.m.sum(self.xt[(t, i, j, u, n)] for (u, v) in self.A if v == n)
#                     outflow = self.m.sum(self.xt[(t, i, j, n, v)] for (u, v) in self.A if u == n)
#                     rhs = 1 if n == i else (-1 if n == j else 0)
#                     ct = self.m.add_constraint(outflow - inflow == rhs, ctname=f"mu_{t}_{i}_{j}_{n}")
#                     self.mu[(t, i, j, n)] = ct

#         # gamma: capacity accumulation (static)
#         self.gamma.clear()
#         for t in range(self.T):
#             for (k, l) in self.A:
#                 ct = self.m.add_constraint(
#                     self.ft[(t, k, l)] <= self.Q[(k, l)] +
#                     self.m.sum(self.q[(tau, k, l)] for tau in range(t+1)),
#                     ctname=f"gamma_{t}_{k}_{l}"
#                 )
#                 self.gamma[(t, k, l)] = ct

#         # rho: congestion (static)
#         self.rho.clear()
#         for t in range(self.T):
#             for (k, l) in self.A:
#                 ct = self.m.add_constraint(self.ft[(t, k, l)] <= self.phi, ctname=f"rho_{t}_{k}_{l}")
#                 self.rho[(t, k, l)] = ct

#         # pi: placeholder equality; coefficients set later per-iteration
#         self.pi.clear()
#         for t in range(self.T):
#             for (k, l) in self.A:
#                 ct = self.m.add_constraint(self.ft[(t, k, l)] == 0, ctname=f"pi_{t}_{k}_{l}")
#                 self.pi[(t, k, l)] = ct

#         # objective shell: λ*phi + Σ q (you can scale q with a cost if needed)
#         obj = self.lambda_cost * self.phi
#         for t in range(self.T):
#             for (k, l) in self.A:
#                 obj += 1.0 * self.q[(t, k, l)]  # change 1.0 to cap_cost[(k,l)] if you have one
#         self.m.minimize(obj)

#         self._built = True

#     def update_dynamic(self, P):
#         """Update pi (link-load) and objective x-coeffs with the current P."""
#         if not self._built:
#             raise RuntimeError("Call build_static() before update_dynamic().")

#         # Update pi coefficients: ft - Σ (W_tij * P_tij) x_{tijkl} == 0
#         for t in range(self.T):
#             for (k, l) in self.A:
#         #         ct = self.pi[(t, k, l)]
#         #         # ft coef = +1
#         #         self.m.set_linear_coef(ct, self.ft[(t, k, l)], 1.0)
#         #         # x coefs = -(W * P)
#         #         for (i, j) in self.D:
#         #             xvar = self.xt[(t, i, j, k, l)]
#         #             coef = - self.W[(t, i, j)] * P[t][i][j]
#         #             self.m.set_linear_coef(ct, xvar, coef)

#                 # Remove old constraint and add new one with updated coefs
#                 self.m.remove_constraint(self.pi[(t, k, l)])
#                 expr = self.ft[(t, k, l)] - self.m.sum(
#                     self.W[(t, i, j)] * P[t][i][j] * self.xt[(t, i, j, k, l)]
#                     for (i, j) in self.D
#                 )
#                 # for (i, j) in self.D:
#                 #     print(self.W[(t, i, j)] , "  ",  P[t][i][j], " ==> ", self.W[(t, i, j)] * P[t][i][j] , "\n")
#                 # Print symbolic form
#                 #print(f"Constraint pi_{t}_{k}_{l}: {expr} == 0")
#                 self.pi[(t, k, l)] = self.m.add_constraint(expr == 0, ctname=f"pi_{t}_{k}_{l}")


#         # # Update objective coefficients of x: C_kl * W_tij * P_tij
#         # obj_expr = self.m.get_objective_expr()
#         # for t in range(self.T):
#         #     for (i, j) in self.D:
#         #         wp = self.W[(t, i, j)] * P[t][i][j]
#         #         for (k, l) in self.A:
#         #             xvar = self.xt[(t, i, j, k, l)]
#         #             coef = self.C[(k, l)] * wp
#         #             self.m.set_linear_coef(obj_expr, xvar, coef)
#         # self.m.set_objective("min", obj_expr)

#         # --- Rebuild the objective with current P ---
#         obj = self.lambda_cost * self.phi
#         # capacity expansion term (replace 1.0 by cap_cost[(k,l)] if you have it)
#         obj += self.m.sum(self.q[(t, k, l)] for t in range(self.T) for (k, l) in self.A)
#         # travel cost term that depends on P
#         obj += self.m.sum(
#             self.C[(k, l)] * self.W[(t, i, j)] * P[t][i][j] * self.xt[(t, i, j, k, l)]
#             for t in range(self.T) for (i, j) in self.D for (k, l) in self.A
#         )
#         self.m.set_objective('min', obj)


#     def solve(self, P, timelimit=None, export_lp_path=None):
#         if not self._built:
#             self.build_static()
#         self.update_dynamic(P)
#         sol = self.m.solve(log_output=False)


#         if timelimit is not None:
#             self.m.context.cplex_parameters.timelimit = float(timelimit)

#         sol = self.m.solve(log_output=False)
#         if export_lp_path:
#             self.m.export_as_lp(export_lp_path)
#         if not sol:
#             raise RuntimeError("Subproblem infeasible or no solution.")

#         z = sol.get_objective_value()

#         # Get duals for dynamic constraints
#         pi_vals = self.m.dual_values(list(self.pi.values()))  # duals for link load constraints
#         pi = {key: d for key, d in zip(self.pi.keys(), pi_vals)}

#         sigma_vals = self.m.dual_values(list(self.rho.values()))  # duals for congestion constraints
#         sigma = {key: d for key, d in zip(self.rho.keys(), sigma_vals)}

#         # Static duals (for diagnostics)
#         mu_vals = self.m.dual_values(list(self.mu.values()))
#         mu = {key: d for key, d in zip(self.mu.keys(), mu_vals)}

#         gamma_vals = self.m.dual_values(list(self.gamma.values()))
#         gamma = {key: d for key, d in zip(self.gamma.keys(), gamma_vals)}

#         # primal values
#         xvals = {key: sol.get_value(var) for key, var in self.xt.items()}
#         qvals = {key: sol.get_value(var) for key, var in self.q.items()}

#         return z, pi, sigma, mu, gamma, xvals, qvals

from docplex.mp.model import Model


class Subproblem:
    def __init__(self, N, T, A, D, W, C, Q, lambda_cost=1.0, cplex_params=None):
        """
        N, T, A, D as before.
        W[(t,i,j)] = w_{ij}^t
        C[(i,j)]       = c_{ij}   <-- note: pair cost (not arc cost)
        Q[(k,l)]         = Q_{kl}
        """
        self.N, self.T = N, T
        self.A, self.D = A, D
        self.Wd, self.C, self.Q = W, C, Q
        self.lambda_cost = lambda_cost
        self.cplex_params = cplex_params

        self.m = None
        self.xt, self.ft, self.q = {}, {}, {}
        self.phi, self.Wvar = None, None

        # constraint groups
        self.pi, self.mu, self.gamma, self.rho, self.chi, self.omega = {}, {}, {}, {}, {}, {}
        self._built = False

    # ------- same _apply_params() as you have ------- #
    def _apply_params(self):
        """Apply CPLEX parameters from a dotted dict, e.g.
        {'timelimit': 60, 'mip.tolerances.mipgap': 1e-4}."""
        if not self.cplex_params:
            return
        try:
            p = self.m.parameters  # docplex handle to CPLEX params
            for dotted, value in self.cplex_params.items():
                node = p
                for part in dotted.split('.'):
                    node = getattr(node, part)
                node.set(value)
        except Exception as e:
            print(f"Warning: could not set CPLEX param {dotted} -> {value}: {e}")

    def build_static(self):
        self.m = Model(name="sp", log_output=True)
        self._apply_params()

        # vars
        self.phi = self.m.continuous_var(lb=0, name="phi")
        self.Wvar = self.m.continuous_var(lb=0, name="W")  # >=0 is fine here

        for t in range(self.T):
            for (k, l) in self.A:
                self.ft[(t, k, l)] = self.m.continuous_var(lb=0, name=f"f_{t}_{k}_{l}")
                self.q[(t, k, l)] = self.m.continuous_var(lb=0, name=f"q_{t}_{k}_{l}")
            for (i, j) in self.D:
                for (k, l) in self.A:
                    self.xt[(t, i, j, k, l)] = self.m.continuous_var(lb=0, name=f"x_{t}_{i}_{j}_{k}_{l}")

        # mu: flow conservation
        for t in range(self.T):
            for (i, j) in self.D:
                for n in range(self.N):
                    inflow = self.m.sum(self.xt[(t, i, j, u, n)] for (u, v) in self.A if v == n)
                    outflow = self.m.sum(self.xt[(t, i, j, n, v)] for (u, v) in self.A if u == n)
                    rhs = 1 if n == i else (-1 if n == j else 0)
                    self.mu[(t, i, j, n)] = self.m.add_constraint(outflow - inflow == rhs,
                                                                  ctname=f"mu_{t}_{i}_{j}_{n}")

        # gamma: f_{kl}^t - sum_{0..t} q_{kl}^{t'} <= Q_{kl}
        for t in range(self.T):
            for (k, l) in self.A:
                self.gamma[(t, k, l)] = self.m.add_constraint(
                    self.ft[(t, k, l)] - self.m.sum(self.q[(tau, k, l)] for tau in range(t + 1)) <= self.Q[(k, l)],
                    ctname=f"gamma_{t}_{k}_{l}"
                )

        # rho: f_{kl}^t <= phi
        for t in range(self.T):
            for (k, l) in self.A:
                self.rho[(t, k, l)] = self.m.add_constraint(self.ft[(t, k, l)] <= self.phi,
                                                            ctname=f"rho_{t}_{k}_{l}")

        # chi: x <= 1
        for t in range(self.T):
            for (i, j) in self.D:
                for (k, l) in self.A:
                    self.chi[(t, i, j, k, l)] = self.m.add_constraint(
                        self.xt[(t, i, j, k, l)] <= 1, ctname=f"chi_{t}_{i}_{j}_{k}_{l}"
                    )

        # pi (link-load) & omega (W definition) placeholders; updated each iteration
        for t in range(self.T):
            for (k, l) in self.A:
                self.pi[(t, k, l)] = self.m.add_constraint(self.ft[(t, k, l)] == 0, ctname=f"pi_{t}_{k}_{l}")
        self.omega = self.m.add_constraint(self.Wvar == 0, ctname="omega")

        # objective: λ*phi + W + Σ q
        obj = self.lambda_cost * self.phi + self.Wvar + \
              self.m.sum(self.q[(t, k, l)] for t in range(self.T) for (k, l) in self.A)
        self.m.minimize(obj)
        self._built = True

    def update_dynamic(self, P):
        """Plug current P into pi and omega."""
        if not self._built:
            raise RuntimeError("Call build_static() first.")

        # pi: f_{kl}^t = sum_{ij} w_{ij}^t p_{ij}^t x_{ijkl}^t
        for t in range(self.T):
            for (k, l) in self.A:
                self.m.remove_constraint(self.pi[(t, k, l)])
                expr = self.ft[(t, k, l)] - self.m.sum(
                    self.Wd[(t, i, j)] * P[t][i][j] * self.xt[(t, i, j, k, l)]
                    for (i, j) in self.D
                )
                self.pi[(t, k, l)] = self.m.add_constraint(expr == 0, ctname=f"pi_{t}_{k}_{l}")

        # omega: W = sum_{t,kl,ij} c_{ij} w_{ij}^t p_{ij}^t x_{ijkl}^t
        self.m.remove_constraint(self.omega)
        w_expr = self.m.sum(
            self.C[(i, j)] * self.Wd[(t, i, j)] * P[t][i][j] * self.xt[(t, i, j, k, l)]
            for t in range(self.T) for (i, j) in self.D for (k, l) in self.A
        )
        self.omega = self.m.add_constraint(self.Wvar - w_expr == 0, ctname="omega")

    def solve(self, P, timelimit=None, export_lp_path=None):
        if not self._built:
            self.build_static()
        self.update_dynamic(P)

        if timelimit is not None:
            self.m.context.cplex_parameters.timelimit = float(timelimit)
        if export_lp_path:
            self.m.export_as_lp(export_lp_path)

        sol = self.m.solve(log_output=True)
        if not sol:
            raise RuntimeError("Subproblem infeasible or no solution.")

        z = sol.get_objective_value()
        pi_vals = self.m.dual_values(list(self.pi.values()))  # duals for π*
        pi = {k: d for k, d in zip(self.pi.keys(), pi_vals)}
        mu_vals = self.m.dual_values(list(self.mu.values()))
        mu = {k: d for k, d in zip(self.mu.keys(), mu_vals)}
        gamma_vals = self.m.dual_values(list(self.gamma.values()))
        gamma = {k: d for k, d in zip(self.gamma.keys(), gamma_vals)}
        xvals = {k: sol.get_value(v) for k, v in self.xt.items()}
        phi_val = sol.get_value(self.phi)
        W_val = sol.get_value(self.Wvar)
        return z, phi_val, W_val, pi, mu, gamma, xvals


# ----------------------------
# Benders loop
# ----------------------------
class Benders:
    def __init__(self, N, T, A, D, W, C, Q, lambda_cost=1.0,
                 master_params=None, sub_params=None, verbose=True,
                 strategy="standard",  # "standard" | "magnanti_wong" | "papadakos"
                 mw_weight=1e-3,  # proximal weight (MW)
                 core_alpha=0.2,  # update rate for Pbar
                 papadakos_lambda=0.5  # in-out convex weight
                 ):

        self.N, self.T = N, T
        self.A, self.D = A, D
        self.W = W  # W[(t,i,j)] = w_ij^t
        self.C = C  # Cij[(i,j)] = c_ij     <-- NOTE: pair cost!
        self.Q = Q
        self.verbose = verbose

        # uniform doubly-stochastic core point
        self.Pbar = {t: [[1.0 / self.N for _ in range(self.N)] for _ in range(self.N)]
                     for t in range(self.T)}

        self.strategy = strategy
        self.mw_weight = mw_weight
        self.core_alpha = core_alpha
        self.papadakos_lambda = papadakos_lambda

        self.master = Master(N, T, D, cplex_params=master_params)

        # Subproblem now expects (W, C, Q)
        self.sub = Subproblem(N, T, A, D, W, C, Q,
                              lambda_cost=lambda_cost,
                              cplex_params=sub_params)

        self.LB = -math.inf
        self.UB = math.inf
        self.lower_bounds, self.upper_bounds = [], []
        self.last_P = None
        self.last_xvals = None
        # 新增：用于存储分析结果的属性
        self.final_flow_stats = None
        self.final_P = None
        self.final_xvals = None

    # ---------- LOGGING & CHECKS ----------
    def _log_and_check_cut(self, it, z_sp, theta0, alpha, alpha_dot_P, P_vals, mu=None, gamma=None):
        """
        Verbose diagnostics: prints progress, tightness of the cut at current P,
        intercept cross-check via dual RHS, and dual sanity checks.
        """
        if not self.verbose:
            return

        # Progress
        gap = (abs(self.UB - self.LB)
               if math.isfinite(self.UB) and math.isfinite(self.LB) else math.inf)
        self.lower_bounds.append(self.LB)
        self.upper_bounds.append(self.UB)

        cut_lhs_at_P = theta0 + alpha_dot_P  # must equal z_sp (up to tol)
        resid = cut_lhs_at_P - z_sp

        print(f"Iter {it:02d} | LB={self.LB:.6g}  UB={self.UB:.6g}  Gap={gap:.3e}")
        print(f"[cut] theta0={theta0:.6f}  alpha·P={alpha_dot_P:.6f}  "
              f"z_sp={z_sp:.6f}  lhsAtP={cut_lhs_at_P:.6f}  resid={resid:.2e}")

        # Tightness check
        tol_tight = 1e-6
        if abs(resid) > tol_tight:
            print(f"[WARN] Cut not tight at current P (|resid|={abs(resid):.2e} > {tol_tight:.1e}). "
                  "Check sign of (c - pi) and W-equality orientation.")

        # Optional: intercept cross-check via dual RHS (where mu shows up)
        try:
            theta0_dual = 0.0
            if isinstance(gamma, dict) and gamma:
                # sum_t sum_(k,l) Q_kl * gamma_kl^t
                for (t, k, l), g in gamma.items():
                    theta0_dual += self.Q[(k, l)] * float(g)
            if isinstance(mu, dict) and mu:
                # sum_t sum_(i,j) (mu_{ij,i}^t - mu_{ij,j}^t)
                for t in range(self.T):
                    for (i, j) in self.D:
                        theta0_dual += float(mu.get((t, i, j, i), 0.0)) - float(mu.get((t, i, j, j), 0.0))
            # include χ duals if you modeled x <= 1
            if hasattr(self.sub, "chi") and self.sub.chi:
                try:
                    chi_duals = self.sub.m.dual_values(list(self.sub.chi.values()))
                    theta0_dual += sum(float(v) for v in chi_duals)
                except Exception:
                    pass

            diff = theta0 - theta0_dual
            tol_intercept = 1e-5
            print(f"[check] intercept(value) - intercept(dual) = {diff:.2e}")
            if abs(diff) > tol_intercept:
                print("[WARN] Intercept mismatch exceeds tolerance. "
                      "Likely sign/definition mismatch in π or W equality.")
        except Exception as e:
            print(f"[check] dual-intercept not computed ({e}).")

        # Sanity: gamma >= 0
        if isinstance(gamma, dict) and gamma:
            min_gamma = min(float(v) for v in gamma.values())
            if min_gamma < -1e-8:
                print(f"[WARN] Some capacity duals gamma are negative: min={min_gamma:.2e}")

        # Sanity: omega dual ≈ ±1 (if explicit W equality exists)
        if hasattr(self.sub, "omega") and self.sub.omega is not None:
            try:
                omega_val = float(self.sub.m.dual_values([self.sub.omega])[0])
                print(f"[check] omega dual ≈ {omega_val:.6f} "
                      "(expected +1 if constraint is sum(...) - W = 0; -1 otherwise)")
            except Exception:
                pass

        # Stats on alpha magnitudes
        max_alpha = max((abs(v) for v in alpha.values()), default=0.0)
        print(f"[stats] max|alpha|={max_alpha:.3e}   |alpha| terms={len(alpha)}")

    def iterate(self, max_iter=20, tol=1e-4,
                master_timelimit=None, sub_timelimit=None,
                export_each_lp=False):
        converged = False

        for it in range(1, max_iter + 1):

            # Prox-stabilization (Magnanti–Wong)
            if self.strategy == "magnanti_wong":
                self.master.set_prox(self.Pbar, self.mw_weight)
            else:
                self.master.clear_prox()

            # ---------- Master ----------
            P_vals, eta = self.master.solve(
                timelimit=master_timelimit,
                export_lp_path=(f"mp_{it}.lp" if export_each_lp else None)
            )
            self.LB = max(self.LB, eta)

            # ---------- Subproblem ----------
            z_sp, phi_val, W_val, pi, mu, gamma, xvals = self.sub.solve(
                P_vals,
                timelimit=sub_timelimit,
                export_lp_path=(f"sp_{it}.lp" if export_each_lp else None)
            )
            self.UB = min(self.UB, z_sp)

            # ---------- Build Benders cut coefficients ----------
            # θ_ij^t = w_ij^t * Σ_{kl} x̂_{ijkl}^t ( c_ij - π̂_{kl}^t )
            alpha = {}
            for t in range(self.T):
                for (i, j) in self.D:
                    s = 0.0
                    for (k, l) in self.A:
                        x_star = xvals.get((t, i, j, k, l), 0.0) or 0.0
                        s += x_star * (self.C[(i, j)] - pi[(t, k, l)])
                    alpha[(t, i, j)] = self.W[(t, i, j)] * s

            # θ极速赛车开奖直播官网0 = v(P̄) - Σ θ_ij^t * P̄_ij^t
            alpha_dot_P = sum(alpha[(t, i, j)] * P_vals[t][i][j]
                              for t in range(self.T) for (i, j) in self.D)
            theta0 = z_sp - alpha_dot_P

            if self.verbose:
                gap = (abs(self.UB - self.LB)
                       if math.isfinite(self.UB) and math.isfinite(self.LB) else math.inf)
                self.lower_bounds.append(self.LB)
                self.upper_bounds.append(self.UB)

                # Basic cut pieces
                cut_lhs_at_P = theta0 + alpha_dot_P  # value of our cut at current P
                tight_resid = cut_lhs_at_P - z_sp  # should be ~ 0

                print(f"Iter {it:02d} | LB={self.LB:.6g}  UB={self.UB:.6g}  Gap={gap:.3e}")
                print(f"[cut] theta0={theta0:.6f}  alpha·P={alpha_dot_P:.6f}  z_sp={z_sp:.6f}  "
                      f"lhsAtP={cut_lhs_at_P:.6f}  resid={tight_resid:.2e}")

                # Warn if the cut is not tight at the point it was generated
                tol_tight = 1e-6
                if abs(tight_resid) > tol_tight:
                    print(f"[WARN] Cut not tight at current P (|resid|={abs(tight_resid):.2e} > {tol_tight:.1e}). "
                          "Check (c - pi) sign or W-equality orientation.")

            self._log_and_check_cut(it, z_sp, theta0, alpha, alpha_dot_P, P_vals, mu=None, gamma=None)

            # add cut:  eta >= theta0 + Σ alpha_{tij} p_{ij}^极速赛车开奖直播官网t
            self.master.add_benders_cut(theta0, alpha)

            # ---------- Papadakos in–out (optional) ----------
            if self.strategy == "papadakos":
                lam = self.papadakos_lambda
                Phat = {t: [[(1.0 - lam) * self.Pbar[t][i][j] + lam * P_vals[t][i][j]
                             for j in range(self.N)] for i in range(self.N)] for t in range(self.T)}

                z2, phi2, W2, pi2, mmu, gamma2, x2 = self.sub.solve(
                    Phat,
                    timelimit=sub_timelimit,
                    export_lp_path=(f"sp_inout_{it}.lp" if export_each_lp else None)
                )

                alpha2 = {}
                for t in range(self.T):
                    for (i, j) in self.D:
                        s2 = 0.0
                        for (k, l) in self.A:
                            s2 += (x2.get((t, i, j, k, l), 0.0) or 0.0) * (self.Cij[(i, j)] - pi2[(t, k, l)])
                        alpha2[(t, i, j)] = self.W[(t, i, j)] * s2

                theta02 = z2 - sum(alpha2[(t, i, j)] * Phat[t][i][j]
                                   for t in range(self.T) for (i, j) in self.D)
                self.master.add_benders_cut(theta02, alpha2)
                self.UB = min(self.UB, z2)

            # ---------- Core point update ----------
            beta = self.core_alpha
            for t in range(self.T):
                for i in range(self.N):
                    for j in range(self.N):
                        self.Pbar[t][i][j] = (1.0 - beta) * self.Pbar[t][i][j] + beta * P_vals[t][i][j]

            # -------------------
            # remember latest (P, x) so we can plot after convergence
            self.last_P = P_vals
            self.last_xvals = xvals

            # ---------- Convergence ----------
            gap = (abs(self.UB - self.LB)
                   if math.isfinite(self.UB) and math.isfinite(self.LB) else math.inf)
            if gap < tol:
                if self.verbose:
                    print(f"Converged at iter {it} with gap {gap:.3e}")
                converged = True
                break

        # 在循环结束后
        if self.verbose:
            print("\n" + "=" * 50)
            print("最终流量分布分析")
            print("=" * 50)

            # 确保目录存在
            import os
            os.makedirs("results", exist_ok=True)

            # 分析非零流量
            flow_stats = self.analyze_flow_distribution(P_vals, xvals)
            if flow_stats:
                self.print_flow_analysis(flow_stats)

            # 正确的策略比较
            comparison = self.compare_without_p_strategy(P_vals, xvals)
            if comparison:
                self.print_comparison_analysis(comparison)
                self.plot_comparison_chart(comparison, "comparison_chart.png")  # 当前目录

            # 其他图表也保存到当前目录
            self.plot_convergence("convergence_plot.png")
            self.plot_flow_distribution("flow_histogram.png")

        return self.LB, self.UB, converged

    def _ensure_nx(self):
        if nx is None:
            raise RuntimeError("networkx is required for plotting (pip install networkx).")

    def _build_graph(self):
        self._ensure_nx()
        G = nx.DiGraph()
        G.add_edges_from(self.A)
        for u, v in self.A:
            G.add_node(u);
            G.add_node(v)
        return G

    def _default_layout(self, G, seed: int = 42):
        self._ensure_nx()
        return nx.spring_layout(G, seed=seed)

    def _grid_dims(self, T: int, max_cols: int = 4):
        cols = min(T, max_cols)
        rows = math.ceil(T / cols)
        return rows, cols

    def compute_edge_flows_per_period(self,
                                      P: Dict[int, List[List[float]]],
                                      X: Dict[Tuple[int, int, int, int, int], float],
                                      ) -> Dict[Tuple[int, int, int], float]:
        """
        Member version.
        Returns F[(t,k,l)] = sum_{(i,j) in D} w_ij^t * p_ij^t * x_{ijkl}^t.
        Uses self.A, self.D, self.T, self.W.
        """
        F = {}
        for t in range(self.T):
            for (k, l) in self.A:
                acc = 0.0
                for (i, j) in self.D:
                    w = self.W[(t, i, j)]
                    p = P[t][i][j]
                    x = X.get((t, i, j, k, l), 0.0) or 0.0
                    acc += w * p * x
                F[(t, k, l)] = acc
        return F

    def plot_flows_grid(self,
                        P=None, X=None, pos=None,
                        title_prefix="Flows", max_cols=4,
                        annotate_max=False, layout_seed=42,
                        ):
        if P is None:  P = self.last_P
        if X is None:  X = self.last_xvals
        if P is None or X is None:
            raise ValueError("plot_flows_grid: P/X not provided and no last solution stored.")

        G = self._build_graph()
        if pos is None:
            pos = self._default_layout(G, seed=layout_seed)

        F = self.compute_edge_flows_per_period(P, X)

        all_vals = list(F.values())
        vmin = min(all_vals) if all_vals else 0.0
        vmax = max(all_vals) if all_vals else 1.0
        if vmax <= vmin:
            vmax = vmin + 1e-9

        rows, cols = self._grid_dims(self.T, max_cols=max_cols)

        # >>> THE IMPORTANT PART: always 2-D array, then flatten
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
        axes = axes.ravel()  # 1-D array of Axes objects

        edges = list(G.edges())
        for t in range(self.T):
            ax = axes[t]  # <-- now a single Axes, not ndarray
            ax.set_title(f"{title_prefix} — period t={t}")
            ax.axis("off")

            flows_t = [F.get((t, u, v), 0.0) for (u, v) in edges]
            m = max(flows_t) if flows_t else 0.0
            widths = [1.0 + 4.0 * (f / m) if m > 0 else 1.0 for f in flows_t]

            nx.draw_networkx_nodes(G, pos, ax=ax)
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=9)
            ec = nx.draw_networkx_edges(
                G, pos, ax=ax, arrows=True,
                edge_color=flows_t, edge_cmap=plt.cm.viridis,
                edge_vmin=vmin, edge_vmax=vmax, width=widths, arrowsize=12
            )

            # draw colored edges (this still colors them correctly)
            cmap = plt.cm.viridis
            norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
            ec = nx.draw_networkx_edges(
                G, pos, ax=ax, arrows=True,
                edge_color=flows_t, edge_cmap=cmap, edge_vmin=vmin, edge_vmax=vmax,
                width=widths, arrowsize=12
            )

            # make a dummy mappable to feed the colorbar
            sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])  # required in some Matplotlib versions
            plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label="Flow volume")

            if annotate_max and flows_t:
                idx_max = max(range(len(flows_t)), key=lambda i: flows_t[i])
                (u_max, v_max) = edges[idx_max]
                ax.annotate(f"max={flows_t[idx_max]:.3g}",
                            xy=pos[u_max], xytext=(pos[u_max][0], pos[u_max][1] + 0.05),
                            arrowprops=dict(arrowstyle="->", lw=1))

        # hide any unused axes
        for k in range(self.T, rows * cols):
            axes[k].axis("off")

        fig.tight_layout()
        plt.show()

    def plot_compare_runs(self,
                          runs: List[
                              Tuple[str, Dict[int, List[List[float]]], Dict[Tuple[int, int, int, int, int], float]]],
                          pos: Optional[Dict[int, Tuple[float, float]]] = None,
                          max_cols: int = 4,
                          layout_seed: int = 42,
                          ):
        """
        Convenience: for each (name, P, X) in `runs`, produce a subplot grid.
        Example:
            self.plot_compare_runs([
                ("Converged (P*, X*)", self.last_P, self.last_xvals),
                ("Optimal P* (re-solved X@P*)", P_star, X_star_recomputed)
            ])
        """
        for (name, P, X) in runs:
            self.plot_flows_grid(P=P, X=X, pos=pos, title_prefix=name,
                                 max_cols=max_cols, layout_seed=layout_seed)

    def solve_sp_at(self, P, timelimit=None):
        """Solve the subproblem at policy P and return xvals (plus the objective if you want)."""
        z_sp, phi_val, W_val, pi, mu, gamma, xvals = self.sub.solve(P, timelimit=timelimit)
        return xvals

    def plot_P_subplots(self, P=None, title_prefix="Routing matrix P", max_cols=6):
        """
        One figure with a subplot per period showing the heatmap of P^t.
        """
        if P is None:
            P = self.last_P
        if P is None:
            raise ValueError("plot_P_subplots: no P provided and no last_P stored.")

        T = self.T
        cols = min(T, max_cols)
        rows = math.ceil(T / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows), squeeze=False)
        axes = axes.ravel()

        # global color scale across all periods
        all_vals = [v for t in range(T) for row in P[t] for v in row]
        vmin, vmax = (min(all_vals), max(all_vals)) if all_vals else (0.0, 1.0)
        if vmax <= vmin:
            vmax = vmin + 1e-9

        for t in range(T):
            ax = axes[t]
            im = ax.imshow(np.array(P[t], dtype=float),
                           vmin=vmin, vmax=vmax, cmap=plt.cm.viridis, origin="lower")
            ax.set_title(f"{title_prefix} — t={t}")
            ax.set_xlabel("j");
            ax.set_ylabel("i")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$p^t_{ij}$")

        # hide unused
        for k in range(T, rows * cols):
            axes[k].axis("off")

        fig.tight_layout()
        plt.show()

    def plot_WPX_subplots(self, P=None, X=None, normalize=False,
                          title_prefix=None, max_cols=6):
        """
        One figure with a subplot per period for the OD matrix
            WPX^t[i,j] = w^t_{ij} * p^t_{ij} * sum_{(k,l)} x^t_{ijkl}
        Only OD pairs in self.D are populated; others shown as 0.
        If normalize=True, shows w^t_{ij} * p^t_{ij} instead.
        """
        import math
        import numpy as np
        import matplotlib.pyplot as plt

        if P is None:  P = self.last_P
        if X is None:  X = self.last_xvals
        if P is None or X is None:
            raise ValueError("plot_WPX_subplots: need P and X (or have last_* stored).")

        label = r"$w^t_{ij} p^t_{ij} \cdot \sum_{kl} x^t_{ijkl}$"
        ttl = "OD intensity WPX"
        if normalize:
            label = r"$w^t_{ij} p^t_{ij}$"
            ttl = "OD intensity (w ∘ P)"
        if title_prefix is not None:
            ttl = title_prefix

        T = self.T
        cols = min(T, max_cols)
        rows = math.ceil(T / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows), squeeze=False)
        axes = axes.ravel()

        mats = []
        missing_keys_any = False

        for t in range(T):
            M = np.zeros((self.N, self.N), dtype=float)
            # populate only for OD pairs in self.D
            for (i, j) in self.D:
                # safe gets in case W is sparse
                w = float(self.W.get((t, i, j), 0.0))
                if w == 0.0 and (t, i, j) not in self.W:
                    missing_keys_any = True
                p = float(P[t][i][j])  # P is full NxN
                if normalize:
                    M[i, j] = w * p
                else:
                    # sum arcs used by this OD (x is typically defined only for (i,j) in D)
                    sum_x = 0.0
                    for (k, l) in self.A:
                        sum_x += float(X.get((t, i, j, k, l), 0.0) or 0.0)
                    M[i, j] = w * p * sum_x
            mats.append(M)

        # global color scale across periods
        import numpy as np
        all_vals = np.concatenate([m.ravel() for m in mats]) if mats else np.array([0.0])
        vmin, vmax = float(all_vals.min()), float(all_vals.max())
        if vmax <= vmin:
            vmax = vmin + 1e-9

        for t in range(T):
            ax = axes[t]
            im = ax.imshow(mats[t], vmin=vmin, vmax=vmax, cmap=plt.cm.viridis, origin="lower")
            ax.set_title(f"{ttl} — t={t}")
            ax.set_xlabel("j");
            ax.set_ylabel("i")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)

        # hide unused
        for k in range(T, rows * cols):
            axes[k].axis("off")

        fig.tight_layout()
        plt.show()

        if missing_keys_any:
            print("[note] Some (t,i,j) were not in W; treated as zero demand for those OD entries.")

    def _ensure_nx(self):
        if nx is None:
            raise RuntimeError("networkx is required for graph plotting. pip install networkx")

    def _get_graph_and_pos(self, pos=None, layout_seed=42):
        self._ensure_nx()
        G = nx.DiGraph()
        G.add_edges_from(self.A)
        for u, v in self.A:
            G.add_node(u);
            G.add_node(v)
        if pos is None:
            # cache layout so all plots share positions
            if not hasattr(self, "_pos_cache"):
                self._pos_cache = nx.spring_layout(G, seed=layout_seed)
            pos = self._pos_cache
        return G, pos

    # ---------- 1) Edge-weight subplots on the network (thickness = p^t_{kl}) ----------
    def plot_P_graph_subplots(self, P=None, title_prefix="Edge weights: p",
                              max_cols=6, arrows=True, layout_seed=42,
                              width_mode="local", min_w=0.6, max_w=5.0):
        """
        One figure with a subplot per period; each physical edge (k,l) is colored and
        its thickness is proportional to p^t_{kl} (taken directly from P^t).
        width_mode: 'local' (scale widths by per-period max) or 'global' (all periods).
        """
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import math
        import networkx as nx

        if P is None:
            P = self.last_P
        if P is None:
            raise ValueError("plot_P_graph_subplots: need P (or have last_P stored).")

        # graph + layout
        G, pos = self._get_graph_and_pos(layout_seed=layout_seed)

        # edge weights per period from P (only for existing arcs)
        Wp = {}
        for t in range(self.T):
            for (k, l) in self.A:
                Wp[(t, k, l)] = float(P[t][k][l])

        # color scale across all periods
        all_vals = list(Wp.values()) if Wp else [0.0]
        vmin = min(all_vals);
        vmax = max(all_vals)
        if vmax <= vmin: vmax = vmin + 1e-12
        cmap = plt.cm.viridis
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

        # width scale (global if requested)
        if width_mode == "global":
            global_max = vmax

            def width_from_val(v):
                return min_w if global_max <= 0 else min_w + (max_w - min_w) * (v / global_max)
        else:
            # local per subplot
            def width_from_val_local(v, m):
                return min_w if m <= 0 else min_w + (max_w - min_w) * (v / m)

        # subplots
        T = self.T
        cols = min(T, max_cols)
        rows = math.ceil(T / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, 4.8 * rows), squeeze=False)
        axes = axes.ravel()

        base_edge_color = "#cccccc"

        for t in range(T):
            ax = axes[t]
            ax.set_title(f"{title_prefix} — t={t}")
            ax.axis("off")

            # base network
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=200)
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=9)
            nx.draw_networkx_edges(G, pos, ax=ax, arrows=False, edge_color=base_edge_color, width=0.8)

            edges = list(G.edges())
            weights_t = [Wp.get((t, u, v), 0.0) for (u, v) in edges]

            # edge widths
            if width_mode == "global":
                widths = [width_from_val(v) for v in weights_t]
            else:
                m = max(weights_t) if weights_t else 0.0
                widths = [width_from_val_local(v, m) for v in weights_t]

            # colored overlay
            nx.draw_networkx_edges(
                G, pos, ax=ax, arrows=arrows,
                edge_color=weights_t, edge_cmap=cmap,
                edge_vmin=vmin, edge_vmax=vmax, width=widths, arrowsize=12
            )

            # colorbar (ScalarMappable)
            sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label=r"$p^t_{kl}$")

        # hide unused axes
        for k in range(T, rows * cols):
            axes[k].axis("off")

        fig.tight_layout()
        plt.savefig("plot1.png")  # 保存为文件
        plt.close()  # 释放内存
        plt.show()

    # ---------- 2) Edge-flow subplots on the network (thickness = WPX aggregated to arcs) ----------
    def plot_WPX_graph_subplots(self, P=None, X=None, title_prefix="Edge flows (∑ w p x)",
                                max_cols=6, arrows=True, layout_seed=42,
                                width_mode="local", min_w=0.6, max_w=5.0):
        """
        One figure with a subplot per period; edges colored and thickness proportional to
            F_t(k,l) = sum_{(i,j) in D} w^t_{ij} * p^t_{ij} * x^t_{ijkl}.
        width_mode: 'local' (scale widths by per-period max) or 'global' (all periods).
        """
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import math
        import networkx as nx

        if P is None:
            P = self.last_P
        if X is None:
            X = self.last_xvals
        # (optional) auto-resolve x if missing and a solver helper exists
        if X is None and P is not None and hasattr(self, "solve_sp_at"):
            try:
                _, _, X, *_ = self.solve_sp_at(P, store=False)
            except Exception:
                pass
        if P is None or X is None:
            raise ValueError("plot_WPX_graph_subplots: need P and X (or have last_* stored).")

        # graph + layout
        G, pos = self._get_graph_and_pos(layout_seed=layout_seed)

        # compute F_t(k,l)
        F = {}
        for t in range(self.T):
            for (k, l) in self.A:
                s = 0.0
                for (i, j) in self.D:
                    w = float(self.W.get((t, i, j), 0.0))
                    p = float(P[t][i][j])
                    x = float(X.get((t, i, j, k, l), 0.0) or 0.0)
                    s += w * p * x
                F[(t, k, l)] = s

        # color scale across all periods
        all_vals = list(F.values()) if F else [0.0]
        vmin = min(all_vals);
        vmax = max(all_vals)
        if vmax <= vmin: vmax = vmin + 1e-12
        cmap = plt.cm.viridis
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

        # width scaling
        if width_mode == "global":
            global_max = vmax

            def width_from_val(v):
                return min_w if global_max <= 0 else min_w + (max_w - min_w) * (v / global_max)
        else:
            def width_from_val_local(v, m):
                return min_w if m <= 0 else min_w + (max_w - min_w) * (v / m)

        # subplots
        T = self.T
        cols = min(T, max_cols)
        rows = math.ceil(T / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, 4.8 * rows), squeeze=False)
        axes = axes.ravel()

        base_edge_color = "#bbbbbb"

        for t in range(T):
            ax = axes[t]
            ax.set_title(f"{title_prefix} — t={t}")
            ax.axis("off")

            # base network
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=200)
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=9)
            nx.draw_networkx_edges(G, pos, ax=ax, arrows=False, edge_color=base_edge_color, width=0.8)

            edges = list(G.edges())
            flows_t = [F.get((t, u, v), 0.0) for (u, v) in edges]

            # edge widths
            if width_mode == "global":
                widths = [width_from_val(v) for v in flows_t]
            else:
                m = max(flows_t) if flows_t else 0.0
                widths = [width_from_val_local(v, m) for v in flows_t]

            # colored overlay
            nx.draw_networkx_edges(
                G, pos, ax=ax, arrows=arrows,
                edge_color=flows_t, edge_cmap=cmap,
                edge_vmin=vmin, edge_vmax=vmax,
                width=widths, arrowsize=12
            )

            # colorbar (ScalarMappable)
            sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label="Edge flow ∑ w p x")

        # hide unused axes
        for k in range(T, rows * cols):
            axes[k].axis("off")

        fig.tight_layout()
        plt.savefig("plot2.png")  # 保存为文件
        plt.close()  # 释放内存
        plt.show()

    def analyze_flow_distribution(self, P_vals, xvals):
        """分析流量分布 - 只关注非零流量"""
        non_zero_flows = []  # 只记录非零流量

        for t in range(self.T):
            for (i, j) in self.D:
                for (k, l) in self.A:
                    if (t, i, j, k, l) in xvals:
                        p_val = P_vals[t][i][j]
                        w_val = self.W[(t, i, j)]
                        x_val = xvals[(t, i, j, k, l)]
                        flow = p_val * w_val * x_val

                        # 关键：只记录非零流量
                        if flow > 1e-6:
                            non_zero_flows.append(flow)

        if not non_zero_flows:
            return None

        import numpy as np
        return {
            'min': min(non_zero_flows),
            'max': max(non_zero_flows),
            'mean': np.mean(non_zero_flows),
            'median': np.median(non_zero_flows),
            'std': np.std(non_zero_flows),
            'cv': np.std(non_zero_flows) / np.mean(non_zero_flows),
            'count': len(non_zero_flows),
            'values': non_zero_flows
        }

    def print_flow_analysis(self, stats_dict, title="Flow Distribution Analysis"):
        """打印流量分析结果（英文版）"""
        if not stats_dict:
            print(f"{title}: No data")
            return

        print(f"\n=== {title} ===")
        print(f"📊 Flow Statistics (non-zero edges only):")
        print(f"   Range: [{stats_dict['min']:.1f}, {stats_dict['max']:.1f}]")
        print(f"   Mean: {stats_dict['mean']:.1f}")
        print(f"   Median: {stats_dict['median']:.1f}")
        print(f"   Std Dev: {stats_dict['std']:.1f}")
        print(f"   CV: {stats_dict['cv']:.3f}")
        print(f"   Non-zero edges: {stats_dict['count']}")

        if stats_dict['cv'] < 0.3:
            print("   ✅ Flow distribution is relatively uniform")
        elif stats_dict['cv'] < 0.6:
            print("   ⚠️ Flow distribution is moderately uneven")
        else:
            print("   ❌ Flow distribution is highly uneven")

    # ===== 在这里添加可视化方法 =====
    def plot_convergence(self, save_path="convergence_plot.png"):
        """绘制收敛曲线并保存"""
        if not hasattr(self, 'lower_bounds') or not hasattr(self, 'upper_bounds'):
            return

        plt.figure(figsize=(10, 6))
        iterations = range(1, len(self.lower_bounds) + 1)

        plt.plot(iterations, self.lower_bounds, 'b-', label='Lower Bound', marker='o')
        plt.plot(iterations, self.upper_bounds, 'r-', label='Upper Bound', marker='s')
        plt.fill_between(iterations, self.lower_bounds, self.upper_bounds, alpha=0.2)

        plt.xlabel('Iterations')
        plt.ylabel('Objective Value')
        plt.title('Benders Decomposition Convergence')
        plt.legend()
        plt.grid(True)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Convergence plot saved: {save_path}")

    def plot_flow_distribution(self, save_path="flow_histogram.png"):
        """绘制流量分布直方图并保存"""
        if not hasattr(self, 'final_flow_stats') or not self.final_flow_stats:
            return

        plt.figure(figsize=(8, 6))
        plt.hist(self.final_flow_stats['values'], bins=20, alpha=0.7, edgecolor='black')
        plt.axvline(self.final_flow_stats['mean'], color='r', linestyle='--',
                    label=f'Mean: {self.final_flow_stats["mean"]:.1f}')
        plt.xlabel('Flow Value')
        plt.ylabel('Frequency')
        plt.title('Flow Distribution Histogram')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Flow histogram saved: {save_path}")

    def plot_network_flow(self):
        """绘制网络流量热力图（可选）"""
        if not hasattr(self, 'final_P') or not self.final_P:
            print("没有最终流量数据")
            return

        import matplotlib.pyplot as plt
        import numpy as np

        # 计算每个时间步的平均流量
        avg_flows = []
        for t in range(self.T):
            flow_matrix = np.zeros((self.N, self.N))
            for i in range(self.N):
                for j in range(self.N):
                    if (i, j) in self.D:
                        flow_matrix[i][j] = self.final_P[t][i][j] * self.W[(t, i, j)]
            avg_flows.append(flow_matrix)

        # 绘制热力图
        fig, axes = plt.subplots(1, self.T, figsize=(5 * self.T, 5))
        if self.T == 1:
            axes = [axes]

        for t in range(self.T):
            im = axes[t].imshow(avg_flows[t], cmap='viridis', aspect='auto')
            axes[t].set_title(f'时间步 {t} 流量分布')
            axes[t].set_xlabel('节点 j')
            axes[t].set_ylabel('节点 i')
            plt.colorbar(im, ax=axes[t])

        plt.tight_layout()
        plt.show()

    def compare_without_p_strategy(self, P_vals, xvals):
        """比较有P和无P策略 - 先排序，去除所有零值，再计算指标"""
        # 收集所有非零流量
        flows_with_p = []
        flows_without_p = []

        for t in range(self.T):
            for (i, j) in self.D:
                for (k, l) in self.A:
                    if (t, i, j, k, l) in xvals:
                        x_val = xvals[(t, i, j, k, l)]

                        # 第一步：过滤掉零分配
                        if x_val > 1e-6:
                            p_val = P_vals[t][i][j]
                            w_val = self.W[(t, i, j)]

                            flow_with_p = p_val * w_val * x_val
                            flow_without_p = w_val * x_val  # P=1

                            # 第二步：过滤掉计算后的零流量
                            if flow_with_p > 1e-6:
                                flows_with_p.append(flow_with_p)
                            if flow_without_p > 1e-6:
                                flows_without_p.append(flow_without_p)

        if not flows_with_p or not flows_without_p:
            print("⚠️ 警告：没有找到足够的非零流量数据！")
            return None

        import numpy as np

        # 第三步：排序
        flows_with_p_sorted = sorted(flows_with_p)
        flows_without_p_sorted = sorted(flows_without_p)

        # 第四步：计算统计量（基于排序后的非零数据）
        def calculate_stats(flow_list):
            """计算统计指标（确保无零值）"""
            if not flow_list:
                return None

            # 确保没有零值
            assert min(flow_list) > 1e-6, "数据中包含零值！"

            return {
                'min': min(flow_list),
                'max': max(flow_list),
                'mean': np.mean(flow_list),
                'median': np.median(flow_list),
                'std': np.std(flow_list),
                'cv': np.std(flow_list) / np.mean(flow_list),
                'count': len(flow_list),
                'sorted_values': flow_list  # 保留排序后的数据
            }

        stats_with_p = calculate_stats(flows_with_p_sorted)
        stats_without_p = calculate_stats(flows_without_p_sorted)

        if not stats_with_p or not stats_without_p:
            return None

        return {
            'with_p': stats_with_p,
            'without_p': stats_without_p
        }

    def print_comparison_analysis(self, comparison_stats):
        """打印比较分析结果 - 基于排序去零数据"""
        if not comparison_stats:
            print("No comparison data available")
            return

        print("\n" + "=" * 60)
        print("STRATEGY COMPARISON ANALYSIS (NON-ZERO FLOWS ONLY)")
        print("=" * 60)

        wp = comparison_stats['with_p']
        wop = comparison_stats['without_p']

        # 计算差值
        mean_diff = wp['mean'] - wop['mean']
        mean_pct = mean_diff / wop['mean'] * 100 if wop['mean'] > 0 else 0
        cv_diff = wp['cv'] - wop['cv']
        cv_pct = cv_diff / wop['cv'] * 100 if wop['cv'] > 0 else 0

        print("📊 FLOW STATISTICS COMPARISON (NON-ZERO):")
        print(f"{'Metric':<15} {'With P':<10} {'Without P':<10} {'Difference':<12} {'Change':<10}")
        print("-" * 60)
        print(f"{'Mean':<15} {wp['mean']:<10.1f} {wop['mean']:<10.1f} {mean_diff:<+12.1f} {mean_pct:<+10.1f}%")
        print(
            f"{'Median':<15} {wp['median']:<10.1f} {wop['median']:<10.1f} {wp['median'] - wop['median']:<+12.1f} {'-':<10}")
        print(f"{'Std Dev':<15} {wp['std']:<10.1f} {wop['std']:<10.1f} {wp['std'] - wop['std']:<+12.1f} {'-':<10}")
        print(f"{'CV':<15} {wp['cv']:<10.3f} {wop['cv']:<10.3f} {cv_diff:<+12.3f} {cv_pct:<+10.1f}%")
        print(f"{'Min':<15} {wp['min']:<10.1f} {wop['min']:<10.1f} {wp['min'] - wop['min']:<+12.1f} {'-':<10}")
        print(f"{'Max':<15} {wp['max']:<10.1f} {wop['max']:<10.1f} {wp['max'] - wop['max']:<+12.1f} {'-':<10}")
        print(f"{'Count':<15} {wp['count']:<10} {wop['count']:<10} {wp['count'] - wop['count']:<+12} {'-':<10}")

        # 性能评估
        print("\n💡 PERFORMANCE ASSESSMENT (NON-ZERO FLOWS):")

        if mean_pct > 5:
            print(f"   ✅ POSITIVE: Mean flow increased by {mean_pct:.1f}%")
        elif mean_pct < -5:
            print(f"   ❌ NEGATIVE: Mean flow decreased by {abs(mean_pct):.1f}%")
        else:
            print("   ⚠️  NEUTRAL: Mean flow change is minimal (<5%)")

        if cv_pct < -10:
            print(f"   ✅ EXCELLENT: CV improved by {abs(cv_pct):.1f}%")
        elif cv_pct < 0:
            print(f"   👍 GOOD: CV improved by {abs(cv_pct):.1f}%")
        elif cv_pct < 10:
            print("   ⚠️  NEUTRAL: CV change is minimal")
        else:
            print(f"   ❌ WORSE: CV worsened by {cv_pct:.1f}%")

        # 总体评估
        if mean_pct > 5 and cv_pct < -5:
            print("\n🎯 OVERALL: EXCELLENT STRATEGY")
        elif mean_pct > 0 and cv_pct < 0:
            print("\n🎯 OVERALL: GOOD STRATEGY")
        else:
            print("\n🎯 OVERALL: NEEDS OPTIMIZATION")

    def plot_comparison_chart(self, comparison_stats, save_path="comparison_chart.png"):
        """绘制策略对比图表"""
        if not comparison_stats:
            return

        import matplotlib.pyplot as plt
        import numpy as np

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 柱状图对比
        labels = ['With P Strategy', 'Without P Strategy']
        means = [comparison_stats['with_p']['mean'], comparison_stats['without_p']['mean']]
        cvs = [comparison_stats['with_p']['cv'], comparison_stats['without_p']['cv']]

        x = np.arange(len(labels))
        width = 0.35

        # 平均流量对比
        bars1 = ax1.bar(x - width / 2, means, width, label='Mean Flow', alpha=0.8)
        ax1.set_xlabel('Strategy')
        ax1.set_ylabel('Mean Flow')
        ax1.set_title('Mean Flow Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.bar_label(bars1, fmt='%.1f')

        # 变异系数对比
        bars2 = ax2.bar(x + width / 2, cvs, width, label='CV', color='orange', alpha=0.8)
        ax2.set_xlabel('Strategy')
        ax2.set_ylabel('Coefficient of Variation')
        ax2.set_title('Uniformity Comparison (Lower CV = Better)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.bar_label(bars2, fmt='%.3f')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Comparison chart saved: {save_path}")


# ----------------------------
if __name__ == "__main__":
    import pandas as pd
    import numpy as np

    # 1. 基础参数
    N = 14  # 节点数（1-17）
    T = 3  # 时间段数

    # 2. 读取数据文件
    # (1) 邻接矩阵A
    A_df = pd.read_csv(r'H:\SecondRingRoad-GCN\Fifth-step\DATA\A\community_adj_matrix.csv', header=None, index_col=None)
    A = [(i, j) for i in range(N) for j in range(N) if A_df.iloc[i, j] == 1 and i != j]

    # (2) 成本矩阵C
    C_df = pd.read_csv(r'H:\SecondRingRoad-GCN\Fifth-step\DATA\C\community_cost_matrix.csv', header=None,
                       index_col=None)
    C = {(i, j): C_df.iloc[i, j] for i in range(N) for j in range(N) if i != j}

    # (3) 容量矩阵Q
    Q_df = pd.read_csv(r'H:\SecondRingRoad-GCN\Fifth-step\DATA\Q\capacity_matrix.csv', header=None, index_col=None)
    Q = {(i, j): Q_df.iloc[i, j] for i in range(N) for j in range(N) if i != j}

    # (4) 需求矩阵W (CC.dat)
    W_data = []
    with open(r'H:\SecondRingRoad-GCN\Fifth-step\DATA\W\CC.dat', 'r') as f:
        for line in f:
            if line.strip():
                W_data.append(list(map(float, line.strip().split())))

    W = {
        (t, i, j): W_data[t * N + i][j]
        for t in range(T)
        for i in range(N)
        for j in range(N)
        if i != j
    }

    # (5) OD对D（全连接，排除自环）
    D = [(i, j) for i in range(N) for j in range(N) if i != j]

    # 3. 初始化Benders算法
    master_params = {"simplex.tolerances.optimality": 1e-9, "read.scale": 1}
    sub_params = {"simplex.tolerances.optimality": 1e-9}

    b = Benders(
        N=N, T=T, A=A, D=D, W=W, C=C, Q=Q, lambda_cost=1.0,
        master_params=master_params, sub_params=sub_params, verbose=True,
        strategy="standard", mw_weight=1e-3, core_alpha=0.2, papadakos_lambda=0.5
    )

    # 4. 运行前验证维度
    print(f"A长度: {len(A)} | D长度: {len(D)} | W长度: {len(W)}")
    print(f"首条A: {A[0]} | 首条D: {D[0]} | 示例W: {W[(0, 1, 2)]}")

    # 5. 运行算法
    try:
        b.iterate(max_iter=100, tol=1e-4)
    except IndexError as e:
        print(f"索引错误: {e}\n请检查P矩阵的维度是否匹配节点数")

    # ===== 在这里添加可视化调用 =====
    print("\n" + "=" * 60)
    print("开始可视化分析")
    print("=" * 60)

    # 1. 绘制收敛曲线
    try:
        b.plot_convergence()
        print("✅ 收敛曲线绘制完成")
    except Exception as e:
        print(f"❌ 收敛曲线绘制失败: {e}")

    # 2. 绘制流量分布直方图
    try:
        b.plot_flow_distribution()
        print("✅ 流量分布直方图绘制完成")
    except Exception as e:
        print(f"❌ 流量分布直方图绘制失败: {e}")

    # 3. 绘制网络流量热力图
    try:
        b.plot_network_flow()
        print("✅ 网络流量热力图绘制完成")
    except Exception as e:
        print(f"❌ 网络流量热力图绘制失败: {e}")

    # 4. 打印详细分析结果
    if hasattr(b, 'final_flow_stats') and b.final_flow_stats:
        print("\n📊 最终流量统计分析:")
        print(f"   流量范围: [{b.final_flow_stats['min']:.1f}, {b.final_flow_stats['max']:.1f}]")
        print(f"   平均流量: {b.final_flow_stats['mean']:.1f}")
        print(f"   标准差: {b.final_flow_stats['std']:.1f}")
        print(f"   变异系数: {b.final_flow_stats['cv']:.3f}")

        # 根据变异系数评估均匀性
        if b.final_flow_stats['cv'] < 0.2:
            print("   ✅ 流量分布非常均匀")
        elif b.final_flow_stats['cv'] < 0.4:
            print("   ⚠️ 流量分布相对均匀")
        else:
            print("   ❌ 流量分布不均匀")
    else:
        print("❌ 没有可用的流量统计数据")

    print("\n可视化分析完成！")

    # 5. 可视化结果
    P_star, _ = b.master.solve()
    b.plot_P_graph_subplots(P=P_star, width_mode="global")

    X_star = b.solve_sp_at(P_star)
    # 2) thickness = WPX aggregated to edges (actual flow induced by (P, X))
    b.plot_WPX_graph_subplots(P=P_star, X=X_star, width_mode="local")


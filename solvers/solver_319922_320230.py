from .abstract_solver import AbstractSolver
try:
    import gurobipy as gp
except ModuleNotFoundError:
    raise RuntimeError("Gurobi licence not found.")
import numpy as np

class solver_319922_320230(AbstractSolver):
    def __init__(self, env):
        super().__init__(env)
        self.name = 'solver_319922_320230'

    ## CALLBACK to cut subturns
    class _SubtourCB:
        def __init__(self, X, Y):
            self.X, self.Y= X, Y

        def __call__(self, model, where):
            if where != gp.GRB.Callback.MIPSOL: # If we are not in the moment when Gurobi has found a new whole solution, return
                return
            valsX = model.cbGetSolution(self.X) # Current value of X (open warehouse)
            valsY = model.cbGetSolution(self.Y) # Current value of Y (visited edges)

            # nodes actually visited (0 = company)
            visited = [0] + [j+1 for j,v in valsX.items() if v > 0.5]

            # Effective arcs limited to the nodes visited
            edges = [(i,j) for (i,j),v in valsY.items()
                     if v > 0.5 and i in visited and j in visited]

            # find the shortest subturn
            tour = self._shortest_subtour(visited, edges)
            if len(tour) < len(visited): # if yes, we are in an subtour
                model.cbLazy(
                    gp.quicksum(self.Y[i, j] # Count how many internal edges exist within this loop
                                for i in tour 
                                for j in tour if i != j)  
                    <= len(tour) - 1 # condition to avoid subtour
                )

        ## utility to find the shortest cycle
        @staticmethod
        def _shortest_subtour(nodes, edges):
            unseen = set(nodes)
            best = nodes
            neigh = {i:[] for i in nodes}
            for i,j in edges:
                neigh[i].append(j)
                neigh[j].append(i)
            while unseen:
                this = cycle = [unseen.pop()]
                while True:
                    nxt = [j for j in neigh[this[-1]] if j in unseen]
                    if not nxt: break
                    this.append(nxt[0]); unseen.remove(nxt[0])
                if len(cycle) < len(best): best = cycle
            return best

    ## solve
    def solve(self):
        inst = self.env.inst
        N_dep   = inst.service.shape[0] # potential warehouses
        N_nodes = N_dep + 1 # company (0) + warehouse
        N_sup   = inst.service.shape[1] # number supermarket

        m = gp.Model('OR_project')
        m.Params.OutputFlag = 0 # no output
        m.Params.LazyConstraints = 1

        ## variables
        X = m.addVars(N_dep, vtype=gp.GRB.BINARY, name='X') # 1 if warehouse built
        Y = m.addVars(N_nodes, N_nodes, vtype=gp.GRB.BINARY, name='Y') # 1 if edge i->j
        Z = m.addVars(N_sup, vtype=gp.GRB.BINARY, name='Z') #1 if unserved supermarket

        ## objective
        w = inst.weights
        m.setObjective(
            w['construction'] * X.sum() +
            w['missed_supermarket'] * Z.sum() +
            w['travel'] * gp.quicksum(
                inst.distances[i,j] * Y[i,j]
                for i in range(N_nodes) for j in range(N_nodes)
            ),
            gp.GRB.MINIMIZE
        )

        ## constraints 
        # 1) supermarket coverage
        for s in range(N_sup):
            m.addConstr(
                gp.quicksum(inst.service[j, s] * X[j] for j in range(N_dep)) + Z[s] >= 1
            )

        # 2) departure and return node 0
        m.addConstr(gp.quicksum(Y[0, j+1] for j in range(N_dep)) == 1)
        m.addConstr(gp.quicksum(Y[j+1, 0] for j in range(N_dep)) == 1)

        # 3) balance + link to X
        for j in range(N_dep):
            idx = j+1               # real index in the graph
            m.addConstr(gp.quicksum(Y[idx, k] for k in range(N_nodes) if k!=idx) == X[j])
            m.addConstr(gp.quicksum(Y[k, idx] for k in range(N_nodes) if k!=idx) == X[j])

        # 4) no edges i->i
        for i in range(N_nodes):
            m.addConstr(Y[i,i] == 0)

        ## optimize with callbacks
        cb = solver_319922_320230._SubtourCB(X, Y)
        m.optimize(cb)
        if m.Status == gp.GRB.OPTIMAL:
            pass 
        elif m.Status == gp.GRB.TIME_LIMIT:
            raise RuntimeError("Gurobi hit the time-limit before proving optimality.")
        elif m.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
            raise RuntimeError("Model is infeasible or unbounded - check the data.")
        else:
            raise RuntimeError(f"Gurobi ended with status {m.Status}.")

        ## extract solution
        Xsol = np.array([int(round(X[j].X)) for j in range(N_dep)], dtype=int)
        Ysol = np.zeros((N_nodes, N_nodes), dtype=int)
        for i in range(N_nodes):
            for j in range(N_nodes):
                if Y[i,j].X > 0.5:
                    Ysol[i,j] = 1
        return Xsol, Ysol

Superseded v2 runs (22 October 2026, first pass).

The reproduction check in this pass matched exactly in 130 of 150 pairs. The cause was traced to OR-Tools:
when two routing plans cost exactly the same (travel times are whole minutes), the solver can return a
different tied plan in each process. The router now removes ties from its objective (a fixed sub-0.01-minute
perturbation per arc and distinct drop penalties) and the Fleet Agent hands routes to identical vehicles in a
canonical order (src/agentic_scm/models/routing.py, agents/agents.py). All reported runs were repeated after the
fix. These files are kept only for transparency; the thesis does not use them.

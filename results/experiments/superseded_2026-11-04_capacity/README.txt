Superseded v2 runs (second pass, 22 October 2026; set aside 4 November 2026).

These are the runs reported in the thesis version that was evaluated. After the evaluation, a diagnostic of the
walk-in fill-rate penalty found an implementation defect in the Fleet Agent (src/agentic_scm/agents/agents.py,
FleetAgent._plan): each replenishment stop's load was capped at the largest replenishment vehicle in the whole
network (a 160-unit truck), not the largest vehicle available at the hub. At the Ojodu Berger, Lekki and Mile 2
hubs, whose largest replenishment vehicle is a 70-unit van, a shop's replenishment job larger than 70 units could
never fit a route, so it stayed pending for the rest of the run while still counting as stock on the way. The
shop's reorder rule therefore did not reorder, and the shop ran out (for example, sachet water at Alaba, seed 111).
The baseline's dispatcher loads what fits and was not affected.

The defect affected every agentic policy (A1 and all ablations, and A1-unbounded) and mainly the walk-in fill rate
and lost units. The cap is now the largest vehicle available at the hub, a regression test was added
(tests/test_twin.py::test_replenishment_larger_than_every_vehicle_at_a_hub_is_still_delivered), and every reported
run was repeated. These files are kept only for transparency; the corrected thesis does not use them.

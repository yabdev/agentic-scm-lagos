"""Agentic Supply Chain for Smart Cities — Lagos case study.

The package is organised by the eight layers of the supervisor's agentic digital-twin reference stack:

    physical/   Layer 1  Physical layer (simulation-based twin of hubs, retailers, vehicles, consumers)
    network/    Layer 2  Cloud integration and network (event bus, store-and-forward, connectivity)
    data/       Layer 3  Data ingestion (operational store, knowledge graph, retrieval index)
    models/     Layer 4  Models (demand forecasting, vehicle routing, travel-time estimation, small language model)
    paradigm/   Layer 5  AI design paradigms (explainability, small AI budgets, resilience/fallbacks)
    services/   Layer 6  Services (cognitive, XAI, AI/ML/simulation, data, connection)
    agents/     Layer 7  Agentic layer (inventory, fleet, consumer agents and orchestrator)
    app/        Layer 8  Application layer (REST API with RBAC, dashboard, USSD simulator, mobile PWA)

    policies/   Non-agentic baseline (B0) used as the experimental control.
"""

__version__ = "1.0.0"

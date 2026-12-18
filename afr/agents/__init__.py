"""Synthetic agents so the whole pipeline works offline, without paid API keys."""
from afr.agents.tasks import Task, build_tasks
from afr.agents.simulator import AgentVersion, SimulatedAgent, VERSIONS

__all__ = ["Task", "build_tasks", "AgentVersion", "SimulatedAgent", "VERSIONS"]

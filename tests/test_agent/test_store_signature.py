import inspect

from gsp_rl.src.actors.actor import Actor
from src.agent import Agent


def test_agent_store_accepts_every_keyword_the_library_store_accepts():
    lib = set(inspect.signature(Actor.store_agent_transition).parameters)
    wrapper = set(inspect.signature(Agent.store_agent_transition).parameters)
    assert lib - wrapper == set()

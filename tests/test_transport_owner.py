"""A caller-owned DHT can return the same local replica to unrelated managers."""
import asyncio
from types import SimpleNamespace

from bloombee.client.config import ClientConfig
from bloombee.client.routing import sequence_manager as routing


def test_external_dht_keeps_its_cached_replica(monkeypatch):
    class Replica:
        closed = False

        async def shutdown(self):
            self.closed = True

    class DHT:
        def __init__(self, **kwargs):
            self.replica = Replica()
            self.running = True

        def is_alive(self):
            return self.running

        async def replicate_p2p(self):
            return self.replica

        def shutdown(self):
            self.running = False

    monkeypatch.setattr(routing, "DHT", DHT)
    monkeypatch.setattr(routing, "RemoteExpertWorker", SimpleNamespace(run_coroutine=asyncio.run))
    monkeypatch.setattr(routing, "apply_p2p_max_msg_size", lambda *args: None)
    monkeypatch.setattr(routing, "PingAggregator", lambda dht: SimpleNamespace())
    config = ClientConfig(initial_peers=["local"], dht_prefix="model")
    shared = DHT()
    first = routing.RemoteSequenceManager(config, ["model.0"], dht=shared)
    second = routing.RemoteSequenceManager(config, ["model.0"], dht=shared)
    assert first.state.p2p is second.state.p2p is shared.replica
    first.shutdown()
    assert not second.state.p2p.closed
    second.shutdown()
    assert shared.is_alive() and not shared.replica.closed

    owner = routing.RemoteSequenceManager(config, ["model.0"])
    view = owner[:1]
    dht = owner.dht
    owner.shutdown()
    assert dht.is_alive() and not dht.replica.closed
    view.shutdown()
    assert not dht.is_alive() and dht.replica.closed

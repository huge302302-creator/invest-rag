"""Small spawn targets that can start independently of pytest and the retrieval stack."""

import time


def hanging_tool_worker(connection, settings):
    connection.send({"worker_ready": True})
    connection.recv()
    connection.send({"tool_event": {"phase": "start", "id": "t1", "tool": "calculator",
                                    "arguments": {"test_started_monotonic": time.monotonic()}}})
    time.sleep(10)

"""NDJSON keepalives while a CPU model is busy preparing its next token."""
import queue
import threading


def with_heartbeats(iterable, interval=15):
    """Yield existing wire chunks unchanged, inserting an idle heartbeat.

    This prevents an otherwise silent model prefill from idling a reverse proxy.
    The worker is bounded and stops publishing if the client disconnects. An
    already-blocked model read may remain active until its read/timeout finishes.
    """
    pending, stopped = queue.Queue(maxsize=1), threading.Event()

    def publish(value):
        while not stopped.is_set():
            try:
                pending.put(value, timeout=0.1)
                return
            except queue.Full:
                continue

    def consume():
        iterator = iter(iterable)
        try:
            for value in iterator:
                if stopped.is_set():
                    break
                publish(("value", value))
        except Exception as error:
            publish(("error", error))
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()
            publish(("end", None))

    threading.Thread(target=consume, name="answer-stream", daemon=True).start()
    try:
        while True:
            try:
                kind, value = pending.get(timeout=interval)
            except queue.Empty:
                yield '{"type":"heartbeat"}\n'
                continue
            if kind == "end":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        stopped.set()

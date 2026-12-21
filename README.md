[![Documentation Status](https://readthedocs.org/projects/lacuscore/badge/?version=latest)](https://lacuscore.readthedocs.io/en/latest/?badge=latest)

# Modulable Lacus

Lacus, but as a simple module.

# Installation

```bash
pip install lacuscore
```

# Design

`LacusCore` is the part taking care of enqueuing and capturing URLs or web enabled documents.
It can be used as a module in your own project, see below for the usage

[Lacus](https://github.com/ail-project/lacus) is the webservice that uses `LacusCore`,
and you can use [Pylacus](https://github.com/ail-project/pylacus) to query it.

The `enqueue`, `get_capture_status`, and `get_capture` methods if `LacusCore` and `PyLacus` have
the same parameters which means you can easily use them interchangeably in your project.

## Programmatic captures

Use `enqueue(url=..., interactive=True)` with a running queue consumer. The
worker keeps one Playwright page alive until a finish request, abort or expiry.
The deadline is the smaller of `general_timeout_in_sec` (default 300 seconds)
and `max_capture_time`. Startup and finalization count against this deadline.
Every interactive job gets a fresh UUID, no automatic retries and depth zero.

The web process uses `InteractiveSession(redis, uuid)` to read `metadata()`,
send an `InteractiveBatch` through `execute(batch)` or call `request_finish()`.
Use `core.abort_interactive(session)` to cancel an active or queued job.
These are trusted internal calls. Keep the Redis socket private and enforce
ownership at the HTTP boundary. The synchronous execute call waits for a
correlated result. Run it outside the worker event loop.

The worker processes up to 32 queued batches in FIFO order. Each batch contains
1–32 commands. Valkey reserves all command IDs together and rejects duplicates
or submissions after finish. PlaywrightCapture executes each batch on the live
page, stopping at the first failure. The worker returns completed results with
the failed index when applicable and drains accepted batches before finalizing.
Aborting interrupts outstanding waits. Transient replies expire after 30
seconds, and terminal metadata expires with the saved capture. Check
`get_capture(uuid)` for the final results or error.

## Remote desktop sessions

Xpra uses the separate `remote_headfull=True` option and requires
`remote_headed_allowed=True` with the Xpra backend. `get_session_metadata`
returns public state. `get_session_backend_metadata` is reserved for trusted
local infrastructure such as the Tactus proxy. Use `request_finish(uuid)`
to finalize an Xpra session.

For more information regarding the usage of the module and a few examples, please refer to
[the documentation](https://lacuscore.readthedocs.io/en/latest/)

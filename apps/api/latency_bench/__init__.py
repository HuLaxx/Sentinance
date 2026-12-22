"""Open-loop HTTP latency benchmarking for the Sentinance API.

The load generator sends requests on a fixed schedule and measures each
latency from the moment the request was *due*, not from when it was sent, so
queueing caused by a slow server is counted (no coordinated omission).
"""

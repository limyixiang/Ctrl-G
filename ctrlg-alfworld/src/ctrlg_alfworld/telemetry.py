"""Resource telemetry with explicit availability (logical context != prefill)."""
FIELDS = ("logical_input_tokens", "cached_input_tokens", "prefill_input_tokens",
          "generated_tokens", "request_latency_seconds")


def summarize_phase_telemetry(turns):
    result = {}
    for phase in ("thought", "state", "action"):
        values = [(turn or {}).get(phase) for turn in turns]
        result[phase] = {"requests_with_telemetry": sum(value is not None for value in values),
                         "unavailable_or_skipped_turns": sum(value is None for value in values)}
        for field in FIELDS:
            observed = [value[field] for value in values if value is not None and value.get(field) is not None]
            result[phase][field] = sum(observed) if observed and len(observed) == len(values) else None
            result[phase][field + "_available_requests"] = len(observed)
    return result

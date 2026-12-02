"""JSON checkpoints and credential redaction for model requests."""

import re

from experiments.code.shared.checkpoints import atomic_json as write_json, load as read_json, utc_now


def sanitized(value):
    if isinstance(value, dict):
        return {key: "[REDACTED]" if re.search(r"api.?key|authorization|password|secret", key, re.I)
                else sanitized(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitized(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"sk-[A-Za-z0-9_-]{16,}", "[REDACTED]", value)
    return value

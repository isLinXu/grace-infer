from __future__ import annotations

import hashlib
import json

from .schema import ModelSpec, RuntimeSpec


def fingerprint(model: ModelSpec, runtime: RuntimeSpec,
                driver_version: str = "", weights_id: str = "") -> str:
    payload = {
        "model": {
            "name": model.name,
            "path": model.path,
            "runtime": model.runtime,
            "served_name": model.served_name,
            "capabilities": sorted(model.capabilities),
            "weight_dtype": model.weight_dtype,
            "serve": model.serve,
            "requires": model.requires,
            "hook": model.hook,
        },
        "runtime": {
            "backend": runtime.backend,
            "venv": runtime.venv,
            "version": runtime.version,
            "env": runtime.env,
            "ready_timeout_s": runtime.ready_timeout_s,
        },
        "driver": driver_version,
        "weights": weights_id,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

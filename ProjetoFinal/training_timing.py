"""Cronometragem de ajustes e apresentação de durações em h, min e seg."""

import math
from time import perf_counter

import torch


def format_duration(seconds):
    """Apresenta durações arredondadas ao segundo, com unidades explícitas."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Duração inválida.")
    total = int(seconds + 0.5)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours} h : {minutes:02d} min : {secs:02d} seg"
    if minutes:
        return f"{minutes} min : {secs:02d} seg"
    return f"{secs} seg"


class FitTimer:
    """Mantém segundos internamente para somas precisas, sem mudar a RNG."""

    def __init__(self, rows, context, device):
        self.rows = rows
        self.context = dict(context)
        self.device = torch.device(device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def start(self):
        self.sync()
        return perf_counter()

    def record(self, stage, method, seconds, row_type="fit", **details):
        self.rows.append({**self.context, "row_type": row_type, "stage": stage,
                          "method": method, "elapsed_seconds": float(seconds),
                          **details})

    def measure(self, stage, method, fn, *args, **kwargs):
        start = self.start()
        result = fn(*args, **kwargs)
        self.sync()
        elapsed = perf_counter() - start
        details = {}
        for name in ("iterations", "convergence_warning", "final_loss"):
            if hasattr(result, name):
                details[name] = getattr(result, name)
        if hasattr(result, "models") and isinstance(result.models, list):
            details["convergence_warning"] = bool(details.get("convergence_warning", False) or any(
                getattr(model, "convergence_warning", False) for model in result.models
            ))
        self.record(stage, method, elapsed, **details)
        return result

    def finish_config(self, start, first):
        self.sync()
        wall = perf_counter() - start
        fits = [r for r in self.rows[first:] if r["row_type"] == "fit"]
        self.record("configuration", "sum_of_measured_fits",
                    sum(r["elapsed_seconds"] for r in fits), "summary", n_fit_calls=len(fits))
        self.record("configuration", "end_to_end", wall, "summary")


def export_timing(rows, path):
    """CSV com formato legível e minutos decimais para análises numéricas."""
    import pandas as pd

    frame = pd.DataFrame(rows)
    for source, name in (("elapsed_seconds", "elapsed"),
                         ("estimated_remaining_seconds", "estimated_remaining")):
        if source in frame:
            values = frame.pop(source)
            frame[name + "_time"] = values.map(
                lambda x: format_duration(x) if pd.notna(x) else ""
            )
            frame[name + "_minutes"] = values / 60
    frame.to_csv(path, index=False)

"""CLD trajectory objective and coefficient validation.

D_trajectory = alpha * D_token + (1 - alpha) * D_order
L_total = L_current + lambda_trajectory * D_trajectory

D_token compares stored teacher probabilities with the current policy.
D_order compares token revelation order. The optional component coefficients
map to lambda_trajectory = lambda_token + lambda_order and
alpha = lambda_token / lambda_trajectory when their sum is positive."""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional


DEFAULT_TRAJECTORY_ALPHA = 0.5
DEFAULT_LAMBDA_TRAJECTORY = 2.0


def _lookup(source: Any, name: str) -> Any:
    """Read ``name`` from a config mapping or a training-args object."""

    if isinstance(source, Mapping):
        value = source.get(name)
        return value if value is not None else None
    return getattr(source, name, None)


def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def cld_trajectory_weights(source: Any) -> tuple[float, float]:
    """Return ``(alpha, lambda_traj)`` for a config mapping or training args.

    Explicit legacy component coefficients win, mapped exactly onto the
    unified parameterisation; otherwise the unified fields are used.
    """

    legacy_token = _finite_float(_lookup(source, "cld_lambda_token"))
    legacy_order = _finite_float(_lookup(source, "cld_lambda_order"))
    if legacy_token is not None or legacy_order is not None:
        token = max(0.0, legacy_token if legacy_token is not None else 1.0)
        order = max(0.0, legacy_order if legacy_order is not None else 1.0)
        total = token + order
        if total <= 0.0:
            return DEFAULT_TRAJECTORY_ALPHA, 0.0
        return token / total, total
    alpha = _finite_float(_lookup(source, "cld_trajectory_alpha"))
    lambda_traj = _finite_float(_lookup(source, "cld_lambda_trajectory"))
    if alpha is None:
        alpha = DEFAULT_TRAJECTORY_ALPHA
    if lambda_traj is None:
        lambda_traj = DEFAULT_LAMBDA_TRAJECTORY
    return min(1.0, max(0.0, alpha)), max(0.0, lambda_traj)


def cld_component_coefficients(source: Any) -> tuple[float, float]:
    """Return the effective ``(token, order)`` coefficients of ``D_traj``.

    Reporting helper only: ``lambda_traj * alpha`` and
    ``lambda_traj * (1 - alpha)`` are what the two components contribute to
    ``L_total``, i.e. the quantities the old lambdas used to name directly.
    """

    alpha, lambda_traj = cld_trajectory_weights(source)
    return lambda_traj * alpha, lambda_traj * (1.0 - alpha)


def cld_is_active(source: Any) -> bool:
    """True when CLD is enabled and its trajectory term can move the policy."""

    enabled = _lookup(source, "use_cld")
    if not bool(enabled):
        return False
    _, lambda_traj = cld_trajectory_weights(source)
    return lambda_traj > 0.0


def validate_cld_trajectory_weights(source: Any) -> None:
    """Reject an unusable trajectory-alignment configuration loudly.

    ``cld_trajectory_weights`` deliberately clamps so the per-step hot path can
    never raise, but a clamped value is a *different objective* than the one
    asked for.  Call this once at trainer setup so a typo fails at startup
    instead of silently training something else: the CRL config layer validates
    these fields, and this covers the bare ``rl/run_train.py`` path too.
    """

    for name in ("cld_trajectory_alpha", "cld_lambda_trajectory"):
        raw = _lookup(source, name)
        if raw is None:
            continue
        if isinstance(raw, bool) or _finite_float(raw) is None:
            raise ValueError(f"{name} must be a finite number, got {raw!r}")
        value = float(raw)
        if name == "cld_trajectory_alpha" and not 0.0 <= value <= 1.0:
            raise ValueError(f"cld_trajectory_alpha must lie in [0, 1], got {value!r}")
        if name == "cld_lambda_trajectory" and value < 0.0:
            raise ValueError(
                f"cld_lambda_trajectory must be non-negative, got {value!r}"
            )
    legacy = {
        name: _lookup(source, name)
        for name in ("cld_lambda_token", "cld_lambda_order")
    }
    for name, raw in legacy.items():
        if raw is None:
            continue
        if isinstance(raw, bool) or _finite_float(raw) is None:
            raise ValueError(f"{name} must be a finite number, got {raw!r}")
        if float(raw) < 0.0:
            raise ValueError(f"{name} must be non-negative, got {raw!r}")
    if any(value is not None for value in legacy.values()) and any(
        _lookup(source, name) is not None
        for name in ("cld_trajectory_alpha", "cld_lambda_trajectory")
    ):
        alpha, lambda_traj = cld_trajectory_weights(source)
        print(
            "[CLD] cld_lambda_token/cld_lambda_order are deprecated and take "
            "precedence over cld_trajectory_alpha/cld_lambda_trajectory: using "
            "alpha=%g lambda_trajectory=%g. Drop the deprecated pair to control "
            "the unified fields directly." % (alpha, lambda_traj),
            flush=True,
        )

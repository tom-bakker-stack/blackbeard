import jax
import jax.numpy as jnp
from jax.scipy.interpolate import RegularGridInterpolator

from typing import Callable

def interp(X: tuple[jax.Array, ...], y: jax.Array, sout: tuple[int, ...], method: str = 'linear') -> Callable[[jax.Array| tuple[float, ...]], jax.Array]:
    interpolator = RegularGridInterpolator(X, y, method=method)
    return lambda x: interpolator(x if isinstance(x, jax.Array) else jnp.array([x], dtype=jnp.float32)).reshape((-1, *sout) if isinstance(x, jax.Array) else sout)

def interp1(X: jax.Array, y: jax.Array, sout: tuple[int, ...], method: str = 'linear') -> Callable[[jax.Array | float], jax.Array]:
    return interp(X=(X,), y=y, sout=sout, method=method) # type: ignore
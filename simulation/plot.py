import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Callable


def format_6x6(
    fig: Figure,
    ax: np.ndarray,  # shape (6, 6), dtype=Axes
    title: str,
    x_label: str,
    y_label: str,
    title_formatter: Callable[[int, int], str],
) -> None:
    for i in range(6):
        for j in range(6):
            ax[i, j].set_title(
                title_formatter(i + 1, j + 1),
                fontsize=10,
                pad=4,
            )
    fig.supxlabel(x_label)
    fig.supylabel(y_label)
    fig.suptitle(title)
    
    fig.set_constrained_layout(True) #type: ignore

def show_6x6(
    fig: Figure,
    ax: np.ndarray,  # shape (6, 6), dtype=Axes
    x,
    Y,
    scatter: bool,
    color: str = 'b'
) -> None:
    # x -> (n,), Y -> (n, 6, 6)
    assert x.ndim == 1 and Y.ndim == 3
    assert Y.shape == (x.shape[0], 6, 6)

    for i in range(6):
        for j in range(6):
            if scatter:
                ax[i, j].scatter(
                    x,
                    Y[:, i, j],
                    marker=".",
                    s=30,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.0,
                )
            else:
                ax[i, j].plot(x, Y[:, i, j], color=color)

def format_6x1(
    fig: Figure,
    ax: np.ndarray,  # shape (6, 6), dtype=Axes
    title: str,
    x_label: str,
    y_label: str,
    title_formatter: Callable[[int], str],
) -> None:
    for i in range(6):
        ax[i].set_title(
            title_formatter(i + 1),
            fontsize=10,
            pad=4,
        )
    fig.supxlabel(x_label)
    fig.supylabel(y_label)
    fig.suptitle(title)
    
    fig.set_constrained_layout(True) #type: ignore

def show_6x1(
    fig: Figure,
    ax: np.ndarray,  # shape (6, 6), dtype=Axes
    x,
    Y,
    scatter: bool,
    color: str = 'b'
) -> None:
    # x -> (n,), Y -> (n, 6, 6)
    assert x.ndim == 1 and Y.ndim == 2
    assert Y.shape == (x.shape[0], 6)

    for i in range(6):
        if scatter:
            ax[i].scatter(
                x,
                Y[:, i],
                marker=".",
                s=30,
                facecolors="none",
                edgecolors=color,
                linewidths=1.0,
            )
        else:
            ax[i].plot(x, Y[:, i], color=color)
from __future__ import annotations

import click

from config import Config


@click.group()
@click.option("--config", "config_path", default="config.yml", show_default=True,
              help="Path to the YAML configuration file.")
@click.pass_context
def cli(ctx: click.Context, config_path: str) -> None:
    """Blackbeard — ship hydrodynamics and seakeeping simulation."""
    ctx.obj = Config.load(config_path)


@cli.command()
@click.pass_obj
def show(config: Config) -> None:
    """Build the configured hull and display its mesh."""
    from hull.build import build_body
    from viz.ship import show_body

    show_body(build_body(config))


@cli.command()
@click.pass_obj
def generate(config: Config) -> None:
    """Run the BEM solve and write the hydrodynamic coefficient CSVs."""
    from hydro.generate import generate_coefficients

    generate_coefficients(config)


@cli.command()
@click.pass_obj
def simulate(config: Config) -> None:
    """Run a time-domain seakeeping simulation and save the results."""
    from sim.simulation import Simulation

    results = Simulation.from_config(config).run()
    results.save(config["simulation"]["results_dir"])
    click.echo(f"Saved results to {config['simulation']['results_dir']}")


@cli.command("plot-coeffs")
@click.pass_obj
def plot_coeffs(config: Config) -> None:
    """Plot the hydrodynamic coefficients (added mass, damping, excitation)."""
    from hydro.ship import Ship
    from viz.coeffs import plot_coefficients

    plot_coefficients(
        Ship.from_config(config),
        n_interp=int(config["viz"]["coeffs"]["n_interp"]),
    )

if __name__ == "__main__":
    cli()

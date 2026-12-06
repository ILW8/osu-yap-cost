import argparse
import os

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


def plot_yap(time_points: list[float], data_points: dict[str, list[int]], title: str = "yapped words over time",
             output_path: str | None = None, show: bool = False) -> None:
    """Plots each caster's cumulative word count against time into the VOD (H:MM:SS)."""
    plt.figure(figsize=(16, 9))

    for name, counts in sorted(data_points.items(), key=lambda kv: kv[1][-1], reverse=True):
        plt.plot(time_points, counts, label=name)

    plt.grid()
    plt.title(title)
    plt.xlabel("time into VOD")
    plt.ylabel("words spoken")
    plt.gca().xaxis.set_major_formatter(
        FuncFormatter(lambda s, _: f"{int(s) // 3600}:{int(s) % 3600 // 60:02}:{int(s) % 60:02}"))
    plt.legend()

    if output_path is not None:
        plt.savefig(output_path, bbox_inches="tight")
        print(f"Saved plot to {output_path}")
    if show:
        plt.show()
    plt.close()


if __name__ == '__main__':
    from yap_cost import the_yap

    parser = argparse.ArgumentParser(description="Plot yap over time from existing data/<label>_* files")
    parser.add_argument("label", help="data label, e.g. owc_gf")
    parser.add_argument("--show", action="store_true", help="also open the plot in a window")
    args = parser.parse_args()

    xs, ys = the_yap(os.path.join("data", f"{args.label}_yap_transcript.json"),
                     os.path.join("data", f"{args.label}_diarization.txt"),
                     os.path.join("data", f"{args.label}_speakers.json"))
    plot_yap(xs, ys, title=f"{args.label}: yapped words over time",
             output_path=os.path.join("data", f"{args.label}_yap.png"), show=args.show)

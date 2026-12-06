import argparse
import os
from collections import defaultdict

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


def annotate_maps(maps: list[tuple[float, float, str]] | None) -> None:
    """Shades each map's play time on the current plot and labels it above the plot.
    :param maps: (start s, end s, label) for each map, e.g. from fetch_match.load_maps"""
    if not maps:
        return
    ax = plt.gca()
    # short labels fit across their band; long ones stand on end
    rotation = 90 if max(len(label) for _, _, label in maps) > 8 else 0
    for start, end, label in maps:
        ax.axvspan(start, end, color="0.5", alpha=0.12, linewidth=0, zorder=0)
        ax.text((start + end) / 2, 1.01, label, transform=ax.get_xaxis_transform(),
                rotation=rotation, ha="center", va="bottom", fontsize=9)


def plot_title(title: str, maps) -> None:
    # with map labels above the plot, lift the title over the tallest label
    pad = 6.
    if maps:
        fig, ax = plt.gcf(), plt.gca()
        renderer = fig.canvas.get_renderer()
        tallest = max(t.get_window_extent(renderer).height for t in ax.texts)
        pad += tallest * 72 / fig.dpi + 4
    plt.title(title, pad=pad)


def plot_yap(time_points: list[float], data_points: dict[str, list[int]], title: str = "yapped words over time",
             output_path: str | None = None, show: bool = False, dpi: int = 200, maps=None) -> None:
    """Plots each caster's cumulative word count against time into the VOD (H:MM:SS).
    The saved PNG is 16x9 inches at `dpi` (200 gives about 3200x1800 pixels).
    :param maps: optional (start s, end s, label) for each map, shaded and labelled on the plot"""
    plt.figure(figsize=(16, 9))

    for name, counts in sorted(data_points.items(), key=lambda kv: kv[1][-1], reverse=True):
        plt.plot(time_points, counts, label=name)

    plt.grid()
    annotate_maps(maps)
    plot_title(title, maps)
    plt.xlabel("time into VOD")
    plt.ylabel("words spoken")
    plt.gca().xaxis.set_major_formatter(
        FuncFormatter(lambda s, _: f"{int(s) // 3600}:{int(s) % 3600 // 60:02}:{int(s) % 60:02}"))
    plt.legend()

    if output_path is not None:
        plt.savefig(output_path, bbox_inches="tight", dpi=dpi)
        print(f"Saved plot to {output_path}")
    if show:
        plt.show()
    plt.close()


def speaking_rate(segments: list[dict], speakers_map: dict[str, str], window: float = 60., group: int = 6):
    """
    Words per second of actual speaking time, overall and as a spread per time window.
    The spread comes from cutting each segment into runs of `group` consecutive words and timing each run
    from its first word's start to its last word's end, so it needs the word timestamps
    that transcribe_nemotron.py keeps in each segment's "words".
    :param segments: {"start", "end", "speaker", "text", "words": [[start, end, word], ...]} dicts
    :param speakers_map: speaker id -> caster name; only named casters are included
    :param window: length of the windows for the rate over time, seconds
    :return: ({caster: (words, speaking seconds)}, {caster: {window start s: [words per second of each run]}})
    """
    totals = {}
    samples = {}
    for caster in sorted(set(speakers_map.values())):
        own = [s for s in segments if speakers_map.get(s["speaker"]) == caster and s["end"] > s["start"]]
        totals[caster] = (sum(len(s["text"].split()) for s in own), sum(s["end"] - s["start"] for s in own))
        bins = defaultdict(list)
        for s in own:
            words = s["words"]
            for i in range(0, len(words) - group + 1, group):
                run = words[i:i + group]
                if run[-1][1] > run[0][0]:
                    bins[int(run[0][0] // window) * window].append(group / (run[-1][1] - run[0][0]))
        samples[caster] = dict(bins)
    return totals, samples


def plot_speaking_rate(totals, samples, title: str = "words per second while speaking",
                       window: float = 60., output_path: str | None = None, show: bool = False, dpi: int = 200,
                       maps=None, low: float = 5., high: float = 95., min_samples: int = 3) -> None:
    """
    Plots each caster's speaking rate per window as boxes: the box spans the `low` to `high` percentile
    (by default the middle 90% of the runs), the line in it is the median, the whiskers are the min and max.
    Windows with fewer than `min_samples` runs are left out. A thin line joins each caster's medians,
    and their overall rate is a dashed line. `maps` as for plot_yap.
    """
    # one box per caster per window, so make the figure wider the more windows there are
    span = max(max(b, default=0) for b in samples.values()) / window
    plt.figure(figsize=(max(16., span * 0.22), 9))
    # most words first, the same order (and so colours) as the other graphs
    casters = sorted(samples, key=lambda c: -totals[c][0])
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    width = window * 0.8 / len(casters)
    handles = []
    for k, caster in enumerate(casters):
        colour = colours[k % len(colours)]
        stats, positions = [], []
        for start, rates in sorted(samples[caster].items()):
            if len(rates) < min_samples:
                continue
            lo, med, hi = np.percentile(rates, [low, 50, high])
            stats.append({"med": med, "q1": lo, "q3": hi, "whislo": min(rates), "whishi": max(rates), "fliers": []})
            # casters side by side within each window
            positions.append(start + window * 0.1 + (k + .5) * width)
        plt.gca().bxp(stats, positions=positions, widths=width * 0.9, patch_artist=True, manage_ticks=False,
                      boxprops={"facecolor": colour, "edgecolor": colour, "alpha": 0.3, "linewidth": 0.6},
                      medianprops={"color": colour, "linewidth": 2},
                      whiskerprops={"color": colour, "linewidth": 0.6}, capprops={"color": colour, "linewidth": 0.6})
        plt.plot(positions, [st["med"] for st in stats], color=colour, linewidth=1, alpha=0.8)
        words, seconds = totals[caster]
        plt.axhline(words / seconds, color=colour, linestyle="--", linewidth=1)
        handles.append(Patch(facecolor=colour, edgecolor=colour, alpha=0.3, label=caster))

    plt.grid(alpha=0.5)
    annotate_maps(maps)
    plot_title(title, maps)
    plt.xlabel(f"time into VOD ({window / 60:g}-minute windows)")
    plt.ylabel("words per second of speaking time")
    plt.gca().xaxis.set_major_formatter(
        FuncFormatter(lambda s, _: f"{int(s) // 3600}:{int(s) % 3600 // 60:02}:{int(s) % 60:02}"))
    plt.legend(handles=handles)

    if output_path is not None:
        plt.savefig(output_path, bbox_inches="tight", dpi=dpi)
        print(f"Saved plot to {output_path}")
    if show:
        plt.show()
    plt.close()


def words_per_second(segments: list[dict], speakers_map: dict[str, str], window: float = 60.):
    """
    Words per second of VOD time (not just speaking time): the words each caster starts in each window,
    divided by the window length. Uses each word's own timestamp ("words" in the segments).
    :return: ({caster: overall rate from the first to the last caster word}, {caster: {window start s: rate}})
    """
    starts = defaultdict(list)
    for s in segments:
        caster = speakers_map.get(s["speaker"])
        if caster is not None:
            starts[caster].extend(w[0] for w in s["words"])
    first = min(min(v) for v in starts.values())
    last = max(max(v) for v in starts.values())
    overall, per_window = {}, {}
    for caster, times in sorted(starts.items()):
        overall[caster] = len(times) / (last - first)
        bins = defaultdict(int)
        for t in times:
            bins[int(t // window) * window] += 1
        # windows from the first to the last caster word, with 0 where the caster said nothing
        per_window[caster] = {w: bins.get(w, 0) / window
                              for w in np.arange(int(first // window) * window, last, window)}
    return overall, per_window


def plot_words_per_second(overall, per_window, title: str = "words per second",
                          window: float = 60., output_path: str | None = None, show: bool = False, dpi: int = 200,
                          maps=None, sigma: float = 30.) -> None:
    """Plots each caster's words per second of VOD time: a thick line for a Gaussian-weighted average with a
    standard deviation of `sigma` seconds, a thin line per window (for windows of 30 s or more; shorter ones are
    mostly noise), and their overall rate as a dashed line. `maps` as for plot_yap.
    A Gaussian rather than an exponential average: its weights die out within a few sigma, so a caster's silence
    shows as a flat zero instead of long exponential tails on both sides."""
    reach = int(np.ceil(4 * sigma / window))
    offsets = np.arange(-reach, reach + 1) * window  # an odd number of taps, centred on 0
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)

    def smooth(values):
        # dividing by the kernel weight that falls inside the data keeps the ends from sagging towards 0
        return np.convolve(values, kernel, "same") / np.convolve(np.ones_like(values), kernel, "same")

    minutes = max(max(b, default=0) for b in per_window.values()) / 60
    plt.figure(figsize=(max(16., minutes * 0.22), 9))
    casters = sorted(per_window, key=lambda c: -overall[c])
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k, caster in enumerate(casters):
        colour = colours[k % len(colours)]
        starts, rates = zip(*sorted(per_window[caster].items()))
        centres = [s + window / 2 for s in starts]
        rolling = smooth(np.array(rates))
        if window >= 30:
            plt.plot(centres, rates, color=colour, linewidth=0.8, alpha=0.35, marker="o", markersize=2.5)
        plt.plot(centres, rolling, color=colour, linewidth=2.5, label=caster)
        plt.axhline(overall[caster], color=colour, linestyle="--", linewidth=1)

    plt.grid(alpha=0.5)
    annotate_maps(maps)
    plot_title(title, maps)
    plt.xlabel("time into VOD")
    plt.ylabel("words per second")
    plt.gca().xaxis.set_major_formatter(
        FuncFormatter(lambda s, _: f"{int(s) // 3600}:{int(s) % 3600 // 60:02}:{int(s) % 60:02}"))
    plt.legend()

    if output_path is not None:
        plt.savefig(output_path, bbox_inches="tight", dpi=dpi)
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

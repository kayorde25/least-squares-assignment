"""Bokeh visualisation of training data, chosen ideal functions and test points."""

import math

from bokeh.io import output_file, save
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource, HoverTool, Range1d
from bokeh.plotting import figure


def create_plots(train_df, ideal_df, test_df, results_df, best_matches,
                 out_path="results.html"):
    """Draw one panel per training function and save them as an HTML file.

    Each panel shows the training data, its chosen ideal function, the
    tolerance band (ideal function +/- largest training deviation x sqrt(2)),
    the test points mapped to that function, and all unmapped test points.
    The y-axis is zoomed to the ideal function; far-away unmapped points
    are still drawn and can be reached with the zoom tools.

    :param train_df: training data (x, y1..y4).
    :param ideal_df: ideal functions (x, y1..y50).
    :param test_df: all test points (x, y).
    :param results_df: mapped test points (x, y, delta_y, ideal_function).
    :param best_matches: output of FunctionSelector.select_best_fits.
    :param out_path: name of the HTML file to write.
    :return: the path of the saved file.
    """
    mapped_keys = set(zip(results_df["x"].round(1), results_df["y"]))
    unmapped = test_df[[(round(x, 1), y) not in mapped_keys
                        for x, y in zip(test_df["x"], test_df["y"])]]

    panels = []
    for train_col, info in best_matches.items():
        name = info["ideal_function"]
        threshold = info["max_deviation"] * math.sqrt(2)
        ideal_y = ideal_df[name]

        p = figure(title=f"Training {train_col} and ideal function {name}",
                   x_axis_label="x", y_axis_label="y",
                   width=520, height=420,
                   tools="pan,wheel_zoom,box_zoom,reset,save")

        p.varea(x=ideal_df["x"], y1=ideal_y - threshold,
                y2=ideal_y + threshold, fill_alpha=0.25,
                fill_color="orange", legend_label="Tolerance band")
        p.scatter(train_df["x"], train_df[train_col], size=3,
                  color="steelblue", alpha=0.5,
                  legend_label=f"Training {train_col}")
        p.line(ideal_df["x"], ideal_y, color="black", line_width=1.5,
               legend_label=f"Ideal {name}")

        mine = results_df[results_df["ideal_function"] == name]
        mapped_glyph = p.scatter("x", "y", source=ColumnDataSource(mine),
                                 size=8, marker="triangle", color="green",
                                 legend_label="Mapped test point")
        p.add_tools(HoverTool(renderers=[mapped_glyph],
                              tooltips=[("x", "@x"), ("y", "@y"),
                                        ("deviation", "@delta_y{0.000}")]))

        p.scatter(unmapped["x"], unmapped["y"], size=7, marker="x",
                  color="red", legend_label="Unmapped test point")

        pad = max(0.15 * (ideal_y.max() - ideal_y.min()), 10 * threshold)
        p.y_range = Range1d(ideal_y.min() - pad, ideal_y.max() + pad)

        legend = p.legend[0]
        legend.ncols = 3
        legend.label_text_font_size = "9pt"
        legend.click_policy = "hide"
        p.add_layout(legend, "below")
        panels.append(p)

    output_file(out_path, title="DLMDSPWP01 results")
    save(gridplot(panels, ncols=2))
    print(f"Plots saved to {out_path}")
    return out_path
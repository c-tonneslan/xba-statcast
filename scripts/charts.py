"""Charts for the xBA writeup.

  - calibration.png     calibration curves for all three models
  - importance.png      xgb feature importance
  - launch_grid.png     hit probability heatmap over (launch_speed, launch_angle)
  - luck_table.png      top "luckiest" and "unluckiest" hitters by BA - xBA
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def calibration_chart(report, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="perfect")
    colors = {"xgb": "#0a84ff", "rf": "#34c759", "logit": "#ff8c00"}
    labels = {"xgb": "xgboost", "rf": "random forest", "logit": "logistic"}
    for k in ["xgb", "rf", "logit"]:
        c = report["calibration"][k]
        ax.plot(c["pred"], c["true"], marker="o", ms=4, color=colors[k], label=labels[k])
    ax.set_xlabel("predicted P(hit)")
    ax.set_ylabel("empirical hit rate")
    ax.set_title("calibration on held-out batted balls")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"  wrote {out_path}")


def importance_chart(report, out_path):
    fi = report["feature_importance"]
    names = [f["feature"] for f in fi][::-1]
    vals = [f["importance"] for f in fi][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(names, vals, color="#0a84ff", alpha=0.85)
    ax.set_xlabel("importance")
    ax.set_title("xgboost feature importance")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9, color="#444")
    ax.set_xlim(0, max(vals) * 1.18)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"  wrote {out_path}")


def launch_grid(out_path, model_path="models/xgboost.json"):
    """Heatmap of model xBA over the launch_speed x launch_angle plane.

    Pull angle pinned at 0 (straight away), right-handed batter.
    """
    clf = xgb.XGBClassifier()
    clf.load_model(model_path)
    speeds = np.linspace(50, 115, 80)
    angles = np.linspace(-30, 60, 80)
    ss, aa = np.meshgrid(speeds, angles)
    flat = np.column_stack([ss.ravel(), aa.ravel(),
                            np.zeros(ss.size), np.zeros(ss.size)])
    p = clf.predict_proba(flat)[:, 1].reshape(ss.shape)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(p, origin="lower", extent=[50, 115, -30, 60],
                   aspect="auto", cmap="viridis", vmin=0, vmax=1)
    cs = ax.contour(ss, aa, p, levels=[0.1, 0.3, 0.5, 0.7, 0.9],
                    colors="white", linewidths=0.8, alpha=0.7)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    ax.set_xlabel("launch speed (mph)")
    ax.set_ylabel("launch angle (deg)")
    ax.set_title("xBA over the launch_speed x launch_angle plane")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("P(hit)")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"  wrote {out_path}")


def luck_table(out_path, min_bip=200):
    df = pd.read_parquet("models/test_predictions.parquet")
    g = df.groupby("batter_name").agg(
        bip=("is_hit", "size"),
        ba=("is_hit", "mean"),
        xba=("xba", "mean"),
    )
    g["luck"] = g["ba"] - g["xba"]
    g = g[g["bip"] >= min_bip].sort_values("luck", ascending=False)

    top = g.head(10).reset_index()
    bot = g.tail(10).reset_index().iloc[::-1]

    def fmt(d, title, color):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.axis("off")
        ax.set_title(title, loc="left", fontweight="bold")
        rows = [[r["batter_name"], f"{r['bip']:.0f}", f"{r['ba']:.3f}",
                 f"{r['xba']:.3f}", f"{r['luck']:+.3f}"] for _, r in d.iterrows()]
        table = ax.table(
            cellText=rows,
            colLabels=["hitter", "BIP", "BA", "xBA", "BA - xBA"],
            cellLoc="left",
            colLoc="left",
            loc="upper left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.4)
        for j in range(5):
            cell = table[(0, j)]
            cell.set_facecolor(color)
            cell.set_text_props(color="white", fontweight="bold")
        for i in range(1, len(rows) + 1):
            for j in range(5):
                table[(i, j)].set_edgecolor("#e5e5e5")
        fig.tight_layout()
        return fig

    fig1 = fmt(top, "luckiest hitters (BA - xBA, 2022 to date, min 200 BIP)", "#34c759")
    fig1.savefig(out_path.replace(".png", "_lucky.png"))
    print(f"  wrote {out_path.replace('.png', '_lucky.png')}")

    fig2 = fmt(bot, "unluckiest hitters (BA - xBA, 2022 to date, min 200 BIP)", "#ff3b30")
    fig2.savefig(out_path.replace(".png", "_unlucky.png"))
    print(f"  wrote {out_path.replace('.png', '_unlucky.png')}")


def luck_scatter(out_path, min_bip=200):
    df = pd.read_parquet("models/test_predictions.parquet")
    g = df.groupby("batter_name").agg(
        bip=("is_hit", "size"),
        ba=("is_hit", "mean"),
        xba=("xba", "mean"),
    )
    g = g[g["bip"] >= min_bip]
    g["luck"] = g["ba"] - g["xba"]

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(g["xba"], g["ba"], s=g["bip"] / 4, alpha=0.35, color="#0a84ff",
               edgecolor="white", linewidth=0.5)
    lim = [min(g["xba"].min(), g["ba"].min()) - 0.02,
           max(g["xba"].max(), g["ba"].max()) + 0.02]
    ax.plot(lim, lim, "k--", alpha=0.5, label="BA = xBA")
    # label the most extreme dots
    extremes = pd.concat([g.nlargest(5, "luck"), g.nsmallest(5, "luck")])
    for name, r in extremes.iterrows():
        ax.annotate(name.split(",")[0], (r["xba"], r["ba"]),
                    fontsize=7.5, xytext=(4, 4), textcoords="offset points",
                    color="#333")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("xBA on contact (model)")
    ax.set_ylabel("BA on contact (actual)")
    ax.set_title("BA vs xBA on balls in play (2022, min 200 BIP)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"  wrote {out_path}")


def main():
    os.makedirs("charts", exist_ok=True)
    with open("models/report.json") as f:
        report = json.load(f)
    calibration_chart(report, "charts/calibration.png")
    importance_chart(report, "charts/importance.png")
    launch_grid("charts/launch_grid.png")
    luck_table("charts/luck.png")
    luck_scatter("charts/luck_scatter.png")


if __name__ == "__main__":
    main()

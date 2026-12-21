"""One look for every figure (light background, fixed colour per method, never cycled)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"no_filter": "#8a8a8a", "notch_lowpass": "#f47230", "cnn_ae_d2": "#b3b3b3", "cnn_ae": "#00b894", "bigru": "#f2a600",
         "transformer_nofreq": "#ee7fac", "transformer_nofault": "#6a4ce2", "transformer": "#257de0",
         "cnn_ae_meanfix": "#0b6e5a", "bigru_meanfix": "#9c6b00", "transformer_meanfix": "#6a4ce2", "clean": "#191919"}
LABEL = {"no_filter": "No filter (corrupted)", "notch_lowpass": "Notch + low-pass", "cnn_ae_d2": "CNN AE (D2, MSE only)", "cnn_ae": "CNN AE",
         "bigru": "BiGRU", "transformer_nofreq": "Transformer, no freq. loss",
         "transformer_nofault": "Transformer, no Fault head", "transformer": "Transformer (3 seeds)",
         "cnn_ae_meanfix": "CNN AE + mean fix (diagnostic)", "bigru_meanfix": "BiGRU + mean fix (diagnostic)", "transformer_meanfix": "Transformer + mean fix (diagnostic)",
         "clean": "Clean (target)"}
ORDER = ["no_filter", "notch_lowpass", "cnn_ae_d2", "cnn_ae", "bigru", "transformer_nofreq", "transformer_nofault", "transformer", "cnn_ae_meanfix", "bigru_meanfix", "transformer_meanfix", "clean"]


def setup():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
                         "savefig.dpi": 160, "savefig.bbox": "tight"})
    return plt


def order(models):
    return sorted(models, key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER))

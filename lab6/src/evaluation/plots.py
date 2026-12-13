import matplotlib.pyplot as plt
from src.config import ROOT


def save_plots(actual, prediction):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].scatter(actual, prediction, s=15, alpha=0.7, color="#117e82")
    limits = [actual.min(), actual.max()]
    axes[0].plot(limits, limits, "--", color="#c55e39")
    axes[0].set(xlabel="Фактична ціна, USD", ylabel="Прогноз, USD", title="Тестові будинки")
    axes[1].hist(actual - prediction, bins=25, color="#117e82", edgecolor="white")
    axes[1].set(xlabel="Фактична ціна − прогноз, USD", ylabel="Кількість", title="Залишки")
    fig.savefig(ROOT / "docs/results.png", dpi=160)
    plt.close(fig)

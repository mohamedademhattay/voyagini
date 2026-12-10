"""Tracé des matrices de confusion (Matplotlib + Seaborn)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion(y_true, y_pred, labels, title, path, figsize=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n = len(labels)
    fig, ax = plt.subplots(figsize=figsize or (max(5, 0.55 * n + 2.5), max(4, 0.5 * n + 2)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels,
                ax=ax, annot_kws={"size": 8 if n > 12 else 10}, linewidths=0.5, linecolor="#eeeeee")
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(title, fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8 if n > 12 else 9); plt.yticks(rotation=0, fontsize=8 if n > 12 else 9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return cm

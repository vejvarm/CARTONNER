import re
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT_ROOT = Path(__file__).parent.joinpath("stats_CARTON").resolve()
OUT_ROOT.mkdir(parents=True, exist_ok=True)
print(f"Output root directory: {OUT_ROOT}")

# ---- config ----
LOG_PATH = "/media/freya/kubuntu-data/PycharmProjects/CARTONNER/experiments/snapshots/logs/CARTON__train_multitask.log"  # path to your log file
XLSX_PATH = OUT_ROOT.joinpath("training_metrics.xlsx")
TRAIN_PLOT_PATH = OUT_ROOT.joinpath("train_loss.png")
VAL_PLOT_PATH = OUT_ROOT.joinpath("val_loss.png")
VAL_LOSS_SUBPLOTS_PATH = OUT_ROOT.joinpath("val_losses_components.png")
VAL_ACC_SUBPLOTS_PATH = OUT_ROOT.joinpath("val_accs_components.png")
# ----------------

ts_re = re.compile(r'^(\d+/\d+/\d+ \d+:\d+:\d+ [AP]M)')


def parse_timestamp(line: str):
    """Parse timestamp at beginning of line, return pandas.Timestamp or None."""
    m = ts_re.match(line)
    if m:
        return pd.to_datetime(m.group(1), format="%d/%m/%Y %I:%M:%S %p")
    return None


def parse_kv_pairs(s: str, suffix: str):
    """
    Parse things like 'logical_form: 0.0302 | predicate_pointer: 0.0683'
    into a dict, with keys like 'logical_form_<suffix>'.
    """
    pairs = re.findall(r'([\w_]+):\s*([0-9.]+)', s)
    return {f"{k}_{suffix}": float(v) for k, v in pairs}


def parse_log(text: str):
    train_records = []
    val_records = []

    current_epoch = None
    val_loss_dict = None
    val_acc_dict = None
    val_index = -1

    for line in text.splitlines():
        # ---- Train line ----
        m_train = re.search(r'INFO\s+(\d+): Train loss:\s*([0-9.]+)', line)
        if m_train:
            epoch = int(m_train.group(1))
            loss = float(m_train.group(2))
            ts = parse_timestamp(line)
            current_epoch = epoch
            train_records.append(
                {
                    "epoch": epoch,
                    "timestamp": ts,
                    "train_loss": loss,
                }
            )
            continue

        # ---- Validation detailed loss line ----
        if "Loss::" in line:
            _, _, rest = line.partition("Loss::")
            val_loss_dict = parse_kv_pairs(rest, "val")

        # ---- Validation detailed accuracy line ----
        if "Accuracy::" in line:
            _, _, rest = line.partition("Accuracy::")
            val_acc_dict = parse_kv_pairs(rest, "acc")

        # ---- TOTAL validation line -> finalize one validation record ----
        if "TOTAL Loss:" in line:
            ts = parse_timestamp(line)
            m_tot = re.search(
                r'TOTAL Loss:\s*([0-9.]+)\s*\|\s*TOTAL Acc:\s*([0-9.]+)', line
            )
            if m_tot:
                total_loss = float(m_tot.group(1))
                total_acc = float(m_tot.group(2))
            else:
                total_loss = total_acc = None

            val_index += 1
            record = {
                "val_index": val_index,
                # may be None for the very first validation before any epoch
                "epoch": current_epoch,
                "timestamp": ts,
                "total_loss": total_loss,
                "total_acc": total_acc,
            }
            if val_loss_dict:
                record.update(val_loss_dict)
            if val_acc_dict:
                record.update(val_acc_dict)

            val_records.append(record)
            val_loss_dict = None
            val_acc_dict = None

    train_df = pd.DataFrame(train_records).sort_values("epoch")
    val_df = pd.DataFrame(val_records).sort_values("val_index")
    return train_df, val_df


def main():
    # ---- read log ----
    text = Path(LOG_PATH).read_text(encoding="utf-8")

    # ---- parse ----
    train_df, val_df = parse_log(text)

    # ---- prepare validation dataframe for Excel with requested columns ----
    val_df_export = val_df.copy()

    # epoch (val) is just the sequential index of validations
    if "val_index" in val_df_export.columns:
        val_df_export["epoch (val)"] = val_df_export["val_index"]

    # Rename columns to your preferred names
    rename_dict = {
        "total_loss": "Loss",
        "total_acc": "Acc",
        "logical_form_val": "LF_val",
        "predicate_pointer_val": "predP_val",
        "type_pointer_val": "typeP_val",
        "entity_pointer_val": "entityP_val",
        "logical_form_acc": "LF_acc",
        "predicate_pointer_acc": "predP_acc",
        "type_pointer_acc": "typeP_acc",
    }
    val_df_export = val_df_export.rename(columns=rename_dict)

    # Column order you requested
    desired_cols = [
        "epoch",
        "epoch (val)",
        "timestamp",
        "Loss",
        "Acc",
        "LF_val",
        "predP_val",
        "typeP_val",
        "entityP_val",
        "LF_acc",
        "predP_acc",
        "typeP_acc",
    ]
    # Keep only those that actually exist (for robustness)
    existing_cols = [c for c in desired_cols if c in val_df_export.columns]
    val_df_export = val_df_export[existing_cols]

    # ---- save to Excel ----
    with pd.ExcelWriter(XLSX_PATH) as writer:
        train_df.to_excel(writer, sheet_name="train", index=False)
        val_df_export.to_excel(writer, sheet_name="validation", index=False)

    print(f"Saved metrics to {XLSX_PATH}")

    # ---- plots (separate train & val) ----
    if not train_df.empty:
        plt.figure()
        plt.plot(train_df["epoch"], train_df["train_loss"])
        plt.xlabel("Epoch")
        plt.ylabel("Train loss")
        plt.title("Train loss vs epoch")
        plt.grid(True)
        plt.savefig(TRAIN_PLOT_PATH, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved train loss plot to {TRAIN_PLOT_PATH}")

    if not val_df.empty:
        # ignore validation entries without epoch (e.g. first warmup val)
        val_plot_df = val_df.dropna(subset=["epoch"])
        if not val_plot_df.empty:
            # --- single total loss plot (old one, kept) ---
            plt.figure()
            plt.plot(val_plot_df["epoch"], val_plot_df["total_loss"])
            plt.xlabel("Epoch")
            plt.ylabel("Validation total loss")
            plt.title("Validation total loss vs epoch")
            plt.grid(True)
            plt.savefig(VAL_PLOT_PATH, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"Saved validation loss plot to {VAL_PLOT_PATH}")

            # --- NEW: subplots for individual validation losses ---
            loss_metrics = [
                ("TOTAL loss", "total_loss"),
                ("LF_val", "logical_form_val"),
                ("predP_val", "predicate_pointer_val"),
                ("typeP_val", "type_pointer_val"),
                ("entityP_val", "entity_pointer_val"),
            ]

            fig, axes = plt.subplots(len(loss_metrics), 1, sharex=True, figsize=(7, 10))
            for ax, (label, col) in zip(axes, loss_metrics):
                if col in val_plot_df.columns:
                    ax.plot(val_plot_df["epoch"], val_plot_df[col])
                    ax.set_ylabel(label)
                    ax.grid(True)
            axes[-1].set_xlabel("Epoch")
            fig.suptitle("Validation losses (per component)")
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(VAL_LOSS_SUBPLOTS_PATH, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved validation component loss subplots to {VAL_LOSS_SUBPLOTS_PATH}")

            # --- NEW: subplots for validation accuracies ---
            acc_metrics = [
                ("TOTAL acc", "total_acc"),
                ("LF_acc", "logical_form_acc"),
                ("predP_acc", "predicate_pointer_acc"),
                ("typeP_acc", "type_pointer_acc"),
            ]

            fig, axes = plt.subplots(len(acc_metrics), 1, sharex=True, figsize=(7, 8))
            for ax, (label, col) in zip(axes, acc_metrics):
                if col in val_plot_df.columns:
                    ax.plot(val_plot_df["epoch"], val_plot_df[col])
                    ax.set_ylabel(label)
                    ax.grid(True)
            axes[-1].set_xlabel("Epoch")
            fig.suptitle("Validation accuracies (per component)")
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(VAL_ACC_SUBPLOTS_PATH, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved validation component accuracy subplots to {VAL_ACC_SUBPLOTS_PATH}")


if __name__ == "__main__":
    main()

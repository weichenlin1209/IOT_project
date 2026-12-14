"""Cross-platform chart exporter (Windows / Linux) for dataset stats and eval metrics."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt

from .. import core_utils

_THEMES = {
    "dark": {
        "bg": "#111111",
        "panel": "#1B1B1B",
        "text": "#EBEBEC",
        "muted": "#A0A0A0",
        "grid": "#333333",
        "palette": ["#4AA4FF", "#2CC985", "#E0C030", "#FF5A9B", "#A78BFA"],
        "accent": "#2CC985",
        "warn": "#E0C030",
        "danger": "#D83C3C",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F7F8FA",
        "text": "#1F2937",
        "muted": "#6B7280",
        "grid": "#E5E7EB",
        "palette": ["#2563EB", "#059669", "#D97706", "#DB2777", "#7C3AED"],
        "accent": "#059669",
        "warn": "#D97706",
        "danger": "#DC2626",
    },
}

_LABELS = {
    "zh-tw": {
        "funnel_title": "爬蟲篩選漏斗與資料品質分布",
        "funnel_x": "影片數量",
        "q_total": "佇列總數",
        "h_total": "已審查歷史總數",
        "q_success": "成功採集",
        "q_no_chap": "略過: 章節不足",
        "q_no_sub": "略過: 無人工英字",
        "q_len": "略過: 時長不符",
        "q_live": "略過: 直播/未知",
        "q_fmt": "略過: 字幕格式",
        "q_err": "錯誤",
        "q_pending": "待採集 (佇列中)",
        "q_skip_other": "略過: 其他",
        "dist_title": "合格資料集特徵分布",
        "dur_title": "影片時長分布 (分鐘)",
        "chap_title": "每部影片章節數分布",
        "chunk_title": "每部影片切塊數分布",
        "pn_title": "正 / 負樣本切塊分布",
        "pos_lbl": "正樣本 (含章節)",
        "neg_lbl": "負樣本 (None)",
        "count_y": "影片數 / 樣本數",
        "train_title": "模型訓練與驗證收斂曲線",
        "train_loss": "Training Loss",
        "eval_loss": "Eval Loss",
        "lr_lbl": "Learning Rate",
        "step_x": "訓練步數 (Step)",
        "loss_y": "Loss",
        "epoch_sub": "各 Epoch 訓練與驗證對照 (Overfitting Gap)",
        "epoch_x": "Epoch",
        "cv_title": "交叉驗證 / 多組訓練收斂與穩定性對比",
        "cv_curve_sub": "各組 Eval Loss 曲線與 Mean ± Std",
        "cv_bar_sub": "各組 Best Eval vs Final Train Loss",
        "progress_x": "訓練進度 (%)",
        "best_eval": "Best Eval Loss",
        "final_train": "Final Train Loss",

        "cmp_title": "模型核心能力總覽對比",
        "score_y": "分數 (%)",
        "m_tiou": "Mean tIoU",
        "m_wd": "1 - WindowDiff",
        "m_f15": "F1 @ ±15s",
        "m_rouge": "ROUGE-L",
        "m_fmt": "格式遵循率",
        "timing_title": "時間精度、容錯敏感度與切點誤差分布",
        "tol_sub": "容錯範圍 F1 曲線 (±5s ~ ±30s)",
        "tiou_sub": "tIoU 門檻 Recall 曲線",
        "off_sub": "配對切點誤差分布 (秒)",
        "sec_y": "時間誤差 (秒)",
        "struct_title": "結構穩定性、章節密度與標題品質",
        "dens_sub": "真實 vs 預測章節密度 (每 10 分鐘)",
        "gt_dens_x": "真實章節密度 (章/10分)",
        "pred_dens_y": "預測章節密度 (章/10分)",
        "title_sub": "標題品質與幻覺指標",
        "copy_rate": "字幕照抄率 (↓)",
        "gen_rate": "空洞標題率 (↓)",
        "oow_rate": "超窗幻覺率 (↓)",
        "deg_rate": "退化失敗率 (↓)",
        "case_title": "個案時間軸對照",
        "time_x": "影片時間 (MM:SS)",
        "gt_track": "Ground Truth",
        "no_data": "尚無足夠資料",
    },
    "en": {
        "funnel_title": "Crawler Filtering Funnel & Quality Breakdown",
        "funnel_x": "Video Count",
        "q_total": "Queue Total",
        "h_total": "Reviewed Total",
        "q_success": "Collected",
        "q_no_chap": "Skip: Few Chapters",
        "q_no_sub": "Skip: No Human EN Sub",
        "q_len": "Skip: Duration",
        "q_live": "Skip: Live/Unknown",
        "q_fmt": "Skip: Sub Format",
        "q_err": "Errors",
        "q_pending": "Pending in Queue",
        "q_skip_other": "Skip: Other",
        "dist_title": "Collected Dataset Feature Distributions",
        "dur_title": "Video Duration (min)",
        "chap_title": "Chapters per Video",
        "chunk_title": "Chunks per Video",
        "pn_title": "Positive vs Negative Chunks",
        "pos_lbl": "Positive (Chapter)",
        "neg_lbl": "Negative (None)",
        "count_y": "Count",
        "train_title": "Training & Validation Convergence Curves",
        "train_loss": "Training Loss",
        "eval_loss": "Eval Loss",
        "lr_lbl": "Learning Rate",
        "step_x": "Step",
        "loss_y": "Loss",
        "epoch_sub": "Epoch Train vs Eval Loss (Overfitting Gap)",
        "epoch_x": "Epoch",
        "cv_title": "Cross-Validation / Multi-Run Convergence Comparison",
        "cv_curve_sub": "Eval Loss Curves & Mean ± Std",
        "cv_bar_sub": "Best Eval vs Final Train Loss",
        "progress_x": "Training Progress (%)",
        "best_eval": "Best Eval Loss",
        "final_train": "Final Train Loss",

        "cmp_title": "Overall Model Evaluation Comparison",
        "score_y": "Score (%)",
        "m_tiou": "Mean tIoU",
        "m_wd": "1 - WindowDiff",
        "m_f15": "F1 @ ±15s",
        "m_rouge": "ROUGE-L",
        "m_fmt": "Format Compliance",
        "timing_title": "Temporal Tolerance, tIoU Curves & Boundary Offsets",
        "tol_sub": "Boundary F1 vs Tolerance (±5s ~ ±30s)",
        "tiou_sub": "Recall vs tIoU Threshold",
        "off_sub": "Matched Boundary Offset (sec)",
        "sec_y": "Absolute Offset (sec)",
        "struct_title": "Segmentation Density & Algorithmic Title Quality",
        "dens_sub": "GT vs Predicted Density (per 10 min)",
        "gt_dens_x": "GT Density (chap/10m)",
        "pred_dens_y": "Pred Density (chap/10m)",
        "title_sub": "Title Quality & Failure Rates",
        "copy_rate": "Copy Rate (↓)",
        "gen_rate": "Generic Title (↓)",
        "oow_rate": "Out-of-Window (↓)",
        "deg_rate": "Degenerate (↓)",
        "case_title": "Timeline Comparison",
        "time_x": "Video Timestamp (MM:SS)",
        "gt_track": "Ground Truth",
        "no_data": "No data available",
    },
}


def get_font_candidates():
    """Return prioritized font list depending on OS."""
    if os.name == "nt":
        return [
            "Microsoft JhengHei", "Microsoft YaHei", "PMingLiU", "SimHei",
            "DejaVu Sans", "Arial",
        ]
    if sys.platform == "darwin":
        return [
            "PingFang TC", "Heiti TC", "Arial Unicode MS",
            "Noto Sans CJK TC", "DejaVu Sans", "Arial",
        ]
    return [
        "Noto Sans CJK TC", "Noto Sans TC", "Noto Serif CJK TC",
        "Noto Sans CJK JP", "Noto Sans CJK SC",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "AR PL UMing TW",
        "Droid Sans Fallback",
        "DejaVu Sans", "Arial",
    ]


def configure_plot_fonts(font_path="", lang="zh-tw"):
    """Detect Windows/Linux/macOS fonts safely and prevent tofu boxes."""
    chosen = []
    has_cjk = False
    cjk_markers = ("jhenghei", "yahei", "pmingliu", "simhei", "noto sans cjk", "noto sans tc", "noto serif cjk", "wenquanyi", "pingfang", "heiti", "ar pl", "droid sans fallback")

    if font_path and os.path.isfile(font_path):
        try:
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            f_name = prop.get_name()
            if f_name:
                chosen.append(f_name)
                has_cjk = True
        except Exception:
            pass

    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for cand in get_font_candidates():
        if cand in installed and cand not in chosen:
            chosen.append(cand)
            if any(marker in cand.lower() for marker in cjk_markers):
                has_cjk = True

    if not chosen:
        chosen = ["DejaVu Sans"]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False

    effective_lang = "en" if str(lang).lower().startswith("en") else "zh-tw"
    if effective_lang == "zh-tw" and not has_cjk:
        sys.stderr.write("[plotting] Warning: no CJK font detected; falling back to English chart labels.\n")
        effective_lang = "en"

    return {"fonts": chosen, "has_cjk": has_cjk, "lang": effective_lang}


def _apply_axis_style(ax, t):
    ax.set_facecolor(t["panel"])
    ax.tick_params(colors=t["text"])
    ax.xaxis.label.set_color(t["text"])
    ax.yaxis.label.set_color(t["text"])
    ax.title.set_color(t["text"])
    for spine in ax.spines.values():
        spine.set_color(t["grid"])
    ax.grid(True, linestyle="--", alpha=0.35, color=t["grid"])


def _save_fig(fig, out_path, t):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.patch.set_facecolor(t["bg"])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=t["bg"])
    plt.close(fig)
    return out_path


def _setup_ctx(theme, font_path, lang):
    info = configure_plot_fonts(font_path=font_path, lang=lang)
    t = _THEMES.get(theme, _THEMES["dark"])
    lbl = _LABELS[info["lang"]]
    return t, lbl


def _place_top_legend(ax, t, item_count, max_cols=3, fontsize=9):
    """Place legend above axes so 100% bar labels and multi-strategy bars never collide."""
    count = max(1, int(item_count))
    cols = min(max_cols, count)
    rows = (count + cols - 1) // cols
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=cols,
        facecolor=t["panel"],
        edgecolor=t["grid"],
        labelcolor=t["text"],
        fontsize=fontsize,
    )
    return 16 + 22 * rows


def _bar_label_fontsize(num_models):
    return 9 if num_models <= 2 else (7.5 if num_models == 3 else 6.5)


def plot_crawler_funnel(stats, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    funnel = stats.get("funnel") or {}

    q_total = int(funnel.get("queue_total", 0))
    h_total = int(funnel.get("history_total", 0))
    top_count = max(q_total, h_total)
    top_label = lbl["q_total"] if q_total >= h_total else lbl["h_total"]

    rows = [
        (top_label, top_count, t["palette"][0]),
        (lbl["q_no_chap"], int(funnel.get("skipped_no_chapters", 0)), t["warn"]),
        (lbl["q_no_sub"], int(funnel.get("skipped_no_en_subs", 0)), t["warn"]),
        (lbl["q_len"], int(funnel.get("skipped_length", 0)), t["muted"]),
        (lbl["q_live"], int(funnel.get("skipped_live", 0)), t["muted"]),
        (lbl["q_fmt"], int(funnel.get("skipped_no_format", 0)), t["muted"]),
        (lbl["q_err"], int(funnel.get("error", 0)), t["danger"]),
        (lbl["q_pending"], int(funnel.get("pending_in_queue", 0)), t["palette"][3]),
        (lbl["q_skip_other"], int(funnel.get("skipped_other", 0)), t["muted"]),
        (lbl["q_success"], int(funnel.get("success", 0)), t["accent"]),
    ]
    rows = [r for r in rows if r[1] > 0 or r[0] == lbl["q_success"]]
    rows.reverse()

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    _apply_axis_style(ax, t)

    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    bars = ax.barh(names, vals, color=colors, height=0.6)
    max_val = max(vals) if vals else 1
    base_denom = max(1, top_count, max_val)
    for bar, val in zip(bars, vals):
        pct = (val / base_denom) * 100.0
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:,} ({pct:.1f}%)",
            va="center",
            color=t["text"],
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlim(0, max_val * 1.24 if max_val > 0 else 10)
    ax.set_xlabel(lbl["funnel_x"])
    ax.set_title(lbl["funnel_title"], fontsize=14, fontweight="bold", pad=12)
    return _save_fig(fig, out_path, t)


def plot_dataset_distributions(stats, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.suptitle(lbl["dist_title"], fontsize=15, fontweight="bold", color=t["text"], y=0.98)

    panels = [
        (axes[0, 0], stats.get("durations_min") or [], lbl["dur_title"], t["palette"][0]),
        (axes[0, 1], stats.get("chapters_per_video") or [], lbl["chap_title"], t["palette"][1]),
        (axes[1, 0], stats.get("chunks_per_video") or [], lbl["chunk_title"], t["palette"][2]),
    ]
    for ax, arr, title, col in panels:
        _apply_axis_style(ax, t)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(lbl["count_y"])
        if arr:
            bins = min(20, max(5, len(set(int(round(x)) for x in arr))))
            ax.hist(arr, bins=bins, color=col, alpha=0.85, edgecolor=t["bg"])
        else:
            ax.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax.transAxes, color=t["muted"])

    ax_pn = axes[1, 1]
    _apply_axis_style(ax_pn, t)
    ax_pn.set_title(lbl["pn_title"], fontsize=11, fontweight="bold")
    pos_cnt = int(stats.get("pos_chunks", 0))
    neg_cnt = int(stats.get("neg_chunks", 0))
    if pos_cnt + neg_cnt > 0:
        bars = ax_pn.bar([lbl["pos_lbl"], lbl["neg_lbl"]], [pos_cnt, neg_cnt], color=[t["accent"], t["palette"][0]], width=0.5)
        ax_pn.set_ylabel(lbl["count_y"])
        for bar, val in zip(bars, [pos_cnt, neg_cnt]):
            ax_pn.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:,}", ha="center", va="bottom", color=t["text"], fontweight="bold")
    else:
        ax_pn.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax_pn.transAxes, color=t["muted"])

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    return _save_fig(fig, out_path, t)


def plot_training_curves(train_logs, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    train_steps = train_logs.get("train_steps") or []
    eval_steps = train_logs.get("eval_steps") or []
    epoch_summary = [
        item for item in (train_logs.get("epoch_summary") or [])
        if item.get("eval_loss") is not None and item.get("train_loss_last") is not None
    ]
    primary_name = str(train_logs.get("primary_run") or "").strip()
    title_text = f"{lbl['train_title']} ({primary_name})" if primary_name else lbl["train_title"]

    if epoch_summary:
        fig, (ax1, ax_ep) = plt.subplots(1, 2, figsize=(13.2, 5.0))
        fig.suptitle(title_text, fontsize=14, fontweight="bold", color=t["text"], y=0.98)
    else:
        fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
        ax_ep = None
        ax1.set_title(title_text, fontsize=14, fontweight="bold", pad=12)

    _apply_axis_style(ax1, t)
    ax1.set_xlabel(lbl["step_x"])
    ax1.set_ylabel(lbl["loss_y"])

    if not train_steps and not eval_steps:
        ax1.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax1.transAxes, color=t["muted"])
        return _save_fig(fig, out_path, t)

    lines = []
    top_ax = ax1
    if train_steps:
        xs = [item["step"] for item in train_steps]
        ys = [item["loss"] for item in train_steps]
        ln1 = ax1.plot(
            xs,
            ys,
            color=t["palette"][0],
            linewidth=2.0,
            marker="o" if len(xs) <= 2 else None,
            label=lbl["train_loss"],
        )
        lines.extend(ln1)

        lrs = [item.get("learning_rate", 0.0) for item in train_steps]
        if any(lr > 0.0 for lr in lrs):
            ax2 = ax1.twinx()
            top_ax = ax2
            ax2.grid(False)
            for spine in ax2.spines.values():
                spine.set_color(t["grid"])
            ax2.tick_params(colors=t["muted"])
            ax2.set_ylabel(lbl["lr_lbl"], color=t["muted"])
            ln3 = ax2.plot(xs, lrs, color=t["warn"], linestyle="--", alpha=0.65, linewidth=1.4, label=lbl["lr_lbl"])
            lines.extend(ln3)

    if eval_steps:
        exs = [item["step"] for item in eval_steps]
        eys = [item["eval_loss"] for item in eval_steps]
        ln2 = ax1.plot(exs, eys, color=t["accent"], marker="o", linewidth=2.2, label=lbl["eval_loss"])
        lines.extend(ln2)
        best_idx = min(range(len(eys)), key=lambda idx: eys[idx])
        ymin, ymax = ax1.get_ylim()
        yrange = max(1e-6, ymax - ymin)
        ax1.set_ylim(ymin, ymax + yrange * 0.14)
        y_off = -16 if eys[best_idx] > ymin + yrange * 0.78 else 10
        ax1.annotate(
            f"Best: {eys[best_idx]:.4f}",
            xy=(exs[best_idx], eys[best_idx]),
            xytext=(0, y_off),
            textcoords="offset points",
            ha="center",
            color=t["accent"],
            fontweight="bold",
        )

    if lines:
        leg = top_ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"])
        leg.set_zorder(10)

    if ax_ep is not None:
        _apply_axis_style(ax_ep, t)
        ax_ep.set_title(lbl["epoch_sub"], fontsize=11, fontweight="bold")
        ax_ep.set_xlabel(lbl["epoch_x"])
        ax_ep.set_ylabel(lbl["loss_y"])

        x_pos = list(range(len(epoch_summary)))
        train_vals = [float(item["train_loss_last"] if item["train_loss_last"] is not None else 0.0) for item in epoch_summary]
        eval_vals = [float(item["eval_loss"]) for item in epoch_summary]
        width = 0.34

        bars_tr = ax_ep.bar([x - width / 2.0 for x in x_pos], train_vals, width=width, color=t["palette"][0], label=lbl["train_loss"])
        bars_ev = ax_ep.bar([x + width / 2.0 for x in x_pos], eval_vals, width=width, color=t["accent"], label=lbl["eval_loss"])
        max_h = max(train_vals + eval_vals + [0.1])

        for idx, item in enumerate(epoch_summary):
            gap = item.get("generalization_gap")
            if gap is not None:
                top_y = max(train_vals[idx], eval_vals[idx])
                gap_color = t["danger"] if gap > 0.25 else t["text"]
                ax_ep.text(x_pos[idx], top_y + max_h * 0.03, f"Gap: {gap:+.3f}", ha="center", va="bottom", color=gap_color, fontsize=8.5, fontweight="bold")

        for bar, val in zip(list(bars_tr) + list(bars_ev), train_vals + eval_vals):
            if val > 0:
                ax_ep.text(bar.get_x() + bar.get_width() / 2.0, val * 0.5, f"{val:.2f}", ha="center", va="center", color="#FFFFFF", fontsize=8, fontweight="bold")

        ax_ep.set_xticks(x_pos)
        ax_ep.set_xticklabels([f"Ep {item['epoch']:g}" for item in epoch_summary])
        ax_ep.set_ylim(0, max_h * 1.22)
        ax_ep.legend(facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"], fontsize=9)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    return _save_fig(fig, out_path, t)

def plot_eval_metrics_comparison(eval_report, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    models = eval_report.get("models") or {}

    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    _apply_axis_style(ax, t)
    ax.set_title(lbl["cmp_title"], fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel(lbl["score_y"])

    valid_models = [(name, data["summary"]) for name, data in models.items() if data.get("summary", {}).get("video_count", 0) > 0]
    if not valid_models:
        ax.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax.transAxes, color=t["muted"])
        return _save_fig(fig, out_path, t)

    metric_specs = [
        (lbl["m_tiou"], lambda s: s["mean_tiou"] * 100.0),
        (lbl["m_wd"], lambda s: s["segmentation_agreement"] * 100.0),
        (lbl["m_f15"], lambda s: s["tolerance"]["15"]["f1"] * 100.0),
        (lbl["m_rouge"], lambda s: s["rouge_l_f1"] * 100.0),
        (lbl["m_fmt"], lambda s: s["format_compliance_rate"] * 100.0),
    ]

    num_groups = len(metric_specs)
    num_models = len(valid_models)
    width = min(0.34, 0.75 / max(1, num_models))
    x_base = list(range(num_groups))

    bar_fs = _bar_label_fontsize(num_models)
    for m_idx, (m_name, summary) in enumerate(valid_models):
        offset = (m_idx - (num_models - 1) / 2.0) * width
        xs = [x + offset for x in x_base]
        ys = [fn(summary) for dummy_k, fn in metric_specs]
        color = t["palette"][m_idx % len(t["palette"])]
        bars = ax.bar(xs, ys, width=width * 0.92, color=color, label=f"{m_name} ({summary['avg_infer_seconds_per_video']:.1f}s/vid)")
        for bar, val in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", color=t["text"], fontsize=bar_fs, fontweight="bold")

    ax.set_xticks(x_base)
    ax.set_xticklabels([spec[0] for spec in metric_specs])
    ax.set_ylim(0, 114)
    title_pad = _place_top_legend(ax, t, num_models, max_cols=3, fontsize=9)
    ax.set_title(lbl["cmp_title"], fontsize=14, fontweight="bold", pad=title_pad)
    return _save_fig(fig, out_path, t)


def plot_eval_timing_accuracy(eval_report, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    models = [(name, data["summary"]) for name, data in (eval_report.get("models") or {}).items() if data.get("summary", {}).get("video_count", 0) > 0]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    fig.suptitle(lbl["timing_title"], fontsize=14, fontweight="bold", color=t["text"], y=0.99)

    ax_tol, ax_tiou, ax_off = axes
    for ax in axes:
        _apply_axis_style(ax, t)

    ax_tol.set_title(lbl["tol_sub"], fontsize=11, fontweight="bold")
    ax_tiou.set_title(lbl["tiou_sub"], fontsize=11, fontweight="bold")
    ax_off.set_title(lbl["off_sub"], fontsize=11, fontweight="bold")

    if not models:
        for ax in axes:
            ax.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax.transAxes, color=t["muted"])
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        return _save_fig(fig, out_path, t)

    box_data = []
    box_labels = []
    box_colors = []
    for m_idx, (m_name, s) in enumerate(models):
        color = t["palette"][m_idx % len(t["palette"])]
        tols = sorted(s["tolerance"].keys(), key=lambda k: float(k))
        ax_tol.plot([float(k) for k in tols], [s["tolerance"][k]["f1"] * 100.0 for k in tols], marker="o", linewidth=2.0, color=color, label=m_name)

        thrs = sorted(s["recall_at_tiou"].keys(), key=lambda k: float(k))
        ax_tiou.plot([float(k) for k in thrs], [s["recall_at_tiou"][k] * 100.0 for k in thrs], marker="s", linewidth=2.0, color=color, label=m_name)

        offsets = s.get("matched_offsets_sec") or []
        if offsets:
            box_data.append(offsets)
            box_labels.append(f"{m_name}\nMed:{s['median_offset_sec']:.1f}s\nP90:{s['p90_offset_sec']:.1f}s")
            box_colors.append(color)

    ax_tol.set_ylim(0, 105)
    ax_tol.set_ylabel(lbl["score_y"])
    ax_tol.set_xlabel("Tolerance (s)")
    ax_tol.legend(facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"], fontsize=9)

    ax_tiou.set_ylim(0, 105)
    ax_tiou.set_ylabel("Recall (%)")
    ax_tiou.set_xlabel("tIoU")
    ax_tiou.legend(facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"], fontsize=9)

    if box_data:
        bp = ax_off.boxplot(box_data, patch_artist=True)
        ax_off.set_xticks(list(range(1, len(box_labels) + 1)))
        ax_off.set_xticklabels(box_labels)
        for idx, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(box_colors[idx])
            patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color(t["text"])
            med.set_linewidth(2.0)
        ax_off.set_ylabel(lbl["sec_y"])
    else:
        ax_off.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax_off.transAxes, color=t["muted"])

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    return _save_fig(fig, out_path, t)


def plot_eval_structure_and_titles(eval_report, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    models = [(name, data["summary"]) for name, data in (eval_report.get("models") or {}).items() if data.get("summary", {}).get("video_count", 0) > 0]

    fig, (ax_dens, ax_qual) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.suptitle(lbl["struct_title"], fontsize=14, fontweight="bold", color=t["text"], y=0.98)
    _apply_axis_style(ax_dens, t)
    _apply_axis_style(ax_qual, t)

    ax_dens.set_title(lbl["dens_sub"], fontsize=11, fontweight="bold")
    ax_qual.set_title(lbl["title_sub"], fontsize=11, fontweight="bold")

    if not models:
        ax_dens.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax_dens.transAxes, color=t["muted"])
        ax_qual.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax_qual.transAxes, color=t["muted"])
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        return _save_fig(fig, out_path, t)

    max_dens = 1.0
    for m_idx, (m_name, s) in enumerate(models):
        gt_d = s.get("gt_density_per_10min_list") or []
        pr_d = s.get("pred_density_per_10min_list") or []
        if gt_d and pr_d:
            max_dens = max(max_dens, max(gt_d), max(pr_d))
            ax_dens.scatter(
                gt_d, pr_d,
                color=t["palette"][m_idx % len(t["palette"])],
                alpha=0.8,
                s=55,
                label=f"{m_name} (MAE={s['density_mae']:.2f})",
            )

    ax_dens.plot([0, max_dens * 1.1], [0, max_dens * 1.1], linestyle="--", color=t["muted"], linewidth=1.4, label="Ideal (y=x)")
    ax_dens.set_xlabel(lbl["gt_dens_x"])
    ax_dens.set_ylabel(lbl["pred_dens_y"])
    ax_dens.legend(facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"], fontsize=9)

    q_specs = [
        (lbl["copy_rate"], lambda s: s["extractive_copy_rate"] * 100.0),
        (lbl["gen_rate"], lambda s: s["generic_title_rate"] * 100.0),
        (lbl["oow_rate"], lambda s: s["out_of_window_hallucination_rate"] * 100.0),
        (lbl["deg_rate"], lambda s: s["degenerate_rate"] * 100.0),
    ]
    num_groups = len(q_specs)
    num_models = len(models)
    width = min(0.34, 0.75 / max(1, num_models))
    x_base = list(range(num_groups))

    bar_fs = _bar_label_fontsize(num_models)
    for m_idx, (m_name, s) in enumerate(models):
        offset = (m_idx - (num_models - 1) / 2.0) * width
        xs = [x + offset for x in x_base]
        ys = [fn(s) for dummy_k, fn in q_specs]
        color = t["palette"][m_idx % len(t["palette"])]
        bars = ax_qual.bar(
            xs, ys, width=width * 0.92, color=color,
            label=f"{m_name} (Words: {s['pred_avg_title_words']:.1f} vs GT {s['gt_avg_title_words']:.1f})",
        )
        for bar, val in zip(bars, ys):
            ax_qual.text(bar.get_x() + bar.get_width() / 2.0, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", color=t["text"], fontsize=bar_fs, fontweight="bold")

    ax_qual.set_xticks(x_base)
    ax_qual.set_xticklabels([spec[0] for spec in q_specs], fontsize=9)
    ax_qual.set_ylim(0, 114)
    ax_qual.set_ylabel(lbl["score_y"])
    ax_qual.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=min(2, num_models),
        facecolor=t["panel"],
        edgecolor=t["grid"],
        labelcolor=t["text"],
        fontsize=8.5,
    )

    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])

    return _save_fig(fig, out_path, t)


def plot_case_timeline(video_gt, model_preds_dict, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    tracks = [(lbl["gt_track"], video_gt.get("chapters") or [], "")]
    for m_name, payload in model_preds_dict.items():
        chaps = payload.get("chapters") or []
        note = payload.get("note", "")
        tracks.append((m_name, chaps, note))

    max_chap_bound = max(
        (float(c.get("start_time", 0.0)) + 15.0 for dummy_n, chs, dummy_note in tracks for c in chs),
        default=0.0,
    )
    duration = max(float(video_gt.get("duration") or 0.0), max_chap_bound, 60.0)

    fig_h = max(3.6, 1.5 * len(tracks) + 1.2)
    fig, ax = plt.subplots(figsize=(13.0, fig_h))
    _apply_axis_style(ax, t)

    y_positions = []
    y_labels = []
    num_tracks = len(tracks)

    for idx, (track_name, chaps, note) in enumerate(tracks):
        y_base = (num_tracks - 1 - idx) * 1.4
        y_positions.append(y_base + 0.35)
        y_labels.append(f"{track_name}\n{note}".strip() if note else track_name)

        last_ext_x = -duration
        ext_tier = 0
        ordered = sorted(chaps, key=lambda item: float(item.get("start_time", 0.0)))
        for c_idx, chap in enumerate(ordered):
            st = max(0.0, float(chap.get("start_time", 0.0)))
            en = float(ordered[c_idx + 1].get("start_time", duration)) if c_idx + 1 < len(ordered) else duration
            width = max(1.0, en - st)
            color = t["palette"][(c_idx + idx) % len(t["palette"])]
            ax.broken_barh([(st, width)], (y_base, 0.7), facecolors=color, edgecolors=t["bg"], linewidth=1.2, alpha=0.88)

            ts = core_utils.seconds_to_timestamp(st)
            short_title = str(chap.get("title", "")).strip()
            if len(short_title) > 18:
                short_title = short_title[:16] + ".."
            if width >= duration * 0.07:
                r, g, b = to_rgb(color)
                txt_color = "#111111" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.62 else "#FFFFFF"
                ax.text(st + width / 2.0, y_base + 0.35, f"{ts}\n{short_title}", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")
            else:
                ext_tier = (1 - ext_tier) if (st - last_ext_x < duration * 0.055) else 0
                last_ext_x = st
                y_ext = y_base + (0.74 if ext_tier == 0 else 0.92)
                ax.text(st, y_ext, ts, ha="left", va="bottom", color=t["muted"], fontsize=7.5)

    ax.set_xlim(0, duration)
    ax.set_ylim(-0.3, num_tracks * 1.4 + 0.2)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontweight="bold")

    step_ticks = max(60, int(duration // 8 // 30) * 30 or 60)
    xticks = list(range(0, int(duration) + 1, step_ticks))
    ax.set_xticks(xticks)
    ax.set_xticklabels([core_utils.seconds_to_timestamp(x) for x in xticks])
    ax.set_xlabel(lbl["time_x"])
    ax.set_title(f"{lbl['case_title']}: [{video_gt.get('video_id', '')}] {str(video_gt.get('title', ''))[:55]}", fontsize=13, fontweight="bold", pad=12)

    return _save_fig(fig, out_path, t)


def plot_cv_comparison(cv_data, out_path, theme="dark", font_path="", lang="zh-tw"):
    t, lbl = _setup_ctx(theme, font_path, lang)
    runs = cv_data.get("runs") or []
    mean_curve = cv_data.get("mean_curve") or []

    fig, (ax_c, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle(lbl["cv_title"], fontsize=14, fontweight="bold", color=t["text"], y=0.98)
    _apply_axis_style(ax_c, t)
    _apply_axis_style(ax_b, t)
    ax_c.set_title(lbl["cv_curve_sub"], fontsize=11, fontweight="bold")
    ax_b.set_title(lbl["cv_bar_sub"], fontsize=11, fontweight="bold")

    if not runs:
        for ax in (ax_c, ax_b):
            ax.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax.transAxes, color=t["muted"])
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        return _save_fig(fig, out_path, t)

    plotted_eval = False
    for idx, run in enumerate(runs):
        curve = run.get("eval_curve") or []
        if curve:
            plotted_eval = True
            ax_c.plot(
                [pt[0] for pt in curve],
                [pt[1] for pt in curve],
                color=t["palette"][idx % len(t["palette"])],
                alpha=0.55,
                linewidth=1.5,
                marker="o" if len(curve) <= 2 else ".",
                label=run["name"],
            )

    if mean_curve:
        plotted_eval = True
        m_xs = [pt["progress"] for pt in mean_curve]
        m_ys = [pt["mean"] for pt in mean_curve]
        if len(mean_curve) == 1:
            ax_c.errorbar(
                m_xs,
                m_ys,
                yerr=[pt["std"] for pt in mean_curve],
                color=t["text"],
                fmt="o",
                capsize=5,
                linewidth=2.0,
                label="Mean ± Std",
            )
        else:
            m_low = [pt["mean"] - pt["std"] for pt in mean_curve]
            m_high = [pt["mean"] + pt["std"] for pt in mean_curve]
            ax_c.plot(m_xs, m_ys, color=t["text"], linewidth=2.5, marker="o", label="Mean ± Std")
            ax_c.fill_between(m_xs, m_low, m_high, color=t["accent"], alpha=0.22)

    ax_c.set_xlabel(lbl["progress_x"])
    ax_c.set_ylabel(lbl["eval_loss"])
    if plotted_eval:
        ax_c.legend(facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"], fontsize=8.5)
    else:
        ax_c.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax_c.transAxes, color=t["muted"])

    x_pos = list(range(len(runs)))
    best_evals = [float(r["best_eval_loss"]) if r["best_eval_loss"] is not None else 0.0 for r in runs]
    final_trains = [float(r["final_train_loss"]) if r["final_train_loss"] is not None else 0.0 for r in runs]
    has_bar_data = any(v > 0 for v in best_evals + final_trains)
    if has_bar_data:
        width = 0.34
        ax_b.bar([x - width / 2.0 for x in x_pos], best_evals, width=width, color=t["accent"], label=lbl["best_eval"])
        ax_b.bar([x + width / 2.0 for x in x_pos], final_trains, width=width, color=t["palette"][0], label=lbl["final_train"])

        max_y = max(best_evals + final_trains + [0.1])
        for idx, run in enumerate(runs):
            if run.get("best_eval_loss") is not None:
                val = best_evals[idx]
                ax_b.text(x_pos[idx] - width / 2.0, val + max_y * 0.02, f"{val:.3f}", ha="center", va="bottom", color=t["text"], fontsize=8, fontweight="bold")
            if run.get("final_train_loss") is not None:
                val = final_trains[idx]
                ax_b.text(x_pos[idx] + width / 2.0, val + max_y * 0.02, f"{val:.3f}", ha="center", va="bottom", color=t["text"], fontsize=8, fontweight="bold")

        if cv_data.get("best_eval_mean") is not None:
            ax_b.set_title(
                f"{lbl['cv_bar_sub']}\n(Eval Mean: {cv_data['best_eval_mean']:.4f} ± {cv_data['best_eval_std']:.4f})",
                fontsize=10.5, fontweight="bold",
            )
        ax_b.set_xticks(x_pos)
        ax_b.set_xticklabels(
            [r["name"] for r in runs],
            rotation=20 if len(runs) > 4 else 0,
            ha="right" if len(runs) > 4 else "center",
        )
        ax_b.set_ylim(0, max_y * 1.2)
        ax_b.set_ylabel(lbl["loss_y"])
        ax_b.legend(facecolor=t["panel"], edgecolor=t["grid"], labelcolor=t["text"], fontsize=8.5)
    else:
        ax_b.text(0.5, 0.5, lbl["no_data"], ha="center", va="center", transform=ax_b.transAxes, color=t["muted"])

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    return _save_fig(fig, out_path, t)

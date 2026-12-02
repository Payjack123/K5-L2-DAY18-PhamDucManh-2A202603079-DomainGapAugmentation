"""Chạy thí nghiệm Day18 có giới hạn và chọn cấu hình bằng AP50 trên test_real."""
import argparse
import copy
import json
import shutil
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path

import lab


ROOT = lab.ROOT
REQUIRED = ("real_only", "synth_only", "thu1", "thu2", "thu3", "thu4")
FACTORS = ("real3", "real5", "steps800", "unfreeze", "size640", "brightness", "hist", "paste")


def ap50(row):
    return row["metrics"]["test_real"]["all"]["ap50"]


def candidate(parent, factor):
    """Sáu bước đầu đổi một tham số; hai phương pháp offline dùng cùng cấu hình gốc."""
    config = copy.deepcopy(parent["config"])
    changes = {
        "real3": ("real", 3, "tăng số lần lặp ảnh thật lên 3"),
        "real5": ("real", 5, "tăng số lần lặp ảnh thật lên 5"),
        "steps800": ("iterations", 800, "tăng số bước mục tiêu lên 800"),
        "unfreeze": ("freeze", 0, "mở toàn bộ backbone để fine-tune"),
        "size640": ("imgsz", 640, "tăng kích thước đầu vào lên 640 cho vật thể nhỏ"),
    }
    if factor in changes:
        key, value, description = changes[factor]
        config[key] = value
    elif factor == "brightness":
        config["augment"]["hsv_v"] = 0.2
        description = "thêm biến đổi độ sáng HSV với hsv_v 0.2"
    elif factor == "hist":
        config["offline"] = {"copies": 1, "apply_to": "synth", "style": "hist"}
        description = "thêm một bản synthetic đổi màu theo ảnh real_train bằng histogram matching"
    elif factor == "paste":
        config["offline"] = {"copies": 1, "apply_to": "real", "paste_person": 3}
        description = "thêm một bản ảnh thật dán tối đa ba người từ simulator"
    else:
        raise ValueError(f"Yếu tố không hỗ trợ: {factor}")
    config["note"] = f"So với {parent['name']}, {description}; đo lại AP50 thật và từng lớp."
    return config


def write_config(name, config):
    path = ROOT / "experiments" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cached_result(name, seed):
    path = ROOT / "results" / f"{name}.json"
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        config = lab.load_config(name)
        if not isinstance(row, dict) or not (
            row.get("name") == name
            and row.get("seed") == seed
            and row.get("protocol") == lab.TRAIN_PROTOCOL
            and row.get("labels") == lab.labels_hash()
            and row.get("config") == config
        ):
            return None
        lab.check_run(row, config, lab.real_labels("test_real"))
        return row
    except (ValueError, OSError, KeyError, TypeError):
        return None


def run_one(name, seed):
    row = cached_result(name, seed)
    if row is not None:
        print(f"Dùng lại kết quả đã kiểm tra: {name}, seed {seed}.", flush=True)
        return row
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/lab.py"), "train", name, "--seed", str(seed)],
        cwd=ROOT,
        check=True,
    )
    row = cached_result(name, seed)
    if row is None:
        raise RuntimeError(f"{name}: lượt train kết thúc nhưng kết quả chưa qua kiểm tra.")
    return row


def pack_results():
    archive = ROOT.parent / "ket_qua.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for folder in ("results", "experiments", "datasets"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and path.suffix not in (".cache", ".pt", ".pth", ".onnx", ".zip"):
                    output.write(path, path.relative_to(ROOT).as_posix())
        for name in ("augment.py", "tune.py"):
            path = ROOT / "scripts" / name
            if path.is_file():
                output.write(path, "scripts/" + name)
    return archive


def save_checkpoint(rows, history, best, repeats):
    directory = ROOT / "results/tuning"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "labels": lab.labels_hash(),
        "protocol": lab.TRAIN_PROTOCOL,
        "selected": None if best is None else {
            "name": best["name"], "seed": best["seed"], "ap50_real": ap50(best), "config": best["config"],
        },
        "history": history,
        "repeat_scores": [{"name": row["name"], "seed": row["seed"], "ap50_real": ap50(row)} for row in repeats],
        "evaluation": "24 ảnh test_real dùng để so cấu hình; chưa đo trên tập chấm riêng của Coach.",
    }
    if best is not None and repeats:
        scores = [ap50(best)] + [ap50(row) for row in repeats]
        summary["repeat_mean"] = round(statistics.mean(scores), 2)
        summary["repeat_std"] = round(statistics.pstdev(scores), 2)
    (directory / "search.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["Day18: kết quả đo thực tế trên 24 ảnh test_real."]
    baseline = next((row for row in rows if row["name"] == "real_only"), None)
    synth = next((row for row in rows if row["name"] == "synth_only"), None)
    if synth is not None:
        gap = synth["metrics"]["test_synth"]["all"]["ap50"] - ap50(synth)
        lines.append(f"Domain gap (điểm AP50): {gap:.1f}")
    if best is not None:
        lines.append(f"Cấu hình chọn ở seed {best['seed']}: {best['name']}")
        lines.append(f"AP50 thật: {ap50(best):.1f}")
        if baseline is not None:
            lines.append(f"Chênh lệch so với real_only trên cùng nhãn: {ap50(best) - ap50(baseline):+.1f} điểm AP50")
    if "repeat_mean" in summary:
        lines.append(f"Trung bình các seed: {summary['repeat_mean']:.2f}; độ lệch chuẩn: {summary['repeat_std']:.2f}")
    lines.append("Đổi seed có thể đổi cả nhóm ảnh synthetic được chọn. Kết quả trên tập chấm riêng chưa được xác định.")
    lines.append("Tên\tseed\tAP50 thật\tcar\tperson\tAP50 synth")
    for row in rows:
        real = row["metrics"]["test_real"]
        lines.append(f"{row['name']}\t{row['seed']}\t{ap50(row):.1f}\t{real['car']['ap50']:.1f}\t{real['person']['ap50']:.1f}\t{row['metrics']['test_synth']['all']['ap50']:.1f}")
    (directory / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = pack_results()
    print(f"Đã cập nhật {archive}", flush=True)


def run_search(seed=0, extra_trials=8, repeat_seeds=(1, 2), execute=None, checkpoint=None):
    if not 0 <= extra_trials <= len(FACTORS):
        raise ValueError(f"extra_trials cần từ 0 đến {len(FACTORS)}.")
    execute = execute or run_one
    checkpoint = checkpoint or save_checkpoint
    rows, history, repeats = [], [], []
    best = None

    def record(name, run_seed, parent=None, factor=None):
        nonlocal best
        row = execute(name, run_seed)
        rows.append(row)
        history.append({
            "name": name, "seed": run_seed, "parent": parent, "factor": factor,
            "ap50_real": ap50(row),
        })
        if run_seed == seed and name not in lab.BASELINES and (best is None or ap50(row) > ap50(best)):
            best = row
        return row

    for name in REQUIRED:
        record(name, seed)
        checkpoint(rows, history, best, repeats)

    offline_anchor = None
    for index, factor in enumerate(FACTORS[:extra_trials], 1):
        if factor in ("hist", "paste"):
            if offline_anchor is None:
                offline_anchor = copy.deepcopy(best)
            parent = offline_anchor
        else:
            parent = best
        name = f"opt{index:02d}_{factor}"
        write_config(name, candidate(parent, factor))
        record(name, seed, parent["name"], factor)
        checkpoint(rows, history, best, repeats)

    selected = copy.deepcopy(best)
    for run_seed in dict.fromkeys(repeat_seeds):
        if run_seed == seed:
            continue
        name = f"confirm_{selected['name']}_s{run_seed}"
        config = copy.deepcopy(selected["config"])
        config["note"] = f"Lặp lại cấu hình {selected['name']} với seed {run_seed} để đo độ ổn định; nhóm synthetic có thể thay đổi."
        write_config(name, config)
        row = record(name, run_seed, selected["name"], "repeat_seed")
        repeats.append(row)
        checkpoint(rows, history, selected, repeats)

    weights = ROOT / "work/runs" / selected["name"] / "weights/last.pt"
    if weights.is_file():
        shutil.copy2(weights, ROOT.parent / "best_day18.pt")
    checkpoint(rows, history, selected, repeats)
    return selected, repeats


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra-trials", type=int, default=8, choices=range(9))
    parser.add_argument("--repeat-seeds", type=int, nargs="*", default=[1, 2])
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Cần GPU: chọn Runtime → Change runtime type → T4 GPU trong Colab.")
    lab.check_labels()
    best, _ = run_search(args.seed, args.extra_trials, args.repeat_seeds)
    print(f"Cấu hình chọn: {best['name']}; AP50 thật {ap50(best):.1f}.")
    print((ROOT / "results/tuning/summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

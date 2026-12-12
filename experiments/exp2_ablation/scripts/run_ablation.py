"""Run the Paraphrase ablations from Table 4."""

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENGINE = "gpt-3.5-turbo-0125"
VARIANTS = {
    "full": ("mix", False, True),
    "no-key": ("ins", False, True),
    "no-instance": ("key", False, True),
    "no-normalization": ("mix", True, True),
    "no-noise": ("mix", False, False),
}
RESULT = re.compile(
    r"Best Val F1: ([\d.]+) \| Paired Test F1: ([\d.]+) \| Checkpoint: (\S+)"
)


def run_stage(run_dir, stage, command, env):
    log_path = run_dir / f"{stage}.log"
    completion = run_dir / f"{stage}.done.json"
    if completion.is_file():
        return json.loads(completion.read_text(encoding="utf-8"))
    print(f"{run_dir.name} | {stage} | {log_path}", flush=True)
    result = None
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            [sys.executable, "-u", *command],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                match = RESULT.search(line)
                if match:
                    result = match.groups()
            if process.wait():
                raise RuntimeError(f"{stage} failed. See {log_path}")
    temporary = completion.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(completion)
    return result


def train(run_dir, stage, common, args, env):
    result = run_stage(run_dir, stage, ["train_paraphrase.py", *common, *args], env)
    if result is None:
        raise RuntimeError(f"No checkpoint summary found in {run_dir / (stage + '.log')}")
    val_f1, test_f1, name = result
    checkpoint = run_dir / "checkpoints" / "paraphrase" / name
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return float(val_f1), float(test_f1), checkpoint


def run_setting(args, run_dir, variant, domain, shots, seed):
    stream, raw_labels, noise = VARIANTS[variant]
    run_dir.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        DS2_OUTPUT_DIR=str(run_dir),
        DS2_REFINED_OUTPUT_DIR=str(run_dir / "refined"),
        PYTHONIOENCODING="utf-8",
    )
    data_args = ["--domain", domain, "--dataset", "all", "--engine", ENGINE,
                 "--num_shots", str(shots)]
    common = [
        *data_args, "--type", stream, "--seed", str(seed), "--device", args.device,
        "--model_path", args.model_path, "--num_workers", str(args.num_workers),
    ]
    precision = ["--bf16"] if args.bf16 else []
    evaluation = ["--val_batch_size", str(args.eval_batch_size)]
    teacher = None
    teachers = []
    for round_number in range(args.iterations + 1):
        current = str(round_number)
        flags = []
        if round_number:
            run_stage(
                run_dir, f"infer_{current}",
                ["infer_paraphrase.py", *common, "--pre_iter", str(round_number - 1),
                 "--batch_size", str(args.eval_batch_size),
                 "--checkpoint", str(teacher)],
                env,
            )
            for target in ("key", "ins") if stream == "mix" else (stream,):
                run_stage(
                    run_dir, f"refine_{current}_{target}",
                    ["-m", "postprocess.label_refine", *data_args, "--family", "paraphrase",
                     "--iteration", current, "--type", target, "--model_dtype", stream],
                    env,
                )
            if noise:
                flags.append("--noise")
        elif raw_labels:
            flags.append("--raw_labels")

        _, _, student = train(
            run_dir, f"student_{current}", common,
            ["--mode", "synthetic_data", "--iter", current, "--epochs", "5",
             "--batch_size", str(args.synthetic_batch_size), "--learning_rate",
             "3e-5", *evaluation, *precision, *flags],
            env,
        )
        val_f1, test_f1, teacher = train(
            run_dir, f"teacher_{current}", common,
            ["--mode", "train_sft", "--iter", current, "--pre", str(student),
             "--epochs", "20", "--batch_size", "8", "--learning_rate", "1e-4",
             *evaluation, *precision],
            env,
        )
        teachers.append((round_number, val_f1, test_f1, str(teacher)))
    return teachers


def write_summary(output, results):
    columns = [(domain, shots) for shots in (2, 5) for domain in ("lap", "res")]
    with (output / "table4.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "Lap14 2%", "Res14 2%", "Lap14 5%", "Res14 5%"])
        for variant, scores in results.items():
            writer.writerow([variant, *(
                f"{100 * statistics.mean(scores[cell]):.2f}" if cell in scores else ""
                for cell in columns
            )])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--domains", nargs="+", choices=("lap", "res"), default=["res"],
                        help="Dataset domains (default: Res14).")
    parser.add_argument("--shots", nargs="+", type=int, choices=(2, 5), default=[2],
                        help="Few-shot percentages (default: 2).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[123, 42, 2025])
    parser.add_argument("--iterations", type=int, choices=(1, 2, 3), default=1,
                        help="Refinement rounds after iteration 0 (default: 1).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 autocast in CUDA training.")
    parser.add_argument("--synthetic-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64,
                        help="Batch size for validation, test and teacher inference.")
    parser.add_argument("--model-path", default=os.environ.get("DS2_T5_MODEL", "t5-base"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/ablation_res14_2pct_iter1"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.synthetic_batch_size, args.eval_batch_size) < 1:
        parser.error("Batch sizes must be positive.")
    for values in (args.variants, args.domains, args.shots, args.seeds):
        if len(values) != len(set(values)):
            parser.error("Variant, domain, shot and seed lists must not contain duplicates.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    manifest = output / "config.json"
    config = {key: value for key, value in vars(args).items() if key not in {"resume", "output"}}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            parser.error("Resume requires the original experiment settings.")
    elif any(output.iterdir()):
        parser.error("Cannot resume a non-empty output directory without config.json.")
    else:
        manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    results = {}
    with (output / "teacher_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "domain", "shots", "seed", "iteration",
                         "val_f1", "test_f1", "checkpoint", "selected"])
        for variant in args.variants:
            scores = results.setdefault(variant, {})
            for domain in args.domains:
                for shots in args.shots:
                    for seed in args.seeds:
                        run_dir = output / f"{variant}_{domain}{shots}_seed{seed}"
                        teachers = run_setting(args, run_dir, variant, domain, shots, seed)
                        best = max(teachers, key=lambda row: row[1])
                        for row in teachers:
                            writer.writerow([variant, domain, shots, seed, *row, row == best])
                        file.flush()
                        scores.setdefault((domain, shots), []).append(best[2])
                    write_summary(output, results)


if __name__ == "__main__":
    main()

"""FP32 diagnostic: fit exactly one fixed pair, with no validation or prefilter."""
import argparse
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from upscaler.config import (CLASH_WEIGHT, DEVICE, MAX_ATOMS, MAX_RESIDUES, PAIR_BUDGET,
                             PHYSICS_TOLERANCE, PHYSICS_WEIGHT, ROOT, SEED, SEQ_IDENTITY_MIN)
from upscaler.data.preparation import prepare_pair
from upscaler.tests.quick_training_experiment import (make_pipeline, run_overfit,
                                                       synthetic_dataset, write_json, write_report)
from upscaler.training.train import seed_everything


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('synthetic', 'real'))
    parser.add_argument('--input', type=Path, help='Low-resolution PDB/mmCIF (real mode)')
    parser.add_argument('--target', type=Path, help='High-resolution PDB/mmCIF (real mode)')
    parser.add_argument('--chain', help='Input chain ID; omit to use the entire input structure')
    parser.add_argument('--residues', type=int, default=12, help='Synthetic chain length')
    parser.add_argument('--steps', dest='overfit_steps', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--clash-weight', type=float, default=CLASH_WEIGHT)
    parser.add_argument('--physics-weight', type=float, default=PHYSICS_WEIGHT)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default=DEVICE.type)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--output-dir', type=Path, help='New output directory')
    parser.add_argument('--strict', action='store_true', help='Exit 2 if any overfit criterion fails')
    args = parser.parse_args(argv)
    if min(args.overfit_steps, args.threads, args.log_every) < 1 or args.residues < 2:
        parser.error('steps, threads and log-every must be positive; residues must be at least 2')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and positive')
    if any(not math.isfinite(w) or w < 0 for w in (args.clash_weight, args.physics_weight)):
        parser.error('loss weights must be finite and non-negative')
    if not math.isfinite(PHYSICS_TOLERANCE) or PHYSICS_TOLERANCE <= 0:
        parser.error('UPSCALER_PHYSICS_TOLERANCE must be finite and positive')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu')
    if args.mode == 'real':
        if not all(path and path.is_file() for path in (args.input, args.target)):
            parser.error('real mode requires existing --input and --target files')
    elif any(value is not None for value in (args.input, args.target, args.chain)):
        parser.error('--input, --target and --chain require real mode')

    max_residues = min(MAX_RESIDUES, math.isqrt(PAIR_BUDGET))
    if args.mode == 'synthetic' and (args.residues > max_residues or args.residues * 4 > MAX_ATOMS):
        parser.error('synthetic sample exceeds the configured atom/residue budget')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    args.num_iterations = 3
    args.amp = False
    args.physics_tolerance = PHYSICS_TOLERANCE
    if args.mode == 'real':
        try:
            sample = prepare_pair(args.input, args.target, SEQ_IDENTITY_MIN, chain_id=args.chain)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(f'cannot prepare pair: {exc}')
    else:
        sample = synthetic_dataset(1, args.residues, args.seed)[0]
    atoms, residues = int(sample['length']), int(sample['num_residues'])
    if atoms > MAX_ATOMS or residues > max_residues:
        parser.error(f'sample has {atoms} atoms and {residues} residues; exceeds budget (try --chain)')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = args.output_dir or ROOT / 'artifacts' / 'overfit_one' / stamp
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(data_source=args.mode, arguments={k: str(v.resolve()) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()},
                   atoms=atoms, residues=residues, ready_for_full_training=False,
                   torch_version=str(torch.__version__))
    pipeline = make_pipeline(args, torch.device(args.device), args.seed)
    result, _, _, _ = run_overfit(pipeline, [sample], args, output)
    summary['overfit'] = result
    write_json(output / 'summary.json', summary)
    write_report(output, summary)
    print((output / 'report.md').read_text(encoding='utf-8'))
    print(f'Results: {output}')
    return 2 if args.strict and not result['passed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description='Select MIG rows from calibration scores.')
    parser.add_argument('--backbone', choices=['llava', 'instructblip'], required=True)
    parser.add_argument('--scores', required=True, type=Path, help='Input attribution HDF5 file.')
    parser.add_argument('--output-dir', required=True, type=Path, help='Destination for generated row JSONs.')
    parser.add_argument('--quota', choices=['q10', 'q20', 'q30', 'all'], default='all')
    parser.add_argument('--seed', type=int, default=42, help='Calibration seed for output naming or metadata.')
    parser.add_argument('--lambda-text', type=float, default=0.5)
    parser.add_argument('--lambda-mm', type=float, default=0.5)
    parser.add_argument('--dry-run', action='store_true', help='Print paths without reading or writing files.')
    args = parser.parse_args()

    src = ROOT / args.scores
    out = ROOT / args.output_dir
    quotas = ['q10', 'q20', 'q30'] if args.quota == 'all' else [args.quota]
    fusion = {'lambda_text': args.lambda_text, 'lambda_mm': args.lambda_mm}
    for quota in quotas:
        percent = int(quota[1:])
        if args.backbone == 'llava':
            dst = out / f'shared_mig_{quota}_seed{args.seed}.json'
        else:
            dst = out / f'mig_{quota}.json'
        print(f'[MIG] {src} -> {dst} ({quota})')
        if args.dry_run:
            continue
        import h5py
        with h5py.File(src, 'r') as scores:
            rows = select_from_scores(scores, percent, args.backbone, fusion)
        result = rows
        if args.backbone == 'instructblip':
            result = {'model': 'instructblip-vicuna-7b', 'selection_rule': f'mig_{quota}',
                      'q': percent, 'seed': args.seed, 'rows_by_layer': dict(enumerate(rows))}
        out.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


def select_from_scores(scores, percent, backbone, fusion):
    import numpy as np
    from mig_core.selection import fuse_modal_scores, fuse_valid_step_counts, ranknorm_avg, ranknorm_stable, select_rows

    variant = scores.attrs['score_variant']
    if isinstance(variant, bytes):
        variant = variant.decode()
    if variant != 'mig_signed_context_midpoint':
        raise ValueError(f'unsupported attribution variant: {variant}')
    def fused(prefix):
        def arrays(modality):
            key = f'{modality}_{prefix}'
            pos = np.asarray(scores[key + 'pos_scores'], dtype=np.float64)
            neg = np.asarray(scores[key + 'neg_scores'], dtype=np.float64)
            return pos + neg, np.asarray(scores[key + 'valid_step_counts'], dtype=np.float64)
        text, tc = arrays('text')
        mm, mc = arrays('mm')
        return (fuse_modal_scores(text, mm, fusion['lambda_text'], fusion['lambda_mm']),
                fuse_valid_step_counts(text, mm, tc, mc))
    base, bc = fused('')
    context, cc = fused('ctx_')
    ranks = ranknorm_avg if backbone == 'llava' else ranknorm_stable
    return select_rows(base, context, bc, cc, percent, int(scores.attrs['ig_steps']), rank_fn=ranks)


if __name__ == '__main__':
    main()

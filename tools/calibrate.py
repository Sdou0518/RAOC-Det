"""Run quality-checkpoint selection, box refinement and final evaluation."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / 'tools/calibration'


def run(script, *args):
    command = [sys.executable, str(CALIBRATION / script), *map(str, args)]
    print(' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def select_checkpoint(candidates):
    if not candidates or any(not math.isfinite(c['AP']) for c in candidates):
        raise ValueError('No valid validation AP scores.')
    return max(candidates, key=lambda row: (row['AP'], row['AP75'], -row['epoch']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', '-c', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--quality-dir', type=Path, help='Select a checkpoint using validation AP.')
    source.add_argument('--checkpoint', type=Path, help='Use an already validation-selected quality checkpoint.')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    config = args.config.resolve()
    cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    settings = cfg['calibration']
    annotations = {
        split: ROOT / cfg['__profiles__'][f'export_{split}']['val_dataloader']['dataset']['ann_file']
        for split in ('train', 'val', 'test')
    }
    for annotation in annotations.values():
        if not annotation.is_file():
            parser.error(f'Missing {annotation}; prepare the paper data first.')
    output = args.out_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Use a new, empty output directory to avoid mixing runs.')
    if args.quality_dir:
        checkpoints = sorted(args.quality_dir.resolve().glob('checkpoint[0-9][0-9][0-9][0-9].pth'))
        if len(checkpoints) != cfg['__profiles__']['quality']['epoches']:
            parser.error('Quality training is incomplete: one numbered checkpoint per epoch is required.')
    else:
        checkpoints = [args.checkpoint.resolve()]
        if not checkpoints[0].is_file():
            parser.error(f'Missing checkpoint: {checkpoints[0]}')
    output.mkdir(parents=True, exist_ok=True)

    def export(checkpoint, split, destination, sweep=False):
        options = ['--powers', ','.join(map(str, settings['quality_selection_powers']))] if sweep else ['--candidates-only']
        run('export_quality_predictions.py', '-c', config, '-r', checkpoint,
            '--split', split, '--ann-json', annotations[split], '--out-dir', destination,
            '--final-topk', settings['candidate_topk'], *options)

    if args.quality_dir:
        candidates = []
        for checkpoint in checkpoints:
            destination = output / 'selection' / checkpoint.stem
            export(checkpoint, 'val', destination, sweep=True)
            with (destination / 'power_sweep.csv').open(newline='', encoding='utf-8') as handle:
                for row in csv.DictReader(handle):
                    candidates.append({'checkpoint': str(checkpoint), 'epoch': int(checkpoint.stem[10:]),
                                       'power': float(row['power']), 'AP': float(row['AP']), 'AP75': float(row['AP75'])})
        selected = select_checkpoint(candidates)
    else:
        selected = {'checkpoint': str(checkpoints[0]), 'selection': 'provided validation-selected checkpoint'}
    (output / 'quality_selection.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    checkpoint = selected['checkpoint']
    predictions = {}
    for split in ('train', 'val'):
        destination = output / split
        export(checkpoint, split, destination)
        predictions[split] = destination / 'predictions_power_0.json'

    # Select the retained refiner epoch on an 8% training-image holdout.
    # Passing external val annotations as --val-ann-json would change that rule.
    refiner = output / 'refiner'
    options = []
    for key in ('seed', 'train_min_iou', 'epochs', 'batch_size', 'lr', 'weight_decay',
                'hidden_dim', 'dropout', 'score_thr', 'train_topk', 'apply_topk',
                'final_topk', 'holdout_frac', 'max_center_delta', 'max_log_scale'):
        options.extend(['--' + key.replace('_', '-'), settings[key]])
    run('train_prediction_box_refiner.py',
        '--train-ann-json', annotations['train'], '--train-pred-json', predictions['train'],
        '--pred-json', predictions['val'], '--apply-ann-json', annotations['val'],
        '--out-dir', refiner, '--blends', settings['blend'],
        '--refine-score-thrs', settings['refine_score_thr'], *options)

    # All final hyperparameters are fixed in the YAML from the paper validation runs.
    # Test candidates are only exported after checkpoint selection and refiner training.
    export(checkpoint, 'test', output / 'test')
    predictions['test'] = output / 'test/predictions_power_0.json'
    for split in ('val', 'test'):
        refined = output / split / 'refined.json'
        run('apply_saved_prediction_box_refiner.py', '--checkpoint', refiner / 'box_refiner.pt',
            '--pred-json', predictions[split], '--ann-json', annotations[split], '--out-json', refined,
            '--blend', settings['blend'], '--refine-score-thr', settings['refine_score_thr'],
            '--score-thr', settings['score_thr'], '--apply-topk', settings['apply_topk'],
            '--final-topk', settings['final_topk'])
        run('apply_quality_power_to_json.py', '--pred-json', refined, '--ann-json', annotations[split],
            '--out-dir', output / split / 'final', '--powers', settings['quality_power'],
            '--final-topk', settings['final_topk'])
    print(f'Final test metrics: {output / "test/final/summary.csv"}')


if __name__ == '__main__':
    main()

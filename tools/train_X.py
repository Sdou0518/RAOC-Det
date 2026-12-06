"""by lyuwenyu
modified for multispectral by yimingshaw
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse
import torch

def main(args, ) -> None:
    if args.stage == 'quality' and args.test_only:
        raise ValueError('Export quality-stage predictions with export_quality_predictions.py --split test.')

    import src.misc.dist as dist
    from src.core import YAMLConfig
    from src.solver import TASKS

    if args.strict_deterministic:
        args.reproducible = True

    if args.reproducible:
        # Must be set before distributed/CUDA initialization.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    dist.init_distributed()
    if args.reproducible:
        dist.configure_reproducibility(
            args.seed,
            strict=args.strict_deterministic,
        )
    elif args.seed is not None:
        dist.set_seed(args.seed)
        print(f"Set random seed: {args.seed} + rank")
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        print("Enable deterministic cuDNN mode")

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    cfg = YAMLConfig(
        args.config,
        config_profile='quality' if args.stage == 'quality' else ('test' if args.test_only else None),
        resume=args.resume,
        use_amp=args.amp,
        tuning=args.tuning,
        runtime_seed=args.seed,
    )
    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    if args.test_only:
        solver.valX()
    else:
        solver.fitX()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, )
    parser.add_argument('--stage', choices=['detector', 'quality'], default='detector',
                        help='Train the detector (default) or the localization-quality head.')
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--test-only', action='store_true', default=False, )
    parser.add_argument('--amp', action='store_true', default=False, )
    parser.add_argument('--seed', type=int, default=None, )
    parser.add_argument('--deterministic', action='store_true', default=False, )
    parser.add_argument(
        '--reproducible',
        action='store_true',
        default=False,
        help='Seed model, sampler, workers, and deterministic CUDA settings; '
             'warn on operations without a deterministic implementation.',
    )
    parser.add_argument(
        '--strict-deterministic',
        action='store_true',
        default=False,
        help='Like --reproducible, but fail on nondeterministic operations.',
    )

    args = parser.parse_args()

    main(args)

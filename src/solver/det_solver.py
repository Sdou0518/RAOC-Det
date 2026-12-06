'''
by lyuwenyu
modified for multispectral by yimingshaw
'''
import time 
import json
import datetime

import torch 

from src.misc import dist
from src.data import get_coco_api_from_dataset

from .solver import BaseSolver
from .det_engine import train_one_epoch_X, evaluateX


class DetSolver(BaseSolver):
    def _save_checkpoint(self, args, epoch):
        if not self.output_dir:
            return

        state = self.state_dict(epoch)
        dist.save_on_master(state, self.output_dir / 'checkpoint.pth')

        if args.yaml_cfg.get('save_best_only', True):
            return

        if (epoch + 1) % args.checkpoint_step == 0:
            dist.save_on_master(state, self.output_dir / f'checkpoint{epoch:04}.pth')

    def _save_best_checkpoints(self, args, epoch, test_stats, best_ckpt):
        if not self.output_dir or not args.yaml_cfg.get('save_best_only', True):
            return

        bbox_stats = test_stats.get('coco_eval_bbox', None)
        state = None
        if bbox_stats is not None and len(bbox_stats) >= 3:
            metrics = {
                'map': (float(bbox_stats[0]), 'mAP'),
                'ap50': (float(bbox_stats[1]), 'AP50'),
                'ap75': (float(bbox_stats[2]), 'AP75'),
            }

            for name, (value, label) in metrics.items():
                if value <= best_ckpt[name]['value']:
                    continue
                best_ckpt[name] = {'value': value, 'epoch': epoch}
                if state is None:
                    state = self.state_dict(epoch)
                save_path = self.output_dir / f'checkpoint_best_{name}.pth'
                dist.save_on_master(state, save_path)
                print(f'best_{label}: epoch={epoch}, {label}={value:.6f}, saved to {save_path}')

        val_loss = test_stats.get('loss', None)
        if val_loss is not None:
            val_loss = float(val_loss)
            if val_loss < best_ckpt['val_loss']['value']:
                best_ckpt['val_loss'] = {'value': val_loss, 'epoch': epoch}
                if state is None:
                    state = self.state_dict(epoch)
                save_path = self.output_dir / 'checkpoint_best_val_loss.pth'
                dist.save_on_master(state, save_path)
                print(f'best_val_loss: epoch={epoch}, loss={val_loss:.6f}, saved to {save_path}')

    def _update_best_stat(self, best_stat, epoch, test_stats):
        for k, value in test_stats.items():
            if not isinstance(value, (list, tuple)) or len(value) == 0:
                continue
            score = value[0]
            if k in best_stat:
                best_stat['epoch'] = epoch if score > best_stat[k] else best_stat['epoch']
                best_stat[k] = max(best_stat[k], score)
            else:
                best_stat['epoch'] = epoch
                best_stat[k] = score


    def fitX(self, ):
        print("Start training")
        self.train()

        args = self.cfg

        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        eval_during_training = args.yaml_cfg.get('eval_during_training', True)
        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset) if eval_during_training else None
        # best_stat = {'coco_eval_bbox': 0, 'coco_eval_masks': 0, 'epoch': -1, }
        best_stat = {'epoch': -1, }
        best_ckpt = {
            'map': {'value': -1.0, 'epoch': -1},
            'ap50': {'value': -1.0, 'epoch': -1},
            'ap75': {'value': -1.0, 'epoch': -1},
            'val_loss': {'value': float('inf'), 'epoch': -1},
        }

        start_time = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):
            dist.set_loader_epoch(
                self.train_dataloader,
                args.yaml_cfg.get('runtime_seed', None),
                epoch,
                seed_offset=0,
            )
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = train_one_epoch_X(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                args.clip_max_norm, print_freq=args.log_step, ema=self.ema, scaler=self.scaler)

            self.lr_scheduler.step()

            self._save_checkpoint(args, epoch)

            test_stats = {}
            coco_evaluator = None
            if eval_during_training:
                module = self.ema.module if self.ema else self.model
                test_stats, coco_evaluator = evaluateX(
                    module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir
                )

                self._update_best_stat(best_stat, epoch, test_stats)
                print('best_stat: ', best_stat)
                self._save_best_checkpoints(args, epoch, test_stats, best_ckpt)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         'epoch': epoch,
                         'n_parameters': n_parameters}

            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                       self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

    def valX(self, ):
        self.eval()

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluateX(module, self.criterion, self.postprocessor,
                                              self.val_dataloader, base_ds, self.device, self.output_dir)

        if self.output_dir:
            dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return

"""
reference
- https://github.com/pytorch/vision/blob/main/references/detection/utils.py
- https://github.com/facebookresearch/detr/blob/master/util/misc.py#L406

by lyuwenyu
"""

import os
import random
import warnings
import numpy as np 

import torch
import torch.nn as nn 
import torch.distributed
import torch.distributed as tdist

from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.data import DistributedSampler
from torch.utils.data.dataloader import DataLoader


def init_distributed():
    '''
    distributed setup
    args:
        backend (str), ('nccl', 'gloo')
    '''
    try:
        # # https://pytorch.org/docs/stable/elastic/run.html
        # LOCAL_RANK = int(os.getenv('LOCAL_RANK', -1))  
        # RANK = int(os.getenv('RANK', -1))
        # WORLD_SIZE = int(os.getenv('WORLD_SIZE', 1))
        
        tdist.init_process_group(init_method='env://', )
        torch.distributed.barrier()

        rank = get_rank()
        device = torch.device(f'cuda:{rank}')
        torch.cuda.set_device(device)

        setup_print(rank == 0)
        print('Initialized distributed mode...')

        return True 

    except:
        print('Not init distributed mode.')
        return False 


def setup_print(is_main):
    '''This function disables printing when not in master process
    '''
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_main or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_dist_available_and_initialized():
    if not tdist.is_available():
        return False
    if not tdist.is_initialized():
        return False
    return True


def get_rank():
    if not is_dist_available_and_initialized():
        return 0
    return tdist.get_rank()


def get_world_size():
    if not is_dist_available_and_initialized():
        return 1
    return tdist.get_world_size()

    
def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def warp_model(model, find_unused_parameters=False, sync_bn=False,):
    if is_dist_available_and_initialized():
        rank = get_rank()
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model) if sync_bn else model 
        model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=find_unused_parameters)
    return model


def _seed_worker(worker_id):
    """Seed non-Torch RNGs from the worker seed assigned by DataLoader."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loader_generator(seed):
    if seed is None:
        return None
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def set_loader_epoch(loader, seed, epoch, seed_offset=0):
    """Reset local sampler and worker streams from (seed, epoch, rank)."""
    if seed is None:
        return
    epoch_seed = (
        int(seed)
        + int(seed_offset)
        + get_rank()
        + int(epoch) * 1000003
    )
    if loader.generator is not None:
        loader.generator.manual_seed(epoch_seed)
    if hasattr(loader.sampler, 'generator') and loader.sampler.generator is not None:
        loader.sampler.generator.manual_seed(epoch_seed)


def warp_loader(loader, shuffle=False, seed=None, seed_offset=0):
    """Prepare a loader for local or distributed deterministic iteration."""
    sampler_seed = 0 if seed is None else int(seed) + int(seed_offset)
    worker_seed = None
    if seed is not None:
        worker_seed = sampler_seed + get_rank()
    generator = _make_loader_generator(worker_seed)

    if is_dist_available_and_initialized():
        sampler = DistributedSampler(
            loader.dataset,
            shuffle=shuffle,
            seed=sampler_seed,
        )
        loader = DataLoader(loader.dataset, 
                            loader.batch_size, 
                            sampler=sampler, 
                            drop_last=loader.drop_last, 
                            collate_fn=loader.collate_fn, 
                            pin_memory=loader.pin_memory,
                            num_workers=loader.num_workers,
                            worker_init_fn=_seed_worker if seed is not None else loader.worker_init_fn,
                            generator=generator,
                            persistent_workers=loader.persistent_workers, )
    elif seed is not None:
        # RandomSampler keeps a separate generator reference.
        loader.generator = generator
        if hasattr(loader.sampler, 'generator'):
            loader.sampler.generator = generator
        loader.worker_init_fn = _seed_worker
    return loader


def is_parallel(model) -> bool:
    # Returns True if model is of type DP or DDP
    return type(model) in (torch.nn.parallel.DataParallel, torch.nn.parallel.DistributedDataParallel)


def de_parallel(model) -> nn.Module:
    # De-parallelize a model: returns single-GPU model if model is of type DP or DDP
    return model.module if is_parallel(model) else model


def reduce_dict(data, avg=True):
    '''
    Args 
        data dict: input, {k: v, ...}
        avg bool: true
    '''
    world_size = get_world_size()
    if world_size < 2:
        return data
    
    with torch.no_grad():
        keys, values = [], []
        for k in sorted(data.keys()):
            keys.append(k)
            values.append(data[k])

        values = torch.stack(values, dim=0)
        tdist.all_reduce(values)

        if avg is True:
            values /= world_size
        
        _data = {k: v for k, v in zip(keys, values)}
    
    return _data


def all_gather(data):
    """
    Run all_gather on arbitrary picklable data (not necessarily tensors)
    Args:
        data: any picklable object
    Returns:
        list[data]: list of data gathered from each rank
    """
    world_size = get_world_size()
    if world_size == 1:
        return [data]
    data_list = [None] * world_size
    tdist.all_gather_object(data_list, data)
    return data_list

    
import time 
def sync_time():
    '''sync_time
    '''
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return time.time()


def set_seed(seed):
    # fix the seed for reproducibility
    seed = seed + get_rank()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_rng_state():
    state = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
        'python': random.getstate(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    if not state:
        return
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state_all(state['cuda'])


def configure_reproducibility(seed, strict=False):
    """Configure repeatable training and audit nondeterministic CUDA ops."""
    if seed is None:
        raise ValueError('Reproducible mode requires an explicit --seed')

    hash_seed = os.environ.get('PYTHONHASHSEED')
    if hash_seed != str(seed):
        warnings.warn(
            f'PYTHONHASHSEED={hash_seed!r}; launch with '
            f'PYTHONHASHSEED={seed} for a fully fixed interpreter hash seed.',
            RuntimeWarning,
        )
    set_seed(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, 'allow_tf32'):
        torch.backends.cudnn.allow_tf32 = False

    if hasattr(torch, 'use_deterministic_algorithms'):
        try:
            torch.use_deterministic_algorithms(True, warn_only=not strict)
        except TypeError:
            if strict:
                torch.use_deterministic_algorithms(True)
            else:
                warnings.warn(
                    'This PyTorch version does not support warn_only; only '
                    'deterministic cuDNN and seeded RNG streams were enabled.',
                    RuntimeWarning,
                )

    print(
        'Reproducibility mode: '
        f'seed={seed} + rank, strict={strict}, '
        'cudnn_benchmark=False, cudnn_deterministic=True, '
        'tf32=False, cublas_workspace=:4096:8'
    )

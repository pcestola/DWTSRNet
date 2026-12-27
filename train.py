import argparse
import csv
import json
import logging
import math
import os
import random
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import utils_image as util
from utils import utils_option as option

from data.select_dataset import define_Dataset
from models.select_model import define_Model

warnings.filterwarnings("default")


def safe_makedirs(paths):
    for path in paths:
        if path is not None:
            os.makedirs(path, exist_ok=True)


def now_string():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def get_train_opt(opt, key, default=None):
    if 'train' not in opt:
        return default
    value = opt['train'].get(key, default)
    return value


def parse_args():
    parser = argparse.ArgumentParser(description='Train DWTSRNet or Multislice DWTSRNet.')
    parser.add_argument('--opt', type=str, required=True, help='Path to training option JSON file.')
    parser.add_argument('--resume', action='store_true', help='Resume from best_G.pth or the first .pth file in filename order in the same directory.')
    parser.add_argument('--weights', type=str, default=None, help='Initialize netG from this checkpoint and start a fresh run.')
    parser.add_argument('--epochs', type=int, default=None, help='Override train.max_epochs from config.')
    parser.add_argument('--seed', type=int, default=None, help='Override train.manual_seed from config.')
    parser.add_argument('--deterministic', action='store_true', help='Request deterministic operations and warn when unavailable.')
    return parser.parse_args()


def setup_device():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this training script.')

    torch.cuda.set_device(0)
    return torch.device('cuda', 0)


def set_reproducibility(seed: int, deterministic: bool = False, allow_tf32: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')

        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        torch.set_float32_matmul_precision('high')


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def validate_training_protocol(opt):
    if 'datasets' not in opt:
        raise ValueError('Config must contain a datasets section.')

    if 'train' not in opt['datasets']:
        raise ValueError('Training config must contain datasets["train"].')

    has_val = any(k.startswith('val') for k in opt['datasets'].keys())
    if not has_val:
        raise ValueError('Training config must contain datasets["val"] or datasets["val_*"].')


def checkpoint_path(opt, label, net_type):
    return os.path.join(opt['path']['models'], '{}_{}.pth'.format(label, net_type))


def state_path(opt, label='best'):
    return os.path.join(opt['path']['models'], '{}_state.json'.format(label))


def load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, sort_keys=True)


def setup_resume_or_weights(args, opt):
    start_epoch = 0
    start_step = 0
    best_metric = -float('inf')

    if args.weights is not None:
        opt['path']['pretrained_netG'] = args.weights
        opt['path']['pretrained_netE'] = None
        opt['path']['pretrained_optimizerG'] = None
        return start_epoch, start_step, best_metric

    if not args.resume:
        return start_epoch, start_step, best_metric

    p_g = checkpoint_path(opt, 'best', 'G')
    if not os.path.isfile(p_g):
        directory = opt['path']['models']
        with os.scandir(directory) as entries:
            filename = min(
                (entry.name for entry in entries
                 if entry.name.lower().endswith('.pth') and entry.is_file()),
                default=None,
            )
        if filename is None:
            raise FileNotFoundError(f'Cannot resume training. No .pth file found in {directory}.')
        p_g = os.path.join(directory, filename)

    label = os.path.splitext(os.path.basename(p_g))[0].removesuffix('_G')
    p_e = checkpoint_path(opt, label, 'E')
    p_opt = checkpoint_path(opt, label, 'optimizerG')
    opt['path']['pretrained_netG'] = p_g
    opt['path']['pretrained_netE'] = p_e if os.path.isfile(p_e) else None
    opt['path']['pretrained_optimizerG'] = p_opt if os.path.isfile(p_opt) else None

    state = load_json(state_path(opt, label))
    if state is not None:
        start_epoch = int(state.get('epoch', -1)) + 1
        start_step = int(state.get('step', 0))
        best_metric = float(state.get('best_metric', best_metric))
    elif label.isdecimal():
        start_epoch = int(label)
    return start_epoch, start_step, best_metric


def setup_logger(opt):
    logger_name = 'train'
    log_file = os.path.join(opt['path']['log'], logger_name + '.log')

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter('%(message)s')

    fh = logging.FileHandler(log_file, mode='a')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.log_file = log_file

    return logger


def initialize(args):
    opt = option.parse(args.opt, is_train=True)
    validate_training_protocol(opt)
    opt.update(dist=False, rank=0, world_size=1)

    safe_makedirs(path for key, path in opt['path'].items() if 'pretrained' not in key)

    start_epoch, start_step, best_metric = setup_resume_or_weights(args, opt)

    option.save(opt)

    opt = option.dict_to_nonedict(opt)

    logger = setup_logger(opt)

    seed = args.seed
    if seed is None:
        seed = get_train_opt(opt, 'manual_seed', None)
    if seed is None:
        seed = random.randint(1, 10000)

    deterministic = bool(args.deterministic)
    set_reproducibility(int(seed), deterministic=deterministic, allow_tf32=True)

    border = int(get_train_opt(opt, 'val_crop_border', opt.get('scale', 0)))

    return opt, int(seed), deterministic, border, start_epoch, start_step, best_metric, logger


def create_train_loader(opt, dataset_opt, seed, logger):
    train_set = define_Dataset(dataset_opt)

    batch_size = int(dataset_opt.get('dataloader_batch_size', 1))
    num_workers = int(dataset_opt.get('dataloader_num_workers', 0))
    shuffle = bool(dataset_opt.get('dataloader_shuffle', True))
    train_size = len(train_set) // batch_size

    if logger is not None:
        logger.info('DATA train  {:<18} images={:,d} batch={} workers={} steps/epoch={:,d}'.format(
            dataset_opt.get('name', 'train'), len(train_set), batch_size, num_workers, train_size
        ))

    sampler = None
    loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )

    return sampler, loader


def create_val_loader(opt, phase, dataset_opt, logger, seed):
    val_set = define_Dataset(dataset_opt)
    batch_size = int(dataset_opt.get('dataloader_batch_size', 1))
    num_workers = int(dataset_opt.get('dataloader_num_workers', 0))

    loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )

    if logger is not None:
        logger.info('DATA val    {:<18} images={:,d} batch={} workers={}'.format(
            dataset_opt.get('name', phase), len(val_set), batch_size, num_workers
        ))

    return loader


def create_dataloaders(opt, logger, seed):
    train_sampler = None
    train_loader = None
    val_loaders = []

    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_sampler, train_loader = create_train_loader(opt, dataset_opt, seed, logger)

        elif phase.startswith('val'):
            val_loaders.append(
                (
                    phase,
                    dataset_opt.get('name', phase),
                    create_val_loader(opt, phase, dataset_opt, logger, seed),
                )
            )

        elif phase.startswith('test'):
            if logger is not None:
                logger.info('DATA test   {:<18} ignored by train.py'.format(
                    dataset_opt.get('name', phase)
                ))
            continue

        else:
            if logger is not None:
                logger.info('DATA {:<6} ignored by train.py'.format(phase))
            continue

    if train_loader is None:
        raise ValueError('No training dataloader was created. Missing datasets["train"].')

    if len(val_loaders) == 0:
        raise ValueError('No validation dataloader was created. Missing datasets["val"].')

    return train_sampler, train_loader, val_loaders


to_metric_image = util.tensor2uint


def maybe_to_y(img, enabled):
    if not enabled:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return util.rgb2ycbcr(img)
    if img.ndim == 2:
        return util.rgb2ycbcr_grayscale(img)
    return img


def evaluate_batch_metrics(model, border, use_y_channel, compute_ssim):
    results = model.current_results(need_H=True)
    e_batch = results['E']
    h_batch = results['H']
    batch_size = int(e_batch.size(0))

    psnr_sum = 0.0
    ssim_sum = 0.0

    for b in range(batch_size):
        e_img = maybe_to_y(to_metric_image(e_batch[b].squeeze()), use_y_channel)
        h_img = maybe_to_y(to_metric_image(h_batch[b].squeeze()), use_y_channel)

        psnr_sum += float(util.calculate_psnr(e_img, h_img, border=border))
        if compute_ssim:
            ssim_sum += float(util.calculate_ssim(e_img, h_img, border=border))

    return psnr_sum, ssim_sum, batch_size


def validate(model, val_loaders, opt, border, logger, epoch, step):
    use_y_channel = bool(get_train_opt(opt, 'val_y_channel', True))
    compute_ssim = bool(get_train_opt(opt, 'val_compute_ssim', True))
    max_images = get_train_opt(opt, 'val_max_images', None)
    if max_images is not None:
        max_images = int(max_images)

    total_images = 0
    total_psnr = 0.0
    total_ssim = 0.0
    split_results = []

    start_time = time.time()

    for phase, name, loader in val_loaders:
        split_images = 0
        split_psnr = 0.0
        split_ssim = 0.0

        for data in loader:
            model.feed_data(data)
            model.test()

            psnr_sum, ssim_sum, batch_size = evaluate_batch_metrics(
                model=model,
                border=border,
                use_y_channel=use_y_channel,
                compute_ssim=compute_ssim,
            )

            split_psnr += psnr_sum
            split_ssim += ssim_sum
            split_images += batch_size

            if max_images is not None and split_images >= max_images:
                break

        split_psnr_avg = split_psnr / max(1, split_images)
        split_ssim_avg = split_ssim / max(1, split_images) if compute_ssim else None

        total_images += split_images
        total_psnr += split_psnr
        total_ssim += split_ssim

        split_results.append({
            'phase': phase,
            'name': name,
            'num_images': split_images,
            'psnr': split_psnr_avg,
            'ssim': split_ssim_avg,
        })

    avg_psnr = total_psnr / max(1, total_images)
    avg_ssim = total_ssim / max(1, total_images) if compute_ssim else None
    elapsed = time.time() - start_time

    selection_metric = str(get_train_opt(opt, 'selection_metric', 'psnr')).lower()
    if selection_metric == 'ssim':
        if avg_ssim is None:
            raise ValueError('selection_metric="ssim" requires train.val_compute_ssim=true')
        metric_value = avg_ssim
    elif selection_metric == 'psnr':
        metric_value = avg_psnr
    else:
        raise ValueError('Unsupported selection_metric [{}]. Use "psnr" or "ssim".'.format(selection_metric))

    metrics = {
        'epoch': int(epoch),
        'step': int(step),
        'num_images': int(total_images),
        'psnr': float(avg_psnr),
        'ssim': float(avg_ssim) if avg_ssim is not None else None,
        'selection_metric': selection_metric,
        'selection_value': float(metric_value),
        'border': int(border),
        'y_channel': bool(use_y_channel),
        'seconds': float(elapsed),
        'splits': split_results,
    }

    if logger is not None:
        logger.info(
            'VAL   epoch={:03d} step={:,d} images={:,d} psnr={:.4f}{} best_by_{}={:.6f} time={:.1f}s'.format(
                epoch,
                step,
                total_images,
                avg_psnr,
                ' ssim={:.6f}'.format(avg_ssim) if avg_ssim is not None else '',
                selection_metric,
                metric_value,
                elapsed,
            )
        )
        for item in split_results:
            logger.info(
                '      split={} images={:,d} psnr={:.4f}{}'.format(
                    item['name'],
                    item['num_images'],
                    item['psnr'],
                    ' ssim={:.6f}'.format(item['ssim']) if item['ssim'] is not None else '',
                )
            )

    return metrics


def append_metrics_csv(opt, row):
    path = os.path.join(opt['path']['log'], 'train.csv')
    fieldnames = [
        'time', 'epoch', 'step', 'lr', 'train_loss',
        'val_psnr', 'val_ssim', 'selection_metric', 'selection_value',
        'is_best', 'num_val_images', 'seconds'
    ]

    file_exists = os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_best_checkpoint(model, opt, epoch, step, metrics, best_metric, logger):
    model.save('best')

    state = {
        'epoch': int(epoch),
        'step': int(step),
        'best_metric': float(best_metric),
        'metrics': metrics,
        'saved_at': now_string(),
    }
    save_json(state_path(opt, 'best'), state)

    if logger is not None:
        logger.info('SAVE  best_G.pth updated | best_metric={:.6f}'.format(best_metric))


def current_lr(model):
    try:
        return float(model.current_learning_rate())
    except Exception:
        return float('nan')


def current_train_loss(model):
    try:
        logs = model.current_log()
        if 'G_loss' in logs:
            return float(logs['G_loss'])
        if len(logs) > 0:
            return float(list(logs.values())[0])
    except Exception:
        pass
    return float('nan')


def train(model, opt, train_sampler, train_loader, val_loaders, logger,
          border, start_epoch, start_step, best_metric, max_epochs):

    current_step = int(start_step)
    print_freq = int(get_train_opt(opt, 'checkpoint_print', 100))
    val_freq = int(get_train_opt(opt, 'checkpoint_test', get_train_opt(opt, 'val_every', 1)))

    if print_freq <= 0:
        raise ValueError('checkpoint_print must be > 0 if file logging is enabled.')
    if val_freq <= 0:
        raise ValueError('Validation frequency must be > 0. Set train.checkpoint_test or train.val_every.')

    num_batches = len(train_loader)

    for epoch in range(int(start_epoch), int(max_epochs)):
        epoch_start = time.time()
        last_log_time = epoch_start
        last_log_iter = 0

        epoch_loss_sum = 0.0
        epoch_loss_count = 0

        if logger is not None:
            logger.info('EPOCH {:03d}/{:03d} START | steps/epoch={:,d} current_step={:,d}'.format(
                epoch, max_epochs - 1, num_batches, current_step
            ))

        for batch_idx, train_data in enumerate(train_loader, start=1):
            current_step += 1

            model.feed_data(train_data)
            model.optimize_parameters(current_step)

            loss_now = current_train_loss(model)
            if math.isfinite(loss_now):
                epoch_loss_sum += loss_now
                epoch_loss_count += 1

            model.update_learning_rate()

            should_log = (
                batch_idx == 1 or
                batch_idx % print_freq == 0 or
                batch_idx == num_batches
            )

            if logger is not None and should_log:
                now = time.time()
                elapsed_epoch = now - epoch_start
                elapsed_recent = now - last_log_time

                avg_speed = batch_idx / max(elapsed_epoch, 1e-12)
                recent_iters = batch_idx - last_log_iter
                recent_speed = recent_iters / max(elapsed_recent, 1e-12)

                progress = 100.0 * batch_idx / max(1, num_batches)

                logs = model.current_log()
                msg = (
                    'TRAIN epoch={:03d}/{:03d} iter={:05d}/{:05d} step={:,d} '
                    'progress={:5.1f}% lr={:.3e} speed={:.2f}it/s recent={:.2f}it/s'
                ).format(
                    epoch,
                    max_epochs - 1,
                    batch_idx,
                    num_batches,
                    current_step,
                    progress,
                    current_lr(model),
                    avg_speed,
                    recent_speed,
                )

                for key, value in logs.items():
                    try:
                        msg += ' {}={:.4e}'.format(key, float(value))
                    except Exception:
                        msg += ' {}={}'.format(key, value)

                logger.info(msg)
                last_log_time = now
                last_log_iter = batch_idx

        epoch_train_loss = epoch_loss_sum / max(1, epoch_loss_count)

        epoch_seconds = time.time() - epoch_start
        if logger is not None:
            logger.info(
                'EPOCH {:03d}/{:03d} DONE  step={:,d} lr={:.3e} train_loss_avg={:.6e} time={} speed={:.2f}it/s'.format(
                    epoch,
                    max_epochs - 1,
                    current_step,
                    current_lr(model),
                    epoch_train_loss,
                    f'{epoch_seconds:.0f}s',
                    num_batches / max(epoch_seconds, 1e-12),
                )
            )

        if ((epoch + 1) % val_freq == 0):
            metrics = validate(model, val_loaders, opt, border, logger, epoch, current_step)
            metric_value = float(metrics['selection_value'])
            improved = metric_value > float(best_metric)

            if improved:
                best_metric = metric_value
                save_best_checkpoint(model, opt, epoch, current_step, metrics, best_metric, logger)
            else:
                if logger is not None:
                    logger.info('SAVE  no improvement | current={:.6f} best={:.6f}'.format(metric_value, best_metric))

            append_metrics_csv(opt, {
                'time': now_string(),
                'epoch': epoch,
                'step': current_step,
                'lr': current_lr(model),
                'train_loss': epoch_train_loss,
                'val_psnr': metrics['psnr'],
                'val_ssim': metrics['ssim'],
                'selection_metric': metrics['selection_metric'],
                'selection_value': metrics['selection_value'],
                'is_best': int(improved),
                'num_val_images': metrics['num_images'],
                'seconds': metrics['seconds'],
            })

    if logger is not None:
        logger.info('=' * 100)
        logger.info('TRAINING FINISHED | finished_at={} | best_metric={:.6f}'.format(now_string(), best_metric))
        logger.info('=' * 100)


def main():
    args = parse_args()

    opt, seed, deterministic, border, start_epoch, start_step, best_metric, logger = initialize(args)
    device = setup_device()

    max_epochs = args.epochs
    if max_epochs is None:
        max_epochs = int(get_train_opt(opt, 'max_epochs', 100))

    train_sampler, train_loader, val_loaders = create_dataloaders(opt, logger, seed)

    train_opt = opt['train']
    if train_opt.get('G_scheduler_type') == 'MultiStepLR':
        if train_opt.get('G_scheduler_milestones') is None:
            train_opt['G_scheduler_milestones'] = [
                epoch * len(train_loader) for epoch in (50, 80, 90, 95)
            ]
        if train_opt.get('G_scheduler_gamma') is None:
            train_opt['G_scheduler_gamma'] = 0.5

    model = define_Model(opt, device=device)
    if logger is not None:
        logger.info(model.info_network())

    model.init_train()

    train(
        model=model,
        opt=opt,
        train_sampler=train_sampler,
        train_loader=train_loader,
        val_loaders=val_loaders,
        logger=logger,
        border=border,
        start_epoch=start_epoch,
        start_step=start_step,
        best_metric=best_metric,
        max_epochs=max_epochs,
    )


if __spec__ is None and __package__ is None:
    main()

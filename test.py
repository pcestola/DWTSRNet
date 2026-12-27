import argparse
import csv
import logging
import math
import os
import random
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import utils_image as util
from utils import utils_option as option

from data.select_dataset import define_Dataset
from models.select_model import define_Model

warnings.filterwarnings("default")


def get_test_opt(opt, key, default=None):
    for section in ('test', 'train'):
        if section in opt and key in opt[section]:
            return opt[section][key]
    return default


def parse_gpu_list(value):
    if value is None:
        return []
    return [int(item) for item in str(value).split(',') if item.strip()]


def query_free_gpus(exclude=None):
    exclude = set(exclude or [])
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception as exc:
        raise RuntimeError('Failed to run nvidia-smi for automatic GPU selection.') from exc

    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible_set = set(parse_gpu_list(visible)) if visible else None

    candidates = []
    for line in result.stdout.strip().split('\n'):
        if not line.strip():
            continue
        idx, mem = map(int, line.split(','))
        if idx not in exclude and (visible_set is None or idx in visible_set):
            candidates.append((mem, idx))

    return sorted(candidates, key=lambda item: (-item[0], item[1]))


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a DWTSRNet checkpoint on one GPU.')
    parser.add_argument('experiment_root', help='Experiment directory containing models/ and options/.')
    parser.add_argument('--opt',
                        help='Configuration JSON. If omitted, the newest JSON inside <experiment_root>/options is used.')
    parser.add_argument('--weights', help='Checkpoint to evaluate. Overrides config/default checkpoint.')
    parser.add_argument('--checkpoint-label', default='best',
                        help='Checkpoint label when --weights is not set. Default: best -> best_G.pth.')
    parser.add_argument('--legacy-last', action='store_true',
                        help='Load last numeric KAIR checkpoint instead of best_G.pth.')
    parser.add_argument('--scale', type=int, help='Crop border. Defaults to config scale.')
    parser.add_argument('--seed', type=int, help='Test seed.')
    parser.add_argument('--gpu', default='auto', help='Physical GPU id, "auto", or "env". Default: auto.')
    parser.add_argument('--exclude-gpus', default='', help='Comma-separated physical GPU ids to exclude when --gpu auto.')
    parser.add_argument('--lpips', choices=['none', 'vgg'], help='LPIPS backbone (default: vgg).')
    return parser.parse_args()


def setup_device(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this test script.')

    if args.gpu == 'auto':
        candidates = query_free_gpus(exclude=parse_gpu_list(args.exclude_gpus))
        if not candidates:
            raise RuntimeError('No available GPU found for automatic selection.')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(candidates[0][1])
    elif args.gpu != 'env':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(int(args.gpu))

    torch.cuda.set_device(0)
    return torch.device('cuda', 0)


def set_reproducibility(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')

    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def resolve_experiment_root(path):
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError('Experiment root does not exist: {}'.format(root))

    for folder in ('models', 'options'):
        if not (root / folder).is_dir():
            raise NotADirectoryError(f'Experiment root must contain a {folder}/ directory: {root / folder}')
    return root


def find_option_file(experiment_root, opt_override=None):
    if opt_override is not None:
        opt_path = Path(opt_override).expanduser()
        if not opt_path.is_absolute():
            candidate = experiment_root / opt_path
            opt_path = candidate if candidate.exists() else opt_path
        opt_path = opt_path.resolve()
        if not opt_path.is_file():
            raise FileNotFoundError('Option file not found: {}'.format(opt_path))
        return opt_path

    options_dir = experiment_root / 'options'
    files = (p for p in options_dir.glob('*.json') if '.bak_' not in p.name)
    latest = max(files, key=lambda p: (p.stat().st_mtime, p.name), default=None)
    if latest is None:
        raise FileNotFoundError('No .json option file found inside {}'.format(options_dir))

    return latest.resolve()


def choose_checkpoint(args, opt):
    paths = opt['path']
    models = paths['models']
    if args.weights is not None:
        path_g, path_e = args.weights, None
    else:
        label = args.checkpoint_label
        path_g = os.path.join(models, f'{label}_G.pth')
        if args.legacy_last or not os.path.isfile(path_g):
            _, path_g = option.find_last_checkpoint(models, net_type='G')
            _, path_e = option.find_last_checkpoint(models, net_type='E')
        else:
            path_e = os.path.join(models, f'{label}_E.pth')
            if not os.path.isfile(path_e):
                path_e = None

    paths.update(pretrained_netG=path_g, pretrained_netE=path_e, pretrained_optimizerG=None)
    return path_g


def setup_logger(opt):
    logger = logging.getLogger('test')
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter('%(message)s')
    fh = logging.FileHandler(opt['path']['test_log'], mode='w')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger


def initialize(args):
    root = resolve_experiment_root(args.experiment_root)
    opt_path = find_option_file(root, args.opt)
    args.experiment_root = str(root)
    opt = option.parse(str(opt_path), is_train=False)
    paths = opt.setdefault('path', {})
    paths.update(task=str(root), log=str(root), models=str(root / 'models'),
                 options=str(root / 'options'))
    opt['experiment_root'] = str(root)

    if 'datasets' not in opt:
        raise ValueError('Config must contain a datasets section.')
    if not any(phase.startswith('test') for phase in opt['datasets']):
        raise ValueError('Test config must contain datasets["test"] or datasets["test_*"].')

    opt.update(dist=False, rank=0, world_size=1)
    if choose_checkpoint(args, opt) is None:
        raise FileNotFoundError(f'No checkpoint found. Use --weights or check {root}/models.')

    border = int(args.scale if args.scale is not None else opt.get('scale', 0))
    paths.update(test_log=str(root / 'test.log'), test_summary_csv=str(root / 'test.csv'))
    opt = option.dict_to_nonedict(opt)
    logger = setup_logger(opt)
    seed = args.seed if args.seed is not None else get_test_opt(opt, 'manual_seed')
    seed = int(seed) if seed is not None else 1234
    set_reproducibility(seed)
    return opt, seed, border, logger


def create_test_loader(opt, phase, dataset_opt, logger, seed):
    test_set = define_Dataset(dataset_opt)

    batch_size = int(dataset_opt.get('dataloader_batch_size', get_test_opt(opt, 'batch_size', 8)))
    num_workers = int(dataset_opt.get('dataloader_num_workers', get_test_opt(opt, 'num_workers', 2)))

    loader = DataLoader(
        test_set,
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
        steps = int(math.ceil(float(len(test_set)) / float(batch_size)))
        logger.info('DATA test  phase={:<12} name={:<20} images={:,d} batch={} workers={} steps={:,d}'.format(
            phase, dataset_opt.get('name', phase), len(test_set), batch_size, num_workers, steps
        ))

    return loader


def create_test_loaders(opt, logger, seed):
    loaders = []
    ignored = []

    for phase, dataset_opt in opt['datasets'].items():
        if phase.startswith('test'):
            loader = create_test_loader(opt, phase, dataset_opt, logger, seed)
            loaders.append((phase, dataset_opt.get('name', phase), loader))
        else:
            ignored.append(phase)

    if logger is not None and ignored:
        logger.info('DATA ignored by test.py: {}'.format(', '.join(ignored)))

    if not loaders:
        raise ValueError('No test dataloader was created. Missing datasets["test"] or datasets["test_*"].')

    return loaders


def ensure_bchw(x):
    return x.unsqueeze(1) if x.ndim == 3 else x


def tensor_to_metric_image(tensor):
    return util.tensor2uint(tensor)


def maybe_to_y(img):
    if img.ndim == 3 and img.shape[2] == 3:
        return util.rgb2ycbcr(img)
    elif img.ndim == 2:
        return util.rgb2ycbcr_grayscale(img)
    return img


def make_lpips_input(batch, device):
    batch = ensure_bchw(batch).float()
    if batch.shape[1] == 1:
        batch = batch.repeat(1, 3, 1, 1)
    elif batch.shape[1] > 3:
        batch = batch[:, :3]
    batch = batch.to(device, non_blocking=True).clamp(0, 1)
    return batch * 2.0 - 1.0


def build_lpips_models(lpips_mode, device, logger):
    if lpips_mode == 'none':
        return {}

    try:
        import lpips
    except Exception as exc:
        raise ImportError('LPIPS requested but package "lpips" is not available.') from exc

    vgg = lpips.LPIPS(net='vgg').to(device).eval()
    if logger is not None:
        logger.info('LPIPS models loaded: lpips_vgg')
    return {'lpips_vgg': vgg}


def empty_accumulator():
    return {
        'num_images': 0,
        'psnr_sum': 0.0,
        'ssim_sum': 0.0,
        'psnr_y_sum': 0.0,
        'ssim_y_sum': 0.0,
        'lpips_vgg_sum': 0.0,
        'has_y': False,
        'has_lpips_vgg': False,
    }


def update_accumulator(acc, e_img, h_img, border, compute_y_metrics):
    acc['num_images'] += 1
    acc['psnr_sum'] += float(util.calculate_psnr(e_img, h_img, border=border))
    acc['ssim_sum'] += float(util.calculate_ssim(e_img, h_img, border=border))
    if compute_y_metrics:
        e_y = maybe_to_y(e_img)
        h_y = maybe_to_y(h_img)
        acc['psnr_y_sum'] += float(util.calculate_psnr(e_y, h_y, border=border))
        acc['ssim_y_sum'] += float(util.calculate_ssim(e_y, h_y, border=border))
        acc['has_y'] = True


def update_lpips_accumulator(acc, lpips_values):
    for key, values in lpips_values.items():
        if key == 'lpips_vgg':
            acc['lpips_vgg_sum'] += float(sum(values))
            acc['has_lpips_vgg'] = True


def finalize_accumulator(acc, seconds=None):
    n = max(1, int(acc['num_images']))
    out = {
        'num_images': int(acc['num_images']),
        'psnr': float(acc['psnr_sum'] / n),
        'ssim': float(acc['ssim_sum'] / n),
        'psnr_y': float(acc['psnr_y_sum'] / n) if acc['has_y'] else None,
        'ssim_y': float(acc['ssim_y_sum'] / n) if acc['has_y'] else None,
        'lpips_vgg': float(acc['lpips_vgg_sum'] / n) if acc['has_lpips_vgg'] else None,
    }
    if seconds is not None:
        out['seconds'] = float(seconds)
        out['images_per_second'] = float(acc['num_images'] / max(seconds, 1e-12))
    return out


def merge_accumulators(dst, src):
    for key in ['num_images', 'psnr_sum', 'ssim_sum', 'psnr_y_sum', 'ssim_y_sum', 'lpips_vgg_sum']:
        dst[key] += src[key]
    dst['has_y'] = dst['has_y'] or src['has_y']
    dst['has_lpips_vgg'] = dst['has_lpips_vgg'] or src['has_lpips_vgg']


def save_csv(path, data):
    common_fields = ('created_at', 'checkpoint', 'border', 'compute_y_metrics')
    common = {key: data.get(key) for key in common_fields}
    fields = [*common, 'scope', 'dataset', 'num_images', 'psnr', 'ssim', 'psnr_y', 'ssim_y',
              'lpips_vgg', 'seconds', 'images_per_second']
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, metrics in data['datasets'].items():
            writer.writerow({**common, 'scope': 'dataset', 'dataset': name, **metrics})
        writer.writerow({**common, 'scope': 'overall', 'dataset': 'overall', **data['overall']})


def format_metrics(metrics):
    text = ('images={num_images:,d} time={seconds:.2f}s speed={images_per_second:.2f}img/s '
            'psnr={psnr:.4f} ssim={ssim:.6f}').format(**metrics)
    if metrics['psnr_y'] is not None:
        text += ' psnr_y={psnr_y:.4f} ssim_y={ssim_y:.6f}'.format(**metrics)
    if metrics['lpips_vgg'] is not None:
        text += ' lpips_vgg={lpips_vgg:.6f}'.format(**metrics)
    return text


def test(model, opt, test_loaders, logger, border, lpips_models):
    device = next(model.netG.parameters()).device
    compute_y_metrics = bool(get_test_opt(opt, 'compute_y_metrics', True))
    overall_start = time.time()
    overall_acc = empty_accumulator()

    summary = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint': opt['path'].get('pretrained_netG', None),
        'border': int(border),
        'compute_y_metrics': bool(compute_y_metrics),
        'datasets': {},
    }

    if logger is not None:
        logger.info('')
        logger.info('=' * 100)
        logger.info('TEST START')
        logger.info('=' * 100)

    for phase, dataset_name, loader in test_loaders:
        dataset_start = time.time()
        dataset_acc = empty_accumulator()

        if logger is not None:
            logger.info('DATASET START name={} phase={} batches={:,d}'.format(dataset_name, phase, len(loader)))

        for data in loader:
            model.feed_data(data)
            model.test()
            results = model.current_results(need_H=True)

            e_batch = ensure_bchw(results['E'])
            h_batch = ensure_bchw(results['H'])
            batch_size = int(e_batch.size(0))

            lpips_values = {}
            if lpips_models:
                e_lpips = make_lpips_input(e_batch, device=device)
                h_lpips = make_lpips_input(h_batch, device=device)
                with torch.no_grad():
                    for key, fn in lpips_models.items():
                        lpips_values[key] = fn(e_lpips, h_lpips).view(-1).detach().cpu().tolist()
                update_lpips_accumulator(dataset_acc, lpips_values)

            for b in range(batch_size):
                e_img = tensor_to_metric_image(e_batch[b].squeeze())
                h_img = tensor_to_metric_image(h_batch[b].squeeze())
                update_accumulator(dataset_acc, e_img, h_img, border, compute_y_metrics)

        dataset_seconds = time.time() - dataset_start
        merge_accumulators(overall_acc, dataset_acc)
        dataset_summary = finalize_accumulator(dataset_acc, seconds=dataset_seconds)
        summary['datasets'][dataset_name] = dataset_summary

        if logger is not None:
            logger.info(f'DATASET DONE  name={dataset_name} {format_metrics(dataset_summary)}')

    overall_seconds = time.time() - overall_start
    summary['overall'] = finalize_accumulator(overall_acc, seconds=overall_seconds)

    save_csv(opt['path']['test_summary_csv'], summary)

    if logger is not None:
        logger.info('')
        logger.info('=' * 100)
        logger.info('OVERALL ' + format_metrics(summary['overall']))
        logger.info('SUMMARY {}'.format(opt['path']['test_summary_csv']))
        logger.info('=' * 100)

    return summary


def main():
    args = parse_args()
    opt, seed, border, logger = initialize(args)
    device = setup_device(args)

    lpips_mode = args.lpips
    if lpips_mode is None:
        lpips_mode = str(get_test_opt(opt, 'lpips', 'vgg')).lower()
    if lpips_mode not in ('none', 'vgg'):
        raise ValueError('Invalid LPIPS mode [{}]. Use none/vgg.'.format(lpips_mode))

    test_loaders = create_test_loaders(opt, logger, seed)
    try:
        model = define_Model(opt, device=device)
    except TypeError:
        model = define_Model(opt)
    model.load()
    lpips_models = build_lpips_models(lpips_mode, device, logger)
    test(model, opt, test_loaders, logger, border, lpips_models)


if __spec__ is None and __package__ is None:
    main()

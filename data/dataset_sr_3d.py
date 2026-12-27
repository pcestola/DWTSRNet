import os
import re
import random
import numpy as np
import torch
import torch.utils.data as data
import utils.utils_image as util


def get_image_paths_natural(dataroot, get_image_paths_func):
    paths = get_image_paths_func(dataroot)
    if paths is None:
        return None

    def natural_key(p):
        name = os.path.basename(p)
        m = re.search(r'(?:img|image)_(\d+)_(\d+)', name)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        nums = re.findall(r'\d+', name)
        if nums:
            return tuple(int(x) for x in nums)
        return (name.lower(),)
    return sorted(paths, key=natural_key)


def parse_nm(path):
    name = os.path.basename(path)
    m = re.search(r'(?:img|image)_(\d+)_(\d+)', name)
    if not m:
        raise ValueError(f"Invalid filename (expected img_n_m.* or image_n_m.*): {name}")
    return int(m.group(1)), int(m.group(2))


def ensure_2d(img):
    if img.ndim == 3 and img.shape[2] == 1:
        return img[..., 0]
    return img


def center_crop_to(img, Ht, Wt):
    img = ensure_2d(img)
    h, w = img.shape[:2]
    top = max(0, (h - Ht) // 2)
    left = max(0, (w - Wt) // 2)
    return img[top:top+Ht, left:left+Wt]


def random_crop_2d(img, h0, w0, hh, ww):
    img = ensure_2d(img)
    return img[h0:h0+hh, w0:w0+ww]


def to_gray_tensor(img):
    img = ensure_2d(img)
    return torch.from_numpy(np.ascontiguousarray(img)).float()


class DatasetSR3D(data.Dataset):

    def __init__(self, opt):
        super(DatasetSR3D, self).__init__()
        self.opt = opt
        self.n_channels = 1
        self.sf = opt.get('scale', 4)
        self.patch_size = opt.get('H_size') or 128
        self.L_size = self.patch_size // self.sf
        self.phase = opt.get('phase', 'train')

        paths_H = get_image_paths_natural(opt['dataroot_H'], util.get_image_paths)
        paths_L = get_image_paths_natural(opt['dataroot_L'], util.get_image_paths)

        assert paths_H, 'Error: H path is empty.'
        assert paths_L, 'Error: L path is empty.'

        self.H_map, self.L_map = {}, {}
        for p in paths_H:
            self.H_map[parse_nm(p)] = p
        for p in paths_L:
            self.L_map[parse_nm(p)] = p

        self.keys = sorted(set(self.L_map.keys()).intersection(self.H_map.keys()))
        assert self.keys, "No matching LR and HR slices for any volume and slice index."

        if len(self.keys) != len(paths_H) or len(self.keys) != len(paths_L):
            miss_H = sorted(set(self.L_map.keys()) - set(self.H_map.keys()))[:5]
            miss_L = sorted(set(self.H_map.keys()) - set(self.L_map.keys()))[:5]
            if miss_H:
                print(f"[WARN] Missing HR slices (sample keys): {miss_H}")
            if miss_L:
                print(f"[WARN] Missing LR slices (sample keys): {miss_L}")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        n, m = self.keys[index]

        H_path = self.H_map[(n, m)]
        img_H = util.imread_uint(H_path, self.n_channels)
        img_H = util.uint2single(img_H)
        img_H = ensure_2d(img_H)
        img_H = util.modcrop(img_H, self.sf)

        def pick_L(n, m_candidate):
            key = (n, m_candidate)
            return self.L_map[key] if key in self.L_map else self.L_map[(n, m)]

        L_prev_path = pick_L(n, m - 1)
        L_curr_path = pick_L(n, m)
        L_next_path = pick_L(n, m + 1)

        img_L_prev = util.uint2single(util.imread_uint(L_prev_path, self.n_channels))
        img_L_curr = util.uint2single(util.imread_uint(L_curr_path, self.n_channels))
        img_L_next = util.uint2single(util.imread_uint(L_next_path, self.n_channels))

        img_L_prev = ensure_2d(img_L_prev)
        img_L_curr = ensure_2d(img_L_curr)
        img_L_next = ensure_2d(img_L_next)

        if self.phase == 'train':
            Hmin = min(img_L_prev.shape[0], img_L_curr.shape[0], img_L_next.shape[0])
            Wmin = min(img_L_prev.shape[1], img_L_curr.shape[1], img_L_next.shape[1])
            img_L_prev = center_crop_to(img_L_prev, Hmin, Wmin)
            img_L_curr = center_crop_to(img_L_curr, Hmin, Wmin)
            img_L_next = center_crop_to(img_L_next, Hmin, Wmin)

            H_L, W_L = img_L_curr.shape[:2]
            L_size = min(self.L_size, H_L, W_L)
            rnd_h = random.randint(0, max(0, H_L - L_size))
            rnd_w = random.randint(0, max(0, W_L - L_size))

            img_L_prev = random_crop_2d(img_L_prev, rnd_h, rnd_w, L_size, L_size)
            img_L_curr = random_crop_2d(img_L_curr, rnd_h, rnd_w, L_size, L_size)
            img_L_next = random_crop_2d(img_L_next, rnd_h, rnd_w, L_size, L_size)

            rnd_h_H, rnd_w_H = int(rnd_h * self.sf), int(rnd_w * self.sf)
            patch_size_H = L_size * self.sf
            patch_size_H = min(patch_size_H,
                               img_H.shape[0] - rnd_h_H,
                               img_H.shape[1] - rnd_w_H)
            img_H = img_H[rnd_h_H:rnd_h_H + patch_size_H,
                          rnd_w_H:rnd_w_H + patch_size_H]

            mode = random.randint(0, 7)
            img_L_prev = util.augment_img(img_L_prev, mode=mode)
            img_L_curr = util.augment_img(img_L_curr, mode=mode)
            img_L_next = util.augment_img(img_L_next, mode=mode)
            img_H = util.augment_img(img_H, mode=mode)

        ten_L_prev = to_gray_tensor(img_L_prev)
        ten_L_curr = to_gray_tensor(img_L_curr)
        ten_L_next = to_gray_tensor(img_L_next)
        ten_H = to_gray_tensor(img_H)

        L_seq = torch.stack([ten_L_prev, ten_L_curr, ten_L_next], dim=0)

        return {
            'L': L_seq,
            'H': ten_H,
            'L_path': [L_prev_path, L_curr_path, L_next_path],
            'H_path': H_path,
            'index': index,
            'key': (n, m),
        }

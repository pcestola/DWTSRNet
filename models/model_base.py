import os
import torch
from utils.utils_bnorm import merge_bn, tidy_sequential
from torch.nn.parallel import DataParallel, DistributedDataParallel


class ModelBase():
    def __init__(self, opt, device=None):
        self.opt = opt
        self.save_dir = opt['path']['models']
        if device is not None:
            self.device = device
        else:
            self.device = torch.device('cuda' if torch.cuda.device_count() > 0 else 'cpu')
        self.is_train = opt['is_train']
        self.schedulers = []

    def init_train(self):
        pass

    def load(self):
        pass

    def save(self, label):
        pass

    def define_loss(self):
        pass

    def define_optimizer(self):
        pass

    def define_scheduler(self):
        pass

    def feed_data(self, data):
        pass

    def optimize_parameters(self):
        pass

    def current_visuals(self):
        pass

    def current_losses(self):
        pass

    def update_learning_rate(self):
        for scheduler in self.schedulers:
            scheduler.step()

    def current_learning_rate(self):
        return self.G_optimizer.param_groups[0]['lr']

    def requires_grad(self, model, flag=True):
        for p in model.parameters():
            p.requires_grad = flag

    def print_network(self):
        pass

    def info_network(self):
        pass

    def print_params(self):
        pass

    def info_params(self):
        pass

    def get_bare_model(self, network):
        if isinstance(network, (DataParallel, DistributedDataParallel)):
            network = network.module
        return network

    def model_to_device(self, network):
        network = network.to(self.device)
        if self.opt['dist']:
            find_unused_parameters = self.opt.get('find_unused_parameters', True)
            use_static_graph = self.opt.get('use_static_graph', False)
            network = DistributedDataParallel(network, device_ids=[torch.cuda.current_device()], find_unused_parameters=find_unused_parameters)
            if use_static_graph:
                print('Using static graph. Make sure that "unused parameters" will not change during training loop.')
                network._set_static_graph()
        else:
            if torch.cuda.device_count() > 1 and len(self.opt.get('gpu_ids', [])) > 1:
                network = DataParallel(network)
        return network

    def describe_network(self, network, mode=0):
        network = self.get_bare_model(network)
        msg = '\n'
        msg += 'Network: {}'.format(network.__class__.__name__) + '\n'
        msg += 'Parameters: {}'.format(sum(map(lambda x: x.numel(), network.parameters()))) + '\n'
        return msg

    def describe_params(self, network):
        network = self.get_bare_model(network)
        msg = '\n'
        msg += ' | {:^6s} | {:^6s} | {:^6s} | {:^6s} || {:<20s}'.format('mean', 'min', 'max', 'std', 'shape', 'param_name') + '\n'
        for name, param in network.state_dict().items():
            if not 'num_batches_tracked' in name:
                v = param.data.clone().float()
                msg += ' | {:>6.3f} | {:>6.3f} | {:>6.3f} | {:>6.3f} | {} || {:s}'.format(v.mean(), v.min(), v.max(), v.std(), v.shape, name) + '\n'
        return msg

    def save_network(self, save_dir, network, network_label, iter_label):
        save_filename = '{}_{}.pth'.format(iter_label, network_label)
        save_path = os.path.join(save_dir, save_filename)
        network = self.get_bare_model(network)
        state_dict = network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, save_path)

    def load_network(self, load_path, network, strict=True, param_key='params'):
        net = self.get_bare_model(network)

        ckpt = torch.load(load_path, map_location='cpu')

        if isinstance(ckpt, dict):
            sd = (ckpt.get(param_key) if isinstance(ckpt.get(param_key), dict) else None)
            if sd is None:
                for k in ['params_ema', 'state_dict', 'model', 'params', 'netG', 'G', 'ema']:
                    if k in ckpt and isinstance(ckpt[k], dict):
                        sd = ckpt[k]
                        break
            if sd is None:
                sd = ckpt
        else:
            raise RuntimeError(f"Unrecognized checkpoint format: {load_path}")

        src = {k.replace('module.', ''): v for k, v in sd.items()}

        if strict:
            net.load_state_dict(src, strict=True)
            print(f"[WEIGHTS][STRICT] Loaded {len(src)} tensors from {load_path}")
            return

        tgt = net.state_dict()
        compatible = {}
        for k, v in src.items():
            if k in tgt:
                if tgt[k].shape == v.shape:
                    compatible[k] = v

        net.load_state_dict(compatible, strict=False)

    def save_optimizer(self, save_dir, optimizer, optimizer_label, iter_label):
        save_filename = '{}_{}.pth'.format(iter_label, optimizer_label)
        save_path = os.path.join(save_dir, save_filename)
        torch.save(optimizer.state_dict(), save_path)

    def load_optimizer(self, load_path, optimizer):
        optimizer.load_state_dict(torch.load(load_path, map_location=lambda storage, loc: storage.cuda(torch.cuda.current_device())))

    def update_E(self, decay=0.999):
        netG = self.get_bare_model(self.netG)
        netG_params = dict(netG.named_parameters())
        netE_params = dict(self.netE.named_parameters())
        for k in netG_params.keys():
            netE_params[k].data.mul_(decay).add_(netG_params[k].data, alpha=1-decay)

    def merge_bnorm_train(self):
        merge_bn(self.netG)
        tidy_sequential(self.netG)
        self.define_optimizer()
        self.define_scheduler()

    def merge_bnorm_test(self):
        merge_bn(self.netG)
        tidy_sequential(self.netG)

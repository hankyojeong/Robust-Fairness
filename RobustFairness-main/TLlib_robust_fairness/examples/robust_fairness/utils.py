"""
@author: Baixu Chen
@contact: cbx_99_hasta@outlook.com
"""
import copy
import random
import sys
import time
import timm
import tqdm
import torch
import torch.nn as nn
import torchvision.transforms as T
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Sampler, Subset, ConcatDataset
from collections import defaultdict


sys.path.append('../../..')
sys.path.append('../..')
from tllib.modules import Classifier as ClassifierBase
import tllib.vision.datasets as datasets
import tllib.vision.models as models
import tllib.normalization.ibn as ibn_models
from tllib.vision.transforms import ResizeImage
from tllib.utils.metric import accuracy, ConfusionMatrix
from tllib.utils.meter import AverageMeter, ProgressMeter



def get_model_names():
    return sorted(name for name in models.__dict__ if
                  name.islower() and not name.startswith("__") and callable(models.__dict__[name])) + \
           sorted(name for name in ibn_models.__dict__ if
                  name.islower() and not name.startswith("__") and callable(ibn_models.__dict__[name])) + \
           timm.list_models()


def get_model(model_name, pretrain=True):
    if model_name in models.__dict__:
        # load models from tllib.vision.models
        backbone = models.__dict__[model_name](pretrained=pretrain)
    else:
        # load models from pytorch-image-models
        backbone = timm.create_model(model_name, pretrained=pretrain)
        try:
            backbone.out_features = backbone.get_classifier().in_features
            backbone.reset_classifier(0, '')
        except:
            backbone.out_features = backbone.head.in_features
            backbone.head = nn.Identity()
    return backbone


def get_robust_model(model_name, norm='linf', eps=1.0):
    if model_name in models.__dict__:
        backbone = models.__dict__[model_name]()
        # load robust pretrained model
        checkpoint = torch.load(f'/home/ydy0415/data/pretrained/robust/{model_name}_{norm}_eps{eps}.ckpt', map_location='cpu')
        sd= checkpoint["model"]
        sd = {k[len('module.model.'):]:v for k,v in sd.items()}
        backbone.load_state_dict(sd, strict=False)
        
        #print(backbone)
    else:
        # load models from pytorch-image-models
        backbone = timm.create_model(model_name)
        try:
            backbone.out_features = backbone.get_classifier().in_features
            backbone.reset_classifier(0, '')
        except:
            backbone.out_features = backbone.head.in_features
            backbone.head = nn.Identity()
    return backbone


def get_dataset_names():
    return sorted(
        name for name in datasets.__dict__
        if not name.startswith("__") and callable(datasets.__dict__[name])
    )


class ConcatDatasetWithDomainLabel(ConcatDataset):
    """ConcatDataset with domain label"""

    def __init__(self, *args, **kwargs):
        super(ConcatDatasetWithDomainLabel, self).__init__(*args, **kwargs)
        self.index_to_domain_id = {}
        domain_id = 0
        start = 0
        for end in self.cumulative_sizes:
            for idx in range(start, end):
                self.index_to_domain_id[idx] = domain_id
            start = end
            domain_id += 1

    def __getitem__(self, index):
        img, target = super(ConcatDatasetWithDomainLabel, self).__getitem__(index)
        domain_id = self.index_to_domain_id[index]
        return img, target, domain_id


def get_dataset(dataset_name, root, task_list=None, split='train', download=True, transform=None, seed=0):
    assert split in ['train', 'val', 'test']
    # load datasets from tllib.vision.datasets
    supported_dataset = ['PACS', 'OfficeHome', 'DomainNet', 'CIFAR10', 'CIFAR100', 'TinyImageNet']
    assert dataset_name in supported_dataset, f"Dataset {dataset_name} not supported. Choose from {supported_dataset}"
    
    # For CIFAR and TinyImageNet, task_list is not needed
    if dataset_name in ['CIFAR10', 'CIFAR100', 'TinyImageNet']:
        task_list = ['']  # Dummy task for uniform processing

    dataset = datasets.__dict__[dataset_name]

    train_split_list = []
    val_split_list = []
    test_split_list = []
    # we follow DomainBed and split each dataset randomly into two parts, with 80% samples and 20% samples
    # respectively, the former (larger) will be used as training set, and the latter will be used as validation set.
    split_ratio = 0.8
    num_classes = 0

    # under domain generalization setting, we use all samples in target domain as test set
    for task in task_list:
        if dataset_name == 'PACS':
            all_split = dataset(root=root, task=task, split='all', download=download, transform=transform)
            num_classes = all_split.num_classes
        elif dataset_name == 'OfficeHome':
            all_split = dataset(root=root, task=task, download=download, transform=transform)
            num_classes = all_split.num_classes
        elif dataset_name == 'DomainNet':
            train_split = dataset(root=root, task=task, split='train', download=download, transform=transform)
            test_split = dataset(root=root, task=task, split='test', download=download, transform=transform)
            num_classes = train_split.num_classes
            all_split = ConcatDataset([train_split, test_split])
        elif dataset_name == 'CIFAR10':
            train_val = dataset(root=root, train=True, download=download, transform=transform)
            test_split = dataset(root=root, train=False, download=download, transform=transform)
            num_classes = 10
            all_split = ConcatDataset([train_val, test_split])
        elif dataset_name == 'CIFAR100':
            train_val = dataset(root=root, train=True, download=download, transform=transform)
            test_split = dataset(root=root, train=False, download=download, transform=transform)
            num_classes = 100
            all_split = ConcatDataset([train_val, test_split])
        elif dataset_name == 'TinyImageNet':
            # TinyImageNet has its own split handling
            if split == 'train':
                all_split = dataset(root=root, split='train', download=download, transform=transform)
            else:  # 'val' or 'test' both use the validation set as test
                all_split = dataset(root=root, split='val', download=download, transform=transform)
            num_classes = 200

        train_split, val_split = split_dataset(all_split, int(len(all_split) * split_ratio), seed)

        train_split_list.append(train_split)
        val_split_list.append(val_split)
        test_split_list.append(all_split)

    train_dataset = ConcatDatasetWithDomainLabel(train_split_list)
    val_dataset = ConcatDatasetWithDomainLabel(val_split_list)
    test_dataset = ConcatDatasetWithDomainLabel(test_split_list)

    dataset_dict = {
        'train': train_dataset,
        'val': val_dataset,
        'test': test_dataset
    }
    return dataset_dict[split], num_classes


def split_dataset(dataset, n, seed=0):
    """
    Return a pair of datasets corresponding to a random split of the given
    dataset, with n data points in the first dataset and the rest in the last,
    using the given random seed
    """
    assert (n <= len(dataset))
    idxes = list(range(len(dataset)))
    np.random.RandomState(seed).shuffle(idxes)
    subset_1 = idxes[:n]
    subset_2 = idxes[n:]
    return Subset(dataset, subset_1), Subset(dataset, subset_2)


def make_class_balanced_dataset(dataset, n_per_class, seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    labels = []

    def extract_labels(ds):
        """재귀적으로 labels 뽑기"""
        if hasattr(ds, "targets"):
            return list(ds.targets)
        elif hasattr(ds, "samples"):
            return [s[1] for s in ds.samples]
        elif hasattr(ds, "data"):  # ImageList/DomainNet
            return [s[1] for s in ds.data]
        elif isinstance(ds, Subset):  # Subset이면 원래 dataset 따라가기
            parent_labels = extract_labels(ds.dataset)
            return [parent_labels[i] for i in ds.indices]
        elif hasattr(ds, "datasets"):  # MultipleDomainsDataset
            all_labels = []
            for sub in ds.datasets:
                all_labels.extend(extract_labels(sub))
            return all_labels
        else:
            raise ValueError(f"Unknown dataset format: {type(ds)}")

    labels = extract_labels(dataset)

    # 클래스별 인덱스 모으기
    class_to_indices = defaultdict(list)
    for idx, label in enumerate(labels):
        class_to_indices[label].append(idx)

    # 균등 샘플링
    balanced_indices = []
    for cls, indices in class_to_indices.items():
        if len(indices) >= n_per_class:
            chosen = random.sample(indices, n_per_class)
        else:
            chosen = random.choices(indices, k=n_per_class)
        balanced_indices.extend(chosen)

    return Subset(dataset, balanced_indices)



def validate(val_loader, model, args, device) -> float:
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    normalizer = InputNormalize(torch.tensor([0.485, 0.456, 0.406]).to(device),
                                torch.tensor([0.229, 0.224, 0.225]).to(device))
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses, top1],
        prefix='Test: ')
    
    # switch to evaluate mode
    model.eval()
    if args.per_class_eval:
        confmat = ConfusionMatrix(args.num_classes)
    else:
        confmat = None

    with torch.no_grad():
        end = time.time()
        for i, data in enumerate(val_loader):
            images, target = data[:2]
            images = images.to(device)
            target = target.to(device)
            
            images = normalizer(images)
                
            # compute output
            output = model(images)
            loss = F.cross_entropy(output, target)

            # measure accuracy and record loss
            acc1, = accuracy(output, target, topk=(1,))
            if confmat:
                confmat.update(target, output.argmax(1))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)

        print(' * Acc@1 {top1.avg:.3f}'.format(top1=top1))
        if confmat:
            class_names = [str(i) for i in range(args.num_classes)]  # or len(confmat.confusion_matrix)
            print(confmat.format(class_names))

    return top1.avg



def validate_rob(val_loader, model, attack, args, device) -> float:
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    normalizer = InputNormalize(torch.tensor([0.485, 0.456, 0.406]).cuda(),
                                torch.tensor([0.229, 0.224, 0.225]).cuda())
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses, top1],
        prefix='Test: ')
    

    # switch to evaluate mode
    model.eval()
    if args.per_class_eval:
        confmat = ConfusionMatrix(args.num_classes)
    else:
        confmat = None

    
    end = time.time()
    for i, data in enumerate(val_loader):
        images, target = data[:2]
        images = images.to(device)
        target = target.to(device)
        
        images_adv, _ = attack.perturb(images, target)
        images_adv = normalizer(images_adv)
        # compute output
        output = model(images_adv)
        loss = F.cross_entropy(output, target)

        # measure accuracy and record loss
        acc1, = accuracy(output, target, topk=(1,))
        if confmat:
            confmat.update(target, output.argmax(1))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1.item(), images.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

    print(' *Rob-Acc@1 {top1.avg:.3f}'.format(top1=top1))
    # if confmat:
    #     class_names = [str(i) for i in range(args.num_classes)]  # or len(confmat.confusion_matrix)
    #     print(confmat.format(class_names))

    return top1.avg


# def validate_pgd(val_loader, model, attack, args, device) -> float:
#     batch_time = AverageMeter('Time', ':6.3f')
#     losses = AverageMeter('Loss', ':.4e')
#     top1 = AverageMeter('Acc@1', ':6.2f')
#     normalizer = InputNormalize(torch.tensor([0.485, 0.456, 0.406]).cuda(),
#                                 torch.tensor([0.229, 0.224, 0.225]).cuda())
#     progress = ProgressMeter(
#         len(val_loader),
#         [batch_time, losses, top1],
#         prefix='AA Test: ')
    

#     # switch to evaluate mode
#     model.eval()
#     if args.per_class_eval:
#         confmat = ConfusionMatrix(65)
#     else:
#         confmat = None

    
#     end = time.time()
#     for i, data in enumerate(val_loader):
#         images, target = data[:2]
#         images = images.to(device)
#         target = target.to(device)
        
#         images_adv, _ = attack.perturb(images, target)
#         #images_adv = autoattack.run_standard_evaluation(images, target, bs=args.batch_size)
#         #print(images_adv==images)# all true
#         #print((images_adv - images)[0].max()) = 0
#         #print((images_adv-images).max())
#         images_adv = normalizer(images_adv)
        
#         # compute output
#         output = model(images_adv)
#         loss = F.cross_entropy(output, target)

#         # measure accuracy and record loss
#         acc1, = accuracy(output, target, topk=(1,))
#         if confmat:
#             confmat.update(target, output.argmax(1))
#         losses.update(loss.item(), images.size(0))
#         top1.update(acc1.item(), images.size(0))

#         # measure elapsed time
#         batch_time.update(time.time() - end)
#         end = time.time()

#         if i % args.print_freq == 0:
#             progress.display(i)

#     print(' *PGD-Acc@1 {top1.avg:.3f}'.format(top1=top1))
#     if confmat:
#         class_names = [str(i) for i in range(65)]  # or len(confmat.confusion_matrix)
#         print(confmat.format(class_names))

#     return top1.avg



def validate_aa(val_loader, model, autoattack, args, device) -> float:
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    normalizer = InputNormalize(torch.tensor([0.485, 0.456, 0.406]).cuda(),
                                torch.tensor([0.229, 0.224, 0.225]).cuda())
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses, top1],
        prefix='AA Test: ')
    

    # switch to evaluate mode
    model.eval()
    if args.per_class_eval:
        confmat = ConfusionMatrix(args.num_classes)
    else:
        confmat = None

    
    end = time.time()
    for i, data in enumerate(val_loader):
        images, target = data[:2]
        images = images.to(device)
        target = target.to(device)
        
        #images_adv, _ = attack.perturb(images, target)
        images_adv = autoattack.run_standard_evaluation(images, target, bs=args.batch_size)
        #print(images_adv==images)# all true
        #print((images_adv - images)[0].max()) = 0
        #print((images_adv-images).max())
        images_adv = normalizer(images_adv)
        
        # compute output
        output = model(images_adv)
        loss = F.cross_entropy(output, target)

        # measure accuracy and record loss
        acc1, = accuracy(output, target, topk=(1,))
        if confmat:
            confmat.update(target, output.argmax(1))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1.item(), images.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

    print(' *AA-Acc@1 {top1.avg:.3f}'.format(top1=top1))
    if confmat:
        class_names = [str(i) for i in range(args.num_classes)]  # or len(confmat.confusion_matrix)
        print(confmat.format(class_names))

    return top1.avg


def get_train_transform(resizing='default', scale=(0.08, 1.0), ratio=(3. / 4., 4. / 3.), random_horizontal_flip=True,
                        random_color_jitter=False, resize_size=224, norm_mean=(0.485, 0.456, 0.406),
                        norm_std=(0.229, 0.224, 0.225), auto_augment=None):
    """
    resizing mode:
        - default: resize the image to 256 and take a random resized crop of size 224;
        - cen.crop: resize the image to 256 and take the center crop of size 224;
        - res: resize the image to 224;
    """
    transformed_img_size = 224
    if resizing == 'default':
        transform = T.Compose([
            ResizeImage(256),
            T.RandomResizedCrop(224, scale=scale, ratio=ratio)
        ])
    elif resizing == 'cen.crop':
        transform = T.Compose([
            ResizeImage(256),
            T.CenterCrop(224)
        ])
    elif resizing == 'ran.crop':
        transform = T.Compose([
            ResizeImage(256),
            T.RandomCrop(224)
        ])
    elif resizing == 'res.':
        transform = ResizeImage(resize_size)
        transformed_img_size = resize_size
    else:
        raise NotImplementedError(resizing)
    transforms = [transform]
    if random_horizontal_flip:
        transforms.append(T.RandomHorizontalFlip())
    if auto_augment:
        aa_params = dict(
            translate_const=int(transformed_img_size * 0.45),
            img_mean=tuple([min(255, round(255 * x)) for x in norm_mean]),
            interpolation=Image.BILINEAR
        )
        if auto_augment.startswith('rand'):
            transforms.append(rand_augment_transform(auto_augment, aa_params))
        else:
            transforms.append(auto_augment_transform(auto_augment, aa_params))
    elif random_color_jitter:
        transforms.append(T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5))
    transforms.extend([
        T.ToTensor(),
        #T.Normalize(mean=norm_mean, std=norm_std)
    ])
    return T.Compose(transforms)


def get_val_transform(resizing='default', resize_size=224,
                      norm_mean=(0.485, 0.456, 0.406), norm_std=(0.229, 0.224, 0.225)):
    """
    resizing mode:
        - default: resize the image to 256 and take the center crop of size 224;
        – res.: resize the image to 224
    """
    if resizing == 'default':
        transform = T.Compose([
            ResizeImage(256),
            T.CenterCrop(224),
        ])
    elif resizing == 'res.':
        transform = ResizeImage(resize_size)
    else:
        raise NotImplementedError(resizing)
    return T.Compose([
        transform,
        T.ToTensor(),
        #T.Normalize(mean=norm_mean, std=norm_std)
    ])


def collect_feature(data_loader, feature_extractor: nn.Module, device: torch.device,
                    max_num_features=None) -> torch.Tensor:
    """
    Fetch data from `data_loader`, and then use `feature_extractor` to collect features. This function is
    specific for domain generalization because each element in data_loader is a tuple
    (images, labels, domain_labels).

    Args:
        data_loader (torch.utils.data.DataLoader): Data loader.
        feature_extractor (torch.nn.Module): A feature extractor.
        device (torch.device)
        max_num_features (int): The max number of features to return

    Returns:
        Features in shape (min(len(data_loader), max_num_features * mini-batch size), :math:`|\mathcal{F}|`).
    """
    feature_extractor.eval()
    all_features = []
    with torch.no_grad():
        for i, (images, target, domain_labels) in enumerate(tqdm.tqdm(data_loader)):
            if max_num_features is not None and i >= max_num_features:
                break
            images = images.to(device)
            feature = feature_extractor(images).cpu()
            all_features.append(feature)
    return torch.cat(all_features, dim=0)


class ImageClassifier(ClassifierBase):
    """ImageClassifier specific for reproducing results of `DomainBed <https://github.com/facebookresearch/DomainBed>`_.
    You are free to freeze all `BatchNorm2d` layers and insert one additional `Dropout` layer, this can achieve better
    results for some datasets like PACS but may be worse for others.

    Args:
        backbone (torch.nn.Module): Any backbone to extract features from data
        num_classes (int): Number of classes
        freeze_bn (bool, optional): whether to freeze all `BatchNorm2d` layers. Default: False
        dropout_p (float, optional): dropout ratio for additional `Dropout` layer, this layer is only used when `freeze_bn` is True. Default: 0.1
    """

    def __init__(self, backbone: nn.Module, num_classes: int, freeze_bn=False, dropout_p=0.1, **kwargs):
        super(ImageClassifier, self).__init__(backbone, num_classes, **kwargs)
        self.freeze_bn = freeze_bn
        if freeze_bn:
            self.feature_dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor):
        f = self.pool_layer(self.backbone(x))
        f = self.bottleneck(f)
        if self.freeze_bn:
            f = self.feature_dropout(f)
        predictions = self.head(f)
        if self.training:
            return predictions, f
        else:
            return predictions

    def train(self, mode=True):
        super(ImageClassifier, self).train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


class RandomDomainSampler(Sampler):
    r"""Randomly sample :math:`N` domains, then randomly select :math:`K` samples in each domain to form a mini-batch of
    size :math:`N\times K`.

    Args:
        data_source (ConcatDataset): dataset that contains data from multiple domains
        batch_size (int): mini-batch size (:math:`N\times K` here)
        n_domains_per_batch (int): number of domains to select in a single mini-batch (:math:`N` here)
    """

    def __init__(self, data_source: ConcatDataset, batch_size: int, n_domains_per_batch: int):
        super(Sampler, self).__init__()
        self.n_domains_in_dataset = len(data_source.cumulative_sizes)
        self.n_domains_per_batch = n_domains_per_batch
        assert self.n_domains_in_dataset >= self.n_domains_per_batch

        self.sample_idxes_per_domain = []
        start = 0
        for end in data_source.cumulative_sizes:
            idxes = [idx for idx in range(start, end)]
            self.sample_idxes_per_domain.append(idxes)
            start = end

        assert batch_size % n_domains_per_batch == 0
        self.batch_size_per_domain = batch_size // n_domains_per_batch
        self.length = len(list(self.__iter__()))

    def __iter__(self):
        sample_idxes_per_domain = copy.deepcopy(self.sample_idxes_per_domain)
        domain_idxes = [idx for idx in range(self.n_domains_in_dataset)]
        final_idxes = []
        stop_flag = False
        while not stop_flag:
            selected_domains = random.sample(domain_idxes, self.n_domains_per_batch)

            for domain in selected_domains:
                sample_idxes = sample_idxes_per_domain[domain]
                if len(sample_idxes) < self.batch_size_per_domain:
                    selected_idxes = np.random.choice(sample_idxes, self.batch_size_per_domain, replace=True)
                else:
                    selected_idxes = random.sample(sample_idxes, self.batch_size_per_domain)
                final_idxes.extend(selected_idxes)

                for idx in selected_idxes:
                    if idx in sample_idxes_per_domain[domain]:
                        sample_idxes_per_domain[domain].remove(idx)

                remaining_size = len(sample_idxes_per_domain[domain])
                if remaining_size < self.batch_size_per_domain:
                    stop_flag = True

        return iter(final_idxes)

    def __len__(self):
        return self.length

class PGD_Linf():

    def __init__(self, model, epsilon=8/255, step_size=2/255, num_steps=10,
                 random_start=True, target_mode= False, criterion= 'ce', normalized=False, train=True):

        self.model = model
        self.epsilon = epsilon
        self.step_size = step_size
        self.num_steps = num_steps
        self.random_start = random_start
        self.target_mode = target_mode
        self.train = train
        self.criterion = criterion
        self.normalized = normalized
        self.normalizer = InputNormalize(torch.tensor([0.485, 0.456, 0.406]).cuda(), torch.tensor([0.229, 0.224, 0.225]).cuda())
        self.criterion_ce = nn.CrossEntropyLoss()
        self.criterion_bce = nn.BCELoss()
        self.criterion_kl = nn.KLDivLoss(reduction='sum')

    def perturb(self, x_nat, targets=None):
        
        self.model.eval()
            
        if self.random_start:
            x_adv = x_nat.detach() + torch.empty_like(x_nat).uniform_(-self.epsilon, self.epsilon).cuda().detach()
            x_adv = torch.clamp(x_adv, min=0, max=1)
        else:
            x_adv = x_nat.clone().detach()

        for _ in range(self.num_steps):
            x_adv.requires_grad_()
            #self.model.zero_grad()
            if self.normalized:
                outputs_adv = self.model(self.normalizer(x_adv))
                if self.criterion == "kl":
                    outputs_nat = self.model(self.normalizer(x_nat))
            else:
                outputs_adv = self.model(x_adv)
            if self.criterion == "ce":
                loss = self.criterion_ce(outputs_adv, targets)
                grad = torch.autograd.grad(loss, [x_adv])[0]
            elif self.criterion == "kl":
                loss = self.criterion_kl(F.log_softmax(outputs_adv, dim=1), F.softmax(outputs_nat,  dim = 1))
                grad = torch.autograd.grad(loss, [x_adv])[0]
            elif self.criterion == "bce":
                loss = self.criterion_bce(outputs_adv, targets)
                grad = torch.autograd.grad(loss, [x_adv])[0]
                
            if self.target_mode:
                x_adv = x_adv - self.step_size * grad.sign()
            else:
                x_adv = x_adv + self.step_size * grad.sign()
            
            x_adv = torch.min(torch.max(x_adv, x_nat - self.epsilon), x_nat + self.epsilon)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
            d_adv = x_adv - x_nat
            
        if self.train:
            self.model.train()
        
        return x_adv, d_adv
    


class InputNormalize(torch.nn.Module):
    '''
    A module (custom layer) for normalizing the input to have a fixed 
    mean and standard deviation (user-specified).
    '''
    def __init__(self, new_mean, new_std):
        super(InputNormalize, self).__init__()
        new_std = new_std[..., None, None]
        new_mean = new_mean[..., None, None]

        self.register_buffer("new_mean", new_mean)
        self.register_buffer("new_std", new_std)

    def forward(self, x):
        x = torch.clamp(x, 0, 1)
        x_normalized = (x - self.new_mean)/self.new_std
        return x_normalized
    


class LipschitzEstimator:
    def __init__(self, model, epsilon=0.01, n_steps=10, step_size_factor=4, device=None):
        """
        :param model: PyTorch model whose Lipschitz constant we want to estimate
        :param epsilon: Perturbation radius (ε)
        :param n_steps: Number of steps for the PGD-like procedure
        :param step_size_factor: Factor to divide epsilon for step size
        """
        self.model = model.eval()
        self.epsilon = epsilon
        self.n_steps = n_steps
        self.step_size = epsilon / step_size_factor
        self.device = device
        self.normalizer = InputNormalize(torch.tensor([0.485, 0.456, 0.406]).to(self.device),
                                torch.tensor([0.229, 0.224, 0.225]).to(self.device))


    def estimate_local_lipschitz(self, x):
        """
        Estimate the local Lipschitz constant for a batch of inputs x.
        
        :param x: Input tensor (batch of samples)


        :return: Estimated local Lipschitz constant for each sample in the batch
        """
        batch_size = x.size(0)  # Number of samples in the batch
        
        # Ensure the input requires gradients for perturbation
        x = x.clone().detach().requires_grad_(True)
        
        # Get the original output for input x
        self.model=self.model.eval()
        original_output = self.model(self.normalizer(x))

        perturbed_x = x.detach() + torch.empty_like(x).uniform_(-self.epsilon, self.epsilon).cuda().detach()
        # Perform PGD-like iterative updates to find worst-case perturbation
        for _ in range(self.n_steps):
            # Compute the gradient of the loss w.r.t. perturbed_x
            #self.model.zero_grad()
            # Initialize perturbed input as a copy of the original input
            perturbed_x = perturbed_x.requires_grad_(True)
            perturbed_output = self.model(self.normalizer(perturbed_x))
            
            # Use L1 norm for the difference in outputs (as per the formula)
            loss = torch.norm(perturbed_output - original_output, p=1)
            grad = torch.autograd.grad(loss, [perturbed_x])[0]

            # Update perturbed_x in the direction of the gradient (gradient ascent)
            
            perturbed_x = perturbed_x+ self.step_size * grad.sign()
                
            # Project back into the ε-ball (L∞ norm constraint)
            perturbed_x = torch.min(torch.max(perturbed_x, x - self.epsilon), x + self.epsilon).detach()
            
            # Zero out gradients for next iteration
            #perturbed_x.grad.zero_()

        # Compute final output difference and input difference after perturbation
        final_output_diff = torch.norm(self.model(self.normalizer(perturbed_x)) - original_output, p=1, dim=1) # L1 norm across batch
        #input_diff = torch.norm(perturbed_x - x, p=float('inf'), dim=1)  # L∞ norm across batch
        input_diff = torch.norm(perturbed_x - x, p=float('inf'), dim=(1,2,3))  # L∞ norm across batch
        
        #breakpoint()
        # Compute and return the estimated local Lipschitz constants for each sample in the batch
        lipschitz_constants = final_output_diff / input_diff

        return lipschitz_constants

    def estimate_batch_lipschitz(self, dataloader):
        """
        Estimate the average local Lipschitz constant over a dataset.
        
        :param dataloader: Dataloader providing batches of samples
        :return: Average estimated Lipschitz constant across all batches and samples
        """
        lipschitz_values = []
        
        for batch_idx, data in enumerate(dataloader):
            images, _ = data[:2]
            images = images.to(self.device)
            lipschitz_constants = self.estimate_local_lipschitz(images)
            lipschitz_values.extend(lipschitz_constants.detach().cpu().numpy())  # Collect results from each batch
        
        return sum(lipschitz_values) / len(lipschitz_values)
    

class Logger(object):
    '''Save training process to log file with simple plot function.'''
    def __init__(self, fpath, title=None, resume=False): 
        self.file = None
        self.resume = resume
        self.title = '' if title == None else title
        if fpath is not None:
            if resume: 
                self.file = open(fpath, 'r') 
                name = self.file.readline()
                self.names = name.rstrip().split('\t')
                self.numbers = {}
                for _, name in enumerate(self.names):
                    self.numbers[name] = []

                for numbers in self.file:
                    numbers = numbers.rstrip().split('\t')
                    for i in range(0, len(numbers)):
                        self.numbers[self.names[i]].append(numbers[i])
                self.file.close()
                self.file = open(fpath, 'a')  
            else:
                self.file = open(fpath, 'w')

    def set_names(self, names):
        if self.resume: 
            pass
        # initialize numbers as empty list
        self.numbers = {}
        self.names = names
        for _, name in enumerate(self.names):
            self.file.write(name)
            self.file.write('\t')
            self.numbers[name] = []
        self.file.write('\n')
        self.file.flush()


    def append(self, numbers):
        assert len(self.names) == len(numbers), 'Numbers do not match names'
        for index, num in enumerate(numbers):
            self.file.write("{0:.6f}".format(num))
            self.file.write('\t')
            self.numbers[self.names[index]].append(num)
        self.file.write('\n')
        self.file.flush()

    def plot(self, names=None):   
        names = self.names if names == None else names
        numbers = self.numbers
        for _, name in enumerate(names):
            x = np.arange(len(numbers[name]))
            plt.plot(x, np.asarray(numbers[name]))
        plt.legend([self.title + '(' + name + ')' for name in names])
        plt.grid(True)

    def close(self):
        if self.file is not None:
            self.file.close()


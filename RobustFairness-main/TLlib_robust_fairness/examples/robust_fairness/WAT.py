"""
Worst-class Adversarial Training (WAT) for OfficeHome dataset with ResNet50
Adapted from WAT/worst_class_adversarial_train.py for TLlib framework

@author: Adapted for TLlib framework
"""
import random
import time
import warnings
import argparse
import shutil
import os.path as osp
import datetime
import os
import sys

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
from tensorboardX import SummaryWriter
from tqdm import tqdm

# Add WAT directory to path to import attack_generator
sys.path.append('../../../WAT')
import attack_generator as attack

import utils
from tllib.utils.data import ForeverDataIterator
from tllib.utils.metric import accuracy
from tllib.utils.meter import AverageMeter, ProgressMeter
from tllib.utils.logger import CompleteLogger
from tllib.utils.analysis import tsne, a_distance

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def TRADES_loss(adv_logits, natural_logits, target, beta):
    # Based on the repo of TRADES: https://github.com/yaodongyu/TRADES
    batch_size = len(target)
    criterion_kl = nn.KLDivLoss(size_average=False).cuda()
    loss_natural = nn.CrossEntropyLoss(reduction='mean')(natural_logits, target)
    loss_robust = (1.0 / batch_size) * criterion_kl(F.log_softmax(adv_logits, dim=1),
                                                     F.softmax(natural_logits, dim=1))
    loss = loss_natural + beta * loss_robust
    return loss

def TRADES_classwise_loss(adv_logits, natural_logits, target):
    criterion_kl = nn.KLDivLoss(reduction='none').cuda()
    loss_natural = nn.CrossEntropyLoss(reduction='none')(natural_logits, target)
    loss_robust = criterion_kl(F.log_softmax(adv_logits, dim=1),
                               F.softmax(natural_logits, dim=1))
    return loss_natural, loss_robust.sum(dim=1)

def train(model, train_loader, optimizer, epoch, args, nat_class_weights, bndy_class_weights, iter_num):
    """
    Train one epoch with WAT (from original WAT code)
    """
    model.train()
    starttime = datetime.datetime.now()
    loss_sum = 0
    train_iter = 0
    
    for data, target in train_loader:
        train_iter += 1
        iter_num[0] += 1
        data, target = data.cuda(), target.cuda()
        
        # Generate adversarial examples using original attack.trades function
        output_adv = attack.trades(model, data, target, epsilon=args.epsilon, step_size=args.step_size, 
                                  num_steps=args.num_steps, loss_fn='trades', category='trades', rand_init=True)
        
        # Set model.train after being attacked
        model.train()
        optimizer.zero_grad()
        
        natural_logits = model(data)
        adv_logits = model(output_adv)
        
        iter_nat_loss, iter_bndy_loss = TRADES_classwise_loss(adv_logits, natural_logits, target)
        
        # Calculate weighted loss for each class (original WAT logic)
        for i in range(args.num_classes):
            if i == 0:
                nat_loss = iter_nat_loss[target == i].sum() * nat_class_weights[i]
                bndy_loss = iter_bndy_loss[target == i].sum() * bndy_class_weights[i]
            else:
                nat_loss += iter_nat_loss[target == i].sum() * nat_class_weights[i]
                bndy_loss += iter_bndy_loss[target == i].sum() * bndy_class_weights[i]
        
        loss = (nat_loss + args.beta * bndy_loss) / data.shape[0]
        
        # In WAT, we add expected training loss in the decision set
        if args.alg == 'wat':  # our method
            loss += TRADES_loss(adv_logits, natural_logits, target, args.beta) * bndy_class_weights[args.num_classes]
        
        loss_sum += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    endtime = datetime.datetime.now()
    epoch_time = (endtime - starttime).seconds
    
    return epoch_time, loss_sum

def validate(model, valid_loader, wat_valid_nat_cost, wat_valid_bndy_cost, args, epoch):
    """
    Validate model (from original WAT code)
    """
    val_iter = 0
    model.eval()
    epoch_val_bndy_loss = torch.zeros(args.num_classes + 1).cuda()
    epoch_val_bndy_loss.requires_grad = False
    epoch_val_nat_loss = torch.zeros(args.num_classes + 1).cuda()
    epoch_val_nat_loss.requires_grad = False
    correct = 0
    val_class_wise_acc = []
    val_class_wise_num = []
    for i in range(args.num_classes):
        val_class_wise_acc.append(0)
        val_class_wise_num.append(0)
    model.zero_grad()
    
    for data, target in valid_loader:
        val_iter += 1
        data, target = data.cuda(), target.cuda()

        output_adv = attack.trades(model, data, target, args.epsilon, args.step_size, 
                                  args.num_steps, "trades", "trades", True)
        
        with torch.no_grad():
            natural_logits = model(data)
            adv_logits = model(output_adv)
            iter_nat_loss, iter_bndy_loss = TRADES_classwise_loss(adv_logits, natural_logits, target)
            pred = adv_logits.max(1, keepdim=True)[1] 
            target_view = target.view_as(pred)
            eq_mask = pred.eq(target_view)  # equal mask
            
            # class-wise
            for i in range(args.num_classes):
                label_mask = target_view == i
                val_class_wise_num[i] += label_mask.sum().item()
                val_class_wise_acc[i] += (eq_mask * label_mask).sum().item()
                epoch_val_nat_loss[i] += iter_nat_loss[target == i].sum()
                epoch_val_bndy_loss[i] += iter_bndy_loss[target == i].sum()
            epoch_val_nat_loss[args.num_classes] += iter_nat_loss.sum() / args.num_classes
            epoch_val_bndy_loss[args.num_classes] += iter_bndy_loss.sum() / args.num_classes
            
            correct += pred.eq(target.view_as(pred)).sum().item()
        
    wat_valid_nat_cost[epoch] = epoch_val_nat_loss / (val_iter * args.batch_size) * args.num_classes
    wat_valid_bndy_cost[epoch] = epoch_val_bndy_loss / (val_iter * args.batch_size) * args.num_classes

    val_acc = correct / len(valid_loader.dataset)
    for i in range(args.num_classes):
        if val_class_wise_num[i] > 0:
            val_class_wise_acc[i] /= val_class_wise_num[i]
        else:
            val_class_wise_acc[i] = 0
    model.zero_grad()
    return wat_valid_nat_cost, wat_valid_bndy_cost, val_acc, val_class_wise_acc

def adjust_learning_rate(optimizer, epoch, args):
    """Decrease the learning rate"""
    lr = args.lr
    if epoch >= 75:
        lr = args.lr * 0.1
    if epoch >= 90:
        lr = args.lr * 0.01
    if epoch >= 100:
        lr = args.lr * 0.001
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def save_checkpoint(state, checkpoint_dir, filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)

def main(args: argparse.Namespace):
    logger = CompleteLogger(args.log, args.phase)
    print(args)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    cudnn.benchmark = True

    # Data loading code
    train_transform = utils.get_train_transform('default', random_horizontal_flip=True,
                                                random_color_jitter=True, random_gray_scale=True)
    val_transform = utils.get_val_transform('default')
    print("train_transform: ", train_transform)
    print("val_transform: ", val_transform)

    # Load datasets
    train_dataset, num_classes = utils.get_dataset(dataset_name=args.data, root=args.root, 
                                                   task_list=args.sources, split='train', 
                                                   download=True, transform=train_transform,
                                                   seed=args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, drop_last=True)
    
    val_dataset, _ = utils.get_dataset(dataset_name=args.data, root=args.root, 
                                       task_list=args.sources, split='val',
                                       download=True, transform=val_transform, seed=args.seed)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=args.workers)
    
    test_dataset, _ = utils.get_dataset(dataset_name=args.data, root=args.root, 
                                        task_list=args.targets, split='test',
                                        download=True, transform=val_transform, seed=args.seed)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                            shuffle=False, num_workers=args.workers)

    print("train_dataset_size: ", len(train_dataset))
    print('val_dataset_size: ', len(val_dataset))
    print("test_dataset_size: ", len(test_dataset))
    print('num_classes: ', num_classes)
    
    args.num_classes = num_classes

    # Create model
    print("=> using pre-trained model '{}'".format(args.arch))
    backbone = utils.get_model(args.arch)
    pool_layer = nn.Identity() if args.no_pool else None
    classifier = utils.ImageClassifier(backbone, num_classes, freeze_bn=args.freeze_bn, 
                                       dropout_p=args.dropout_p, finetune=args.finetune, 
                                       pool_layer=pool_layer).to(device)

    # Initialize class weights for WAT
    nat_class_weights = torch.ones(num_classes + 1).to(device)
    bndy_class_weights = torch.ones(num_classes + 1).to(device)

    # Define optimizer and lr scheduler
    optimizer = SGD(classifier.get_parameters(base_lr=args.lr), args.lr, 
                    momentum=args.momentum, weight_decay=args.wd, nesterov=True)

    # Create output directories
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)
    
    param_list = '{}-{}-{}-{}-{}-{}-{}-{}'.format(
        args.lr, args.epochs, args.beta, args.epsilon, args.eta, 
        args.arch, args.data, datetime.datetime.now().strftime("%I%M%p-%b%d"))
    
    ckpt_dir = os.path.join(args.out_dir, 'ckpt', param_list)
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
    
    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, 'visual', param_list))
    iter_num = [0]

    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print('==> Resuming from checkpoint ..')
        assert os.path.isfile(args.resume)
        checkpoint = torch.load(args.resume)
        start_epoch = checkpoint['epoch']
        classifier.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    else:
        print('==> Starting Worst-class Adversarial Training')

    # Training loop
    wat_valid_nat_cost = torch.zeros(args.epochs, num_classes + 1).to(device)
    wat_valid_bndy_cost = torch.zeros(args.epochs, num_classes + 1).to(device)
    wat_valid_cost = torch.zeros(args.epochs, num_classes + 1).to(device)

    for epoch in tqdm(range(start_epoch, args.epochs)):
        adjust_learning_rate(optimizer, epoch + 1, args)
        
        # Train for one epoch
        train_time, train_loss = train(classifier, train_loader, optimizer, epoch, 
                                      args, nat_class_weights, bndy_class_weights, iter_num)
        
        # Validation
        if args.alg == 'wat':
            wat_valid_nat_cost, wat_valid_bndy_cost, val_rob_acc, val_rob_class_wise_acc = \
                validate(classifier, val_loader, wat_valid_nat_cost, wat_valid_bndy_cost, args, epoch)
            
            # Update class weights for WAT
            for i in range(num_classes + 1):
                wat_valid_cost[epoch, i] = wat_valid_nat_cost[epoch, i] + args.beta * wat_valid_bndy_cost[epoch, i]
            
            class_factor = (torch.sum(wat_valid_cost, dim=0) * args.eta).exp()
            nat_class_weights = num_classes * class_factor / class_factor.sum()
            bndy_class_weights = num_classes * class_factor / class_factor.sum()
        else:
            # Vanilla TRADES
            wat_valid_nat_cost, wat_valid_bndy_cost, val_rob_acc, val_rob_class_wise_acc = \
                validate(classifier, val_loader, wat_valid_nat_cost, wat_valid_bndy_cost, args, epoch)

        # Evaluation using original attack_generator functions
        nat_loss, test_nat_acc, nat_class_wise_acc = attack.eval_clean(classifier, test_loader, class_num=num_classes)
        pgd100_loss, test_pgd100_acc, pgd100_class_wise_acc = attack.eval_robust(classifier, test_loader, 
                                                                                 perturb_steps=100, 
                                                                                 epsilon=0.031, 
                                                                                 step_size=0.003,
                                                                                 loss_fn="cent", 
                                                                                 category="Madry", 
                                                                                 rand_init=True, 
                                                                                 class_num=num_classes)
        cw_loss, test_cw_acc, cw_class_wise_acc = attack.eval_robust(classifier, test_loader, 
                                                                     perturb_steps=30, 
                                                                     epsilon=0.031, 
                                                                     step_size=0.003,
                                                                     loss_fn="cw", 
                                                                     category="Madry", 
                                                                     rand_init=True, 
                                                                     class_num=num_classes)

        # Print results (original WAT format)
        print('Epoch: [%d | %d] | Train Time: %.2f s | Natural Test Acc %.2f | PGD100 Test Acc %.2f | CW Test Acc %.2f |' % (
            epoch + 1, args.epochs, train_time, test_nat_acc, test_pgd100_acc, test_cw_acc))

        # Log to tensorboard (original WAT format)
        for i in range(num_classes):
            writer.add_scalar('nat/nat_class_wise_acc-{}'.format(i), nat_class_wise_acc[i], epoch + 1)
            writer.add_scalar('val/val_rob_class_wise_acc-{}'.format(i), val_rob_class_wise_acc[i], epoch + 1)
            writer.add_scalar('weight/nat-class-{}'.format(i), nat_class_weights[i].item(), epoch + 1)
            writer.add_scalar('weight/bndy-class-{}'.format(i), bndy_class_weights[i].item(), epoch + 1)
            writer.add_scalar('pgd/pgd100_class_wise_acc-{}'.format(i), pgd100_class_wise_acc[i], epoch + 1)
            writer.add_scalar('cw/cw_class_wise_acc-{}'.format(i), cw_class_wise_acc[i], epoch + 1)

        writer.add_scalar('worst/worst_nat_acc', min(nat_class_wise_acc), epoch + 1)
        writer.add_scalar('worst/worst_pgd100_acc', min(pgd100_class_wise_acc), epoch + 1)
        writer.add_scalar('worst/worst_cw_acc', min(cw_class_wise_acc), epoch + 1)
        writer.add_scalar('acc/test_nat_acc', test_nat_acc, epoch + 1)
        writer.add_scalar('acc/val_pgd100_acc', val_rob_acc, epoch + 1)
        writer.add_scalar('acc/test_pgd100_acc', test_pgd100_acc, epoch + 1)
        writer.add_scalar('acc/test_cw_acc', test_cw_acc, epoch + 1)
        writer.add_scalar('loss/train_loss', train_loss / len(train_loader.dataset), epoch + 1)
        writer.add_scalar('loss/nat_loss', nat_loss, epoch + 1)
        writer.add_scalar('loss/pgd100_loss', pgd100_loss, epoch + 1)
        writer.add_scalar('loss/cw_loss', cw_loss, epoch + 1)

        # Save checkpoint (original WAT format)
        if (epoch + 1) % 3 == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': classifier.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, checkpoint=ckpt_dir, filename=str(epoch + 1) + '.pt')

    # Save final model
    torch.save(classifier.state_dict(), logger.get_checkpoint_path('best'))
    writer.close()
    logger.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Worst-class Adversarial Training')
    
    # Positional argument for data root (like in command_example.txt)
    parser.add_argument('root', type=str, help="root path of dataset")
    
    # Dataset parameters
    parser.add_argument('-d', '--data', type=str, default='OfficeHome', help="dataset name")
    parser.add_argument('-s', '--sources', nargs='+', default=['Ar'], help='source domain(s)')
    parser.add_argument('-t', '--targets', nargs='+', default=['Cl'], help='target domain(s)')
    
    # Model parameters
    parser.add_argument('-a', '--arch', type=str, default='resnet50', help='architecture of backbone')
    parser.add_argument('--freeze-bn', action='store_true', help='freeze batch normalization')
    parser.add_argument('--dropout-p', type=float, default=0.1, help='dropout probability')
    parser.add_argument('--finetune', action='store_true', help='whether use 10x smaller lr for backbone')
    parser.add_argument('--no-pool', action='store_true', help='no pool layer after the feature extractor')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
    parser.add_argument('-b', '--batch-size', type=int, default=32, help='mini-batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--wd', '--weight-decay', type=float, default=2e-4, help='weight decay')
    
    # Adversarial training parameters (following original WAT format)
    parser.add_argument('--eps', '--epsilon', type=float, default=8, help='perturbation bound (will be divided by 255)')
    parser.add_argument('--num-steps', type=int, default=10, help='number of PGD steps')
    parser.add_argument('--step-size', type=float, default=2, help='step size for PGD (will be divided by 255)')
    parser.add_argument('--beta', type=float, default=6.0, help='regularization parameter for TRADES')
    parser.add_argument('--rand-init', type=bool, default=True, help='random initialization for adversarial examples')
    
    # WAT specific parameters
    parser.add_argument('--alg', type=str, default='wat', choices=['wat', 'trades'], help='algorithm to use')
    parser.add_argument('--eta', type=float, default=0.1, help='hyper-parameter for WAT')
    
    # Training control
    parser.add_argument('-i', '--iters-per-epoch', type=int, default=500, help='iterations per epoch')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id to use')
    parser.add_argument('--pre-eps', type=float, default=0.0, help='pre-training epsilon')
    
    # Misc
    parser.add_argument('--seed', type=int, default=1, help='random seed')
    parser.add_argument('--log', type=str, default='logs', help='log directory')
    parser.add_argument('--phase', type=str, default='train', choices=['train', 'test'], help='phase')
    parser.add_argument('--out-dir', type=str, default='./results/wat', help='output directory')
    parser.add_argument('--resume', type=str, default='', help='path to checkpoint to resume from')
    parser.add_argument('-j', '--workers', type=int, default=4, help='number of data loading workers')
    parser.add_argument('--per-class-eval', action='store_true', help='evaluate per-class accuracy')
    
    args = parser.parse_args()
    
    # Convert epsilon and step_size to proper scale (following original WAT)
    args.epsilon = args.eps / 255.0
    args.step_size = args.step_size / 255.0
    
    # Set GPU
    torch.cuda.set_device(args.gpu)
    
    main(args)

from __future__ import print_function

from utils_frl2 import *
from pre_resnet import PreActResNet
from resnet import ResNet, Bottleneck
from wide_resnet import WideResNet
from data_loader import get_cifar10_loader, get_cifar100_loader

import os
import argparse
import torch
import torch.optim as optim



def main(args):
    # device = 'cuda:1'
    # device = args.gpu
    device = 'cuda:0'

    # Get number of classes based on dataset
    num_classes = 100 if args.dataset == 'cifar100' else 10
    
    # Initialize model based on type (case-insensitive check)
    model_lower = args.model.lower()
    if model_lower == 'preresnet18':
        from pre_resnet import PreActBlock
        h_net = PreActResNet(PreActBlock, [2,2,2,2], num_classes=num_classes).to(device)
    elif model_lower == 'resnet50':
        from resnet import ResNet, Bottleneck
        h_net = ResNet(Bottleneck, [3,4,6,3], num_classes=num_classes).to(device)
    elif model_lower == 'wrn28':
        h_net = WideResNet(depth=28, num_classes=num_classes, widen_factor=10).to(device)
        # Only load state dict if it exists and matches the model architecture
        try:
            state_dict = torch.load('last.pth.tar', map_location=device)
            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            h_net.load_state_dict(state_dict)
            print("Loaded pretrained weights")
        except Exception as e:
            print(f"Could not load pretrained weights: {str(e)}\nTraining from scratch")
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    # h_net.load_state_dict(torch.load('hot_start.pt'))

    # Select dataset
    if args.dataset == 'cifar10':
        num_classes = 10
        ds_train, ds_valid, ds_test = get_cifar10_loader(batch_size=args.batch_size)
    elif args.dataset == 'cifar100':
        num_classes = 100
        ds_train, ds_valid, ds_test = get_cifar100_loader(batch_size=args.batch_size)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    # Update delta tensors based on number of classes
    delta0 = args.bound0 * torch.ones(num_classes)   ## fair constraints
    delta1 = args.bound1 * torch.ones(num_classes)   ## fair constraints

    ## other layer optimizer
    optimizer = optim.SGD(h_net.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40, 80], gamma=0.1)

    ## attack parameters during test
    configs =  {
    'epsilon': 8/255,
    'num_steps': 10,
    'step_size': 2/255,
    'clip_max': 1,
    'clip_min': 0
    }

    configs1 =  {
    'epsilon': 8/255,
    'num_steps': 20,
    'step_size': 2/255,
    'clip_max': 1,
    'clip_min': 0
    }

    ### main training loop
    maxepoch = args.epoch
    # device = 'cuda'
    beta = args.beta
    rate1 = args.rate1
    rate2 = args.rate2
    lim = args.lim
    # delta tensors will be initialized after dataset is loaded
    lmbda = torch.zeros(30)

    REPORT = []
    REPORT1 = []

    for now_epoch in range(1, maxepoch + 1):

        if now_epoch % 5 == 0:  ## take records
            print('test on current epoch')
            class_clean_error, class_bndy_error, total_clean_error, total_bndy_error = \
                evaluate(h_net, ds_test, configs1, device, mode='Test')

            results = np.concatenate((np.array([total_clean_error, total_bndy_error]),
                                      class_clean_error.numpy().flatten(), class_bndy_error.numpy().flatten()))
            REPORT.append(results)
            report = np.array(REPORT)
            np.savetxt('Report2_frlrmrw_test_' + args.model + '_' + str(args.seed) + '_' + str(args.rate1) + str(args.rate2) + '_' + str(
                args.bound0) + '_' + str(args.bound1) + '_' + str(args.lim) + '.txt', report)
            
        if now_epoch % 40 == 0:
            rate1 = rate1 / 2

        lmbda = frl_train(h_net, ds_train, ds_valid, optimizer, now_epoch, configs,
                              configs1, device, delta0, delta1, rate1, rate2, lmbda, beta, lim)
        lr_scheduler.step(now_epoch)
        print('................................................................................')
    
    torch.save(h_net.state_dict(), args.model + '_' + str(args.seed) + '_' + str(args.rate1) + str(args.rate2) + '_' + str(
                args.bound0) + '_' + str(args.bound1) + '_' + str(args.lim) + '_last.pth')


if __name__ == '__main__':

    argparser = argparse.ArgumentParser()
    argparser.add_argument('--epoch', type=int, help='epoch number', default=40)
    argparser.add_argument('--batch_size', type=int, help='batch_size', default=128)
    argparser.add_argument('--seed', type=int, help='random seed', default=100)
    argparser.add_argument('--beta', help='trade off parameter', type=float, default=1.5)
    argparser.add_argument('--model', type=str, help='model', default='PreResNet18',
                         choices=['PreResNet18', 'ResNet50', 'WRN28'])
    argparser.add_argument('--dataset', type=str, help='dataset to use', default='cifar10',
                         choices=['cifar10', 'cifar100'])
    argparser.add_argument('--bound0', type=float, help='fair constraints for clean error', default=0.07)
    argparser.add_argument('--bound1', type=float, help='fair constraints for bndy error', default=0.07)
    argparser.add_argument('--rate1', type=float, help='hyper-par update rate', default=0.05)
    argparser.add_argument('--rate2', type=float, help='hyper-par update rate', default=0.2)
    argparser.add_argument('--lim', type=float, default=0.5)
    args = argparser.parse_args()
    print(args)
    main(args)

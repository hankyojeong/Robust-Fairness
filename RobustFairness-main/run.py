#!/usr/bin/env python3
import os
import sys
import argparse
import importlib.util
from pathlib import Path

def import_module_from_file(file_path):
    """Import a module from a file path."""
    module_name = Path(file_path).stem
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def main():
    parser = argparse.ArgumentParser(description='Runner for robust training methods')
    
    # Method selection
    parser.add_argument('--method', type=str, required=True,
                      choices=['FAT', 'FRL', 'WAT', 'CFA', 'FAAL'],
                      help='Training method to use')
    
    # Common arguments
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--epsilon', type=int, default=8, help='Perturbation bound')
    parser.add_argument('--steps', type=int, default=10, help='Number of PGD steps')
    parser.add_argument('--step-size', type=float, default=2, help='Step size for PGD')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
    parser.add_argument('--data-dir', type=str, default='/data/share/cifar',
                      help='Base directory containing all datasets')
    parser.add_argument('--dataset', type=str, default='cifar10',
                      choices=['cifar10', 'cifar100', 'imagenet'],
                      help='Dataset name')
    parser.add_argument('--model', type=str, default='resnet18',
                      help='Model architecture to use')
    parser.add_argument('--out-dir', type=str, default='./results',
                      help='Directory to save results')
    
    # Parse known args first to get the method
    args, remaining_argv = parser.parse_known_args()
    
    # Method-specific arguments
    method_parser = argparse.ArgumentParser()
    
    if args.method == 'FAAL':
        method_parser.add_argument('--scale', type=float, default=1.0, help='Scale parameter for FAAL')
        method_parser.add_argument('--distance', type=str, required=True, help='Distance metric for FAAL')
        method_parser.add_argument('--pre-trained', type=str, default='PGD', choices=['PGD', 'TRADES'])
        method_parser.add_argument('--loss', type=str, default='AT', 
                                 choices=['MART', 'TRADES-AWP', 'TRADES', 'AT', 'AT-AWP'])
    elif args.method == 'WAT':
        method_parser.add_argument('--depth', type=int, default=34, help='WRN depth')
        method_parser.add_argument('--width-factor', type=int, default=10, help='WRN width factor')
        method_parser.add_argument('--drop-rate', type=float, default=0.0, help='WRN drop rate')
        method_parser.add_argument('--alg', type=str, default='none', help='Algorithm variant')
        method_parser.add_argument('--eta', type=float, default=0.1, help='Hyper-parameter for WAT')
    elif args.method == 'FRL':
        method_parser.add_argument('--bound0', type=float, default=0.07, help='Fair constraints for clean error')
        method_parser.add_argument('--bound1', type=float, default=0.07, help='Fair constraints for bndy error')
        method_parser.add_argument('--rate1', type=float, default=0.05, help='Hyper-parameter update rate 1')
        method_parser.add_argument('--rate2', type=float, default=0.2, help='Hyper-parameter update rate 2')
        method_parser.add_argument('--lim', type=float, default=0.5, help='Limiting factor')
        method_parser.add_argument('--beta', type=float, default=1.5, help='Trade off parameter')
    elif args.method == 'CFA':
        method_parser.add_argument('--margin', type=float, default=0.5, help='Margin for CFA')
        method_parser.add_argument('--lambda-1', type=float, default=0.5, help='Lambda 1 for CFA')
        method_parser.add_argument('--lambda-2', type=float, default=0.5, help='Lambda 2 for CFA')
        method_parser.add_argument('--begin', type=int, default=10, help='Start CFA after N epochs')
        method_parser.add_argument('--beta', type=int, default=6, help='Beta for TRADES')
        method_parser.add_argument('--mode', type=str, default='TRADES', choices=['AT', 'TRADES', 'FAT'], 
                                 help='Training mode for CFA')
    elif args.method == 'FAT':
        method_parser.add_argument('--alpha', type=float, default=0.1, help='weight of regularization')
        method_parser.add_argument('--train_mode', type=str, default='PGD', choices=['PGD', 'TRADES'],
                                 help='Training mode: PGD for standard adversarial training, TRADES for TRADES loss')
    
    # Parse remaining arguments
    method_args = method_parser.parse_args(remaining_argv)
    
    # Set environment variables
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    
    # Construct data directory path
    data_dir = os.path.join(args.data_dir, args.dataset)
    
    # Create output directory if it doesn't exist
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Prepare command based on method
    if args.method == 'FAAL':
        # Choose the correct script based on model type
        if args.model.upper() == 'PRN':
            script_name = 'ft_prn.py'
        elif args.model.upper() == 'WRN':
            script_name = 'ft_wrn.py'
        else:  # RN
            script_name = 'ft_rn.py'
            
        cmd = [
            'python', f'FAAL/{script_name}',
            '--batch-size', str(args.batch_size),
            '--epochs', str(args.epochs),
            '--lr-max', str(args.lr),
            '--momentum', str(args.momentum),
            '--weight-decay', str(args.weight_decay),
            '--epsilon', str(args.epsilon),
            '--steps', str(args.steps),
            '--alpha', str(args.step_size),
            '--seed', str(args.seed),
            '--data-dir', args.data_dir,
            '--out-dir', os.path.join(args.out_dir, 'faal'),
            '--distance', method_args.distance,
            '--scale', str(method_args.scale),
            '--pre-trained', method_args.pre_trained,
            '--loss', method_args.loss,
            '--save-model'
        ]
    elif args.method == 'FRL':
        cmd = [
            'python', 'FRL/frlrmrw.py',
            '--batch_size', str(args.batch_size),
            '--epoch', str(args.epochs),
            '--seed', str(args.seed),
            '--model', 'ResNet50' if args.model.lower() == 'resnet50' else 'PreResNet18',
            '--dataset', args.dataset,
            '--bound0', str(method_args.bound0),
            '--bound1', str(method_args.bound1),
            '--rate1', str(method_args.rate1),
            '--rate2', str(method_args.rate2),
            '--lim', str(method_args.lim),
            '--beta', str(method_args.beta)
        ]
    elif args.method == 'WAT':
        cmd = [
            'python', 'WAT/worst_class_adversarial_train.py',
            '--batch_size', str(args.batch_size),
            '--epochs', str(args.epochs),
            '--lr', str(args.lr),
            '--momentum', str(args.momentum),
            '--weight_decay', str(args.weight_decay),
            '--epsilon', str(args.epsilon),
            '--num_steps', str(args.steps),
            '--step_size', str(args.step_size),
            '--seed', str(args.seed),
            '--net', args.model,
            '--beta', str(method_args.beta if hasattr(method_args, 'beta') else 6.0),
            '--dataset', args.dataset,
            '--data-dir', args.data_dir,  
            '--out_dir', os.path.join(args.out_dir, 'WAT'),
            '--depth', str(method_args.depth),
            '--width_factor', str(method_args.width_factor),
            '--drop_rate', str(method_args.drop_rate),
            '--alg', method_args.alg,
            '--eta', str(method_args.eta)
        ]
    elif args.method == 'CFA':
        cmd = [
            'python', 'CFA/train.py',
            '--batch-size', str(args.batch_size),
            '--epochs', str(args.epochs),
            '--lr_max', str(args.lr),
            '--model', 'ResNet50' if args.model.lower() == 'resnet50' else 'PRN',
            '--epsilon', str(args.epsilon),
            '--attack-iters', str(args.steps),
            '--pgd-alpha', str(args.step_size),
            '--dataset', args.dataset,
            '--beta', str(method_args.beta),
            '--mode', method_args.mode,
            '--ccm',  # Enable CCM
            '--ccr',  # Enable CCR
            '--lambda-1', str(method_args.lambda_1),
            '--lambda-2', str(method_args.lambda_2),
            '--begin', str(method_args.begin),
            '--device', str(args.gpu)
        ]
    
    elif args.method == 'FAT':
        # Choose script based on mode
        script_name = 'trades_var.py' if method_args.train_mode == 'TRADES' else 'pgd_var.py'
        cmd = [
            'python', f'FAT/{script_name}',
            '--batch_size', str(args.batch_size),
            '--epochs', str(args.epochs),
            '--lr', str(args.lr),
            '--momentum', str(args.momentum),
            '--weight_decay', str(args.weight_decay),
            '--epsilon', str(args.epsilon),
            '--step_size', str(args.step_size),
            '--seed', str(args.seed),
            '--dataset', args.dataset,
            '--data_dir', args.data_dir,
            '--out_dir', os.path.join(args.out_dir, 'fat'),
            '--net', args.model,
            '--alpha', str(method_args.alpha)
        ]
        
        # Add TRADES-specific parameter if in TRADES mode
        if method_args.train_mode == 'TRADES':
            cmd.extend(['--beta', '6.0'])  # Default beta value for TRADES
    # Create output directory
    os.makedirs(os.path.join(args.out_dir, args.method.lower()), exist_ok=True)
    
    # Execute the command
    print(f"Running command: {' '.join(cmd)}")
    os.execvp(cmd[0], cmd)

if __name__ == '__main__':
    main()

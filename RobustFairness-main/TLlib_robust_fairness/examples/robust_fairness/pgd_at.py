import random
import time
import warnings
import argparse
import os.path as osp
import shutil
import copy

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
import torch.nn.functional as F

from progress.bar import ChargingBar as Bar


import utils
#from utils import Bar, Logger, AverageMeter
from utils import PGD_Linf, LipschitzEstimator
from tllib.alignment.mdd_revised import ClassificationMarginDisparityDiscrepancy \
    as MarginDisparityDiscrepancy, ImageClassifier
from tllib.utils.data import ForeverDataIterator
from tllib.utils.metric import accuracy
from tllib.utils.meter import ProgressMeter, AverageMeter
from tllib.utils.logger import CompleteLogger
from tllib.utils.analysis import collect_feature, tsne, a_distance

from autoattack import AutoAttack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main(args: argparse.Namespace):
    logger = CompleteLogger(args.log, args.phase)
    print(args)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')
        
    torch.cuda.set_device(args.gpu)

    cudnn.benchmark = True

    train_transform = utils.get_train_transform(args.train_resizing, scale=args.scale, ratio=args.ratio,
                                                random_horizontal_flip=not args.no_hflip,
                                                random_color_jitter=False, resize_size=args.resize_size,
                                                norm_mean=args.norm_mean, norm_std=args.norm_std)
    val_transform = utils.get_val_transform(args.val_resizing, resize_size=args.resize_size,
                                            norm_mean=args.norm_mean, norm_std=args.norm_std)
    print("train_transform: ", train_transform)
    print("val_transform: ", val_transform)


    #train_dataset : all labeled dataset
    train_dataset, num_classes = utils.get_dataset(dataset_name=args.data, root=args.root, task_list=args.sources,
                                                   split='train', download=True, transform=train_transform,
                                                   seed=args.seed)
    args.num_classes = num_classes
    
    train_source_label_loader = DataLoader(train_dataset.datasets[0], batch_size=args.batch_size,shuffle=True, num_workers=args.workers, drop_last=True)
    
    ## 밑에는 맞음. => label 정보를 안쓰면 됨.
    
    val_dataset, _ = utils.get_dataset(dataset_name=args.data, root=args.root, task_list=[args.sources[0]], split='val',
                                       download=True, transform=val_transform, seed=args.seed)
    
    if args.data == 'DomainNet':
        val_dataset = utils.make_class_balanced_dataset(val_dataset, 50, seed=2025)
    
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    test_dataset, _ = utils.get_dataset(dataset_name=args.data, root=args.root, task_list=args.targets, split='test',
                                        download=True, transform=val_transform, seed=args.seed)
    
    if args.data == 'DomainNet':
        test_dataset = utils.make_class_balanced_dataset(val_dataset, 50, seed=2025)
        
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    train_source_label_iter = ForeverDataIterator(train_source_label_loader)

    # create model
    print("=> using model '{}'".format(args.arch))
    #backbone = utils.get_model(args.arch, pretrain=not args.scratch)
    #backbone  utils.get_robust_model(args.arch, norm=args.pre_norm, eps=args.pre_eps)=
    if args.pre_eps == 0.:
        backbone = utils.get_model(args.arch, pretrain=not args.scratch)
    else:
        backbone = utils.get_robust_model(args.arch, norm=args.pre_norm, eps=args.pre_eps)
    pool_layer = nn.Identity() if args.no_pool else None
    #classifier = ImageClassifier(backbone, num_classes, bottleneck_dim=args.bottleneck_dim,
    #                             pool_layer=pool_layer, finetune=not args.scratch).to(device)
    
    classifier = utils.ImageClassifier(backbone, num_classes, freeze_bn=False, dropout_p=0.1,
                                       finetune=False, pool_layer=pool_layer).to(device)

    # define optimizer and lr scheduler
    optimizer = SGD(classifier.get_parameters(),
                    args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
    lr_scheduler = LambdaLR(optimizer, lambda x: args.lr * (1. + args.lr_gamma * float(x)) ** (-args.lr_decay))
    #lr_scheduler = CyclicLR(optimizer, base_lr=args.lr, max_lr=args.lr_gamma, step_size_up=500, step_size_down=500, mode='triangular2')
    # define loss function
    
    # define attack
    attack_train = PGD_Linf(classifier, epsilon=args.eps, step_size=args.step_size, num_steps=args.train_numsteps, random_start=True,
                             target_mode=False, criterion='ce', normalized=True, train=True)
    
    attack_val = PGD_Linf(classifier, epsilon=args.eps, step_size=args.step_size, num_steps=args.val_numsteps, random_start=True,
                          target_mode=False, criterion='ce', normalized=True, train=False)
    
    #PGD_Linf():
    #def __init__(self, model, epsilon=8/255, step_size=2/255, num_steps=10, random_start=True, target_mode= False, criterion= 'ce', train=True):

    # resume from the best checkpoint
    if args.phase != 'train':
        checkpoint = torch.load(logger.get_checkpoint_path('latest'), map_location='cpu')
        classifier.load_state_dict(checkpoint)

    # analysis the model
    if args.phase == 'analysis':
        # extract features from both domains
        feature_extractor = nn.Sequential(classifier.backbone, classifier.pool_layer, classifier.bottleneck).to(device)
        source_feature = collect_feature(train_source_loader, feature_extractor, device)
        target_feature = collect_feature(train_target_loader, feature_extractor, device)
        # plot t-SNE
        tSNE_filename = osp.join(logger.visualize_directory, 'TSNE.pdf')
        tsne.visualize(source_feature, target_feature, tSNE_filename)
        print("Saving t-SNE to", tSNE_filename)
        # calculate A-distance, which is a measure for distribution discrepancy
        A_distance = a_distance.calculate(source_feature, target_feature, device)
        print("A-distance =", A_distance)
        return

    if args.phase == 'test':
        #breakpoint()
        #fc_weights = classifier.head.weight.data
        #normalized_weights = fc_weights/(torch.norm(fc_weights, p=2, dim=1)).pow(1).unsqueeze(-1)

        #(fc_weights.detach().cpu().square().mean(dim=1).sqrt()/fc_weights.detach().cpu().square().mean(dim=1).sqrt().min()).std()

        acc1 = utils.validate(test_loader, classifier, args, device)
        #rob_acc1 = utils.validate_rob(test_loader, classifier, attack_val, args, device)
        
        
        auto_attack = AutoAttack(classifier, norm='Linf', eps=args.eps, version='standard', verbose=False)
        #auto_attack.attacks_to_run = ['apgd-ce', 'apgd-t', 'fab', 'square']
        auto_attack.attacks_to_run = ['apgd-ce', 'apgd-t']
        #auto_attack.attacks_to_run = ['apgd-ce']
        auto_attack.apgd.n_restarts = 1
        auto_attack.fab.n_restarts = 1
        print(auto_attack.attacks_to_run)

        if args.data == 'PACS':
            auto_attack.apgd_targeted.n_target_classes = 6
        else:
            auto_attack.apgd_targeted.n_target_classes = 9
        
        pgd_acc1 = utils.validate_rob(test_loader, classifier, attack_val, args, device)
        aa_acc1 = utils.validate_aa(test_loader, classifier, auto_attack, args, device)
        
        print("test_acc1 = {:3.1f}".format(acc1))
        print("pgd_acc1 = {:3.1f}".format(pgd_acc1))
        print("aa_acc1 = {:3.1f}".format(aa_acc1))

        fc_weights = classifier.head.weight.data
        normalized_weights = fc_weights/(torch.norm(fc_weights, p=2, dim=1)).pow(1).unsqueeze(-1)

        # 새로운 fully connected layer 생성
        new_head = torch.nn.Linear(in_features=classifier.head.in_features, out_features=classifier.head.out_features, bias=True)
        new_head.weight.data = normalized_weights
        new_head.bias.data = classifier.head.bias.data

        # 기존 ResNet 모델에 새로운 fully connected layer 적용
        classifier.head = new_head
        classifier.cuda()

        attack_val = PGD_Linf(classifier, epsilon=args.eps, step_size=args.step_size, num_steps=args.val_numsteps, random_start=True,
                          target_mode=False, criterion='ce', normalized=True, train=False)
        
        auto_attack = AutoAttack(classifier, norm='Linf', eps=args.eps, version='standard', verbose=False)
        #auto_attack.attacks_to_run = ['apgd-ce', 'apgd-t', 'fab', 'square']
        auto_attack.attacks_to_run = ['apgd-ce', 'apgd-t']
        #auto_attack.attacks_to_run = ['apgd-ce']
        auto_attack.apgd.n_restarts = 1
        auto_attack.fab.n_restarts = 1
        print(auto_attack.attacks_to_run)

        acc1 = utils.validate(test_loader, classifier, args, device)
        pgd_acc1 = utils.validate_rob(test_loader, classifier, attack_val, args, device)
        aa_acc1 = utils.validate_aa(test_loader, classifier, auto_attack, args, device)
        
        print("test_acc1 = {:3.1f}".format(acc1))
        print("pgd_acc1 = {:3.1f}".format(pgd_acc1))
        print("aa_acc1 = {:3.1f}".format(aa_acc1))
        
        return

    # start training
    best_rob_acc1 = 0.
    rob_acc1 = 0.
    best_acc1 = 0.
    for epoch in range(args.epochs):
        print("lr:", lr_scheduler.get_last_lr()[0])
        # train for one epoch
        
        attack_train = PGD_Linf(classifier, epsilon=args.eps, step_size=args.step_size, num_steps=args.train_numsteps, random_start=True,
                            target_mode=False, criterion='ce', normalized=True, train=True)

        attack_val = PGD_Linf(classifier, epsilon=args.eps, step_size=args.step_size, num_steps=args.val_numsteps, random_start=True,
                        target_mode=False, criterion='ce', normalized=True, train=False)

        train_rob(train_source_label_iter,
                classifier, attack_train,
                optimizer, lr_scheduler, epoch, args)

        # evaluate on validation set
        acc1 = utils.validate(val_loader, classifier, args, device)
        if ((epoch + 1) % args.rob_eval == 0): #or epoch == args.warmup  or epoch == 0:
            rob_acc1 = utils.validate_rob(val_loader, classifier, attack_val, args, device)
            if rob_acc1 > best_rob_acc1:
                best_rob_acc1 = rob_acc1
        
        # remember best rob_acc@1 and save checkpoint
        torch.save(classifier.state_dict(), logger.get_checkpoint_path('latest'))
        if acc1 > best_acc1:
            shutil.copy(logger.get_checkpoint_path('latest'), logger.get_checkpoint_path('best'))
            best_acc1 = max(acc1, best_acc1)
            best_acc1 = acc1
        
    print("best_acc1 = {:3.1f}".format(best_acc1))
    print("best_rob_acc1 = {:3.1f}".format(best_rob_acc1))

    # evaluate on test set
    classifier.load_state_dict(torch.load(logger.get_checkpoint_path('best')))

    acc1 = utils.validate(test_loader, classifier, args, device)
    rob_acc1 = utils.validate_rob(test_loader, classifier, attack_val, args, device)
    print("rob_acc1 = {:3.1f}".format(rob_acc1))
    print("test_acc1 = {:3.1f}".format(acc1))

    logger.close()


def train_rob(train_source_label_iter: ForeverDataIterator,
          classifier: ImageClassifier, attack_train: PGD_Linf,
          optimizer: SGD, lr_scheduler: LambdaLR, epoch: int,
          args: argparse.Namespace):
    batch_time = AverageMeter('Time', ':3.1f')
    data_time = AverageMeter('Data', ':3.1f')
    losses = AverageMeter('Loss', ':3.2f')
    cls_accs = AverageMeter('Cls Acc', ':3.1f')
    normalizer = utils.InputNormalize(torch.tensor([0.485, 0.456, 0.406]).cuda(),
                                      torch.tensor([0.229, 0.224, 0.225]).cuda())

    progress = ProgressMeter(
        args.iters_per_epoch,
        [batch_time, data_time, losses, cls_accs],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    classifier.train()

    end = time.time()
    for i in range(args.iters_per_epoch):
        optimizer.zero_grad()

        x_l, labels = next(train_source_label_iter)[:2]

        x_l = x_l.to(device)
        labels = labels.to(device)

        # measure data loading time
        data_time.update(time.time() - end)
        
        x_l_adv, _ = attack_train.perturb(x_l, labels)
        x_l_adv = normalizer(x_l_adv)

        y_l_adv, _ = classifier(x_l_adv)
        
        
        cls_loss = F.cross_entropy(y_l_adv, labels, label_smoothing=0.0)
        #transfer_loss = -mdd(y_s, y_s_aux, y_t_adv, y_t_adv_aux)

        loss = cls_loss
        #classifier.step()

        cls_acc = accuracy(y_l_adv, labels)[0]

        losses.update(loss.item(), x_l.size(0))
        cls_accs.update(cls_acc.item(), x_l.size(0))

        # compute gradient and do SGD step
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)


def train(train_source_iter: ForeverDataIterator, train_target_iter: ForeverDataIterator,
          classifier: ImageClassifier, classifier_teacher: ImageClassifier, mdd: MarginDisparityDiscrepancy, optimizer: SGD,
          lr_scheduler: LambdaLR, epoch: int, args: argparse.Namespace):
    batch_time = AverageMeter('Time', ':3.1f')
    data_time = AverageMeter('Data', ':3.1f')
    losses = AverageMeter('Loss', ':3.2f')
    trans_losses = AverageMeter('Trans Loss', ':3.2f')
    cls_accs = AverageMeter('Cls Acc', ':3.1f')
    normalizer = utils.InputNormalize(torch.tensor(args.norm_mean).to(device),
                                      torch.tensor(args.norm_std).to(device))

    progress = ProgressMeter(
        args.iters_per_epoch,
        [batch_time, data_time, losses, trans_losses, cls_accs],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    classifier.train()
    mdd.train()

    if args.rfa:
        classifier_teacher.eval()
        
        layer_activation = {}
        layer_activation_t = {}
    
        def getActivation(name):
            def hook(module, input, output):
                layer_activation[name] = output
            return hook
        
        def getActivation_t(name):
            def hook(module, input, output):
                layer_activation_t[name] = output.detach()
            return hook

        l1 = classifier.backbone.layer1.register_forward_hook(getActivation('layer1'))
        l2 = classifier.backbone.layer2.register_forward_hook(getActivation('layer2'))
        l3 = classifier.backbone.layer3.register_forward_hook(getActivation('layer3'))
        l4 = classifier.backbone.layer4.register_forward_hook(getActivation('layer4'))

        l1_t = classifier_teacher.backbone.layer1.register_forward_hook(getActivation_t('layer1'))
        l2_t = classifier_teacher.backbone.layer2.register_forward_hook(getActivation_t('layer2'))
        l3_t = classifier_teacher.backbone.layer3.register_forward_hook(getActivation_t('layer3'))
        l4_t = classifier_teacher.backbone.layer4.register_forward_hook(getActivation_t('layer4'))   

    end = time.time()
    for i in range(args.iters_per_epoch):
        optimizer.zero_grad()

        
        x_s, labels_s = next(train_source_iter)[:2]
        x_t, = next(train_target_iter)[:1]

        x_s = x_s.to(device)
        x_t = x_t.to(device)
        
        normalizer = normalizer.to(device)
        x_s = normalizer(x_s)
        x_t = normalizer(x_t)
        
        labels_s = labels_s.to(device)

        # measure data loading time
        data_time.update(time.time() - end)

        # compute output
        x = torch.cat((x_s, x_t), dim=0)
        outputs, outputs_adv = classifier(x)
        y_s, y_t = outputs.chunk(2, dim=0)
        y_s_adv, y_t_adv = outputs_adv.chunk(2, dim=0)

        # compute cross entropy loss on source domain
        cls_loss = F.cross_entropy(y_s, labels_s)
        # compute margin disparity discrepancy between domains
        # for adversarial classifier, minimize negative mdd is equal to maximize mdd
        transfer_loss = -mdd(y_s, y_s_adv, y_t, y_t_adv)
        loss = cls_loss + transfer_loss * 1.

        if args.rfa:
            _ = classifier_teacher(x)
            rfa_loss = 0.
            for layer_name, _ in layer_activation.items():
                q_teacher = torch.reshape(layer_activation_t[layer_name], (args.batch_size*2,-1))
                q_student = torch.reshape(layer_activation[layer_name], (args.batch_size*2,-1))

                qq_teacher = torch.matmul(q_teacher, q_teacher.transpose(0,1))
                qq_teacher_norm_2 = qq_teacher / torch.norm(qq_teacher, 2, dim = 1)[:, None]
                qq_student = torch.matmul(q_student, q_student.transpose(0,1))
                qq_student_norm_2 = qq_student / torch.norm(qq_student, 2, dim = 1)[:, None]

                rfa_loss += (torch.norm(qq_teacher_norm_2 - qq_student_norm_2, "fro")**2)/(args.batch_size**2)
            loss += rfa_loss*args.alpha

        classifier.step()

        cls_acc = accuracy(y_s, labels_s)[0]

        losses.update(loss.item(), x_s.size(0))
        cls_accs.update(cls_acc.item(), x_s.size(0))
        trans_losses.update(transfer_loss.item(), x_s.size(0))

        # compute gradient and do SGD step
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)
            
    if args.rfa:
        
        l1.remove()
        l2.remove()
        l3.remove()
        l4.remove()
        l1_t.remove()
        l2_t.remove()
        l3_t.remove()
        l4_t.remove()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TRoL for Adversarially Robust Unsupervised Domain Adaptation')
    # dataset parameters
    parser.add_argument('root', metavar='DIR',
                        help='root path of dataset')
    parser.add_argument('-d', '--data', metavar='DATA', default='Office31', choices=utils.get_dataset_names(),
                        help='dataset: ' + ' | '.join(utils.get_dataset_names()) +
                             ' (default: Office31)')
    parser.add_argument('-s', '--sources', nargs='+', default=None,
                        help='source domain(s)')
    parser.add_argument('-t', '--targets', nargs='+', default=None,
                        help='target domain(s)')
    parser.add_argument('--train-resizing', type=str, default='default')
    parser.add_argument('--val-resizing', type=str, default='default')
    parser.add_argument('--resize-size', type=int, default=224,
                        help='the image size after resizing')
    parser.add_argument('--scale', type=float, nargs='+', default=[0.08, 1.0], metavar='PCT',
                        help='Random resize scale (default: 0.08 1.0)')
    parser.add_argument('--ratio', type=float, nargs='+', default=[3. / 4., 4. / 3.], metavar='RATIO',
                        help='Random resize aspect ratio (default: 0.75 1.33)')
    parser.add_argument('--no-hflip', action='store_true',
                        help='no random horizontal flipping during training')
    parser.add_argument('--norm-mean', type=float, nargs='+',
                        default=(0.485, 0.456, 0.406), help='normalization mean')
    parser.add_argument('--norm-std', type=float, nargs='+',
                        default=(0.229, 0.224, 0.225), help='normalization std')
    
    # model parameters
    parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet18',
                        choices=utils.get_model_names(),
                        help='backbone architecture: ' +
                             ' | '.join(utils.get_model_names()) +
                             ' (default: resnet18)')
    parser.add_argument('--bottleneck-dim', default=512, type=int,
                        help='Dimension of bottleneck')
    parser.add_argument('--no-pool', action='store_true',
                        help='no pool layer after the feature extractor.')
    parser.add_argument('--scratch', action='store_true', help='whether train from scratch.')
    parser.add_argument('--robust', action='store_false', help='whether train from adversarially robust model.')
    parser.add_argument('--pre_eps', default=1., type=float, help='perturbation budget of pretrained adversarially robust model (pre-epsilon)')
    parser.add_argument('--pre_norm', default='linf', type=str, help='norm of epsilon of pretrained adversarially robust model')
    # robustness parameter
    
    parser.add_argument('--eps', default=8/255, type=float,
                        help='the budget of perturbation')
    parser.add_argument('--step_size', default=2/255, type=float,
                        help='the step size for PGD')
    parser.add_argument('--train_numsteps', default=10, type=int,
                        help='the number of steps for PGD')
    parser.add_argument('--val_numsteps', default=20, type=int,
                        help='the number of steps for PGD')
    
    # training parameters
    parser.add_argument('-b', '--batch-size', default=32, type=int,
                        metavar='N',
                        help='mini-batch size (default: 32)')
    parser.add_argument('--lr', '--learning-rate', default=0.005, type=float,
                        metavar='LR', help='initial learning rate', dest='lr')                        
    parser.add_argument('--lr-gamma', default=0.001, type=float, help='parameter for lr scheduler')
    parser.add_argument('--lr-decay', default=0.75, type=float, help='parameter for lr scheduler')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                        metavar='W', help='weight decay (default: 5e-4)',
                        dest='weight_decay')
    parser.add_argument('-j', '--workers', default=16, type=int, metavar='N',
                        help='number of data loading workers (default: 2)')
    parser.add_argument('--epochs', default=30, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-i', '--iters-per-epoch', default=500, type=int,
                        help='Number of iterations per epoch')
    parser.add_argument('--rob-eval', default=2, type=int,
                        help='Number of warm-up epoch')
    parser.add_argument('-p', '--print-freq', default=333, type=int,
                        metavar='N', help='print frequency (default: 100)')
    parser.add_argument('--seed', default=None, type=int,
                        help='seed for initializing training.')
    parser.add_argument('--gpu', default=None, type=int,
                        help='gpu id')
    parser.add_argument('--per-class-eval', action='store_true',
                        help='whether output per-class accuracy during evaluation')
    parser.add_argument("--log", type=str, default='dann',
                        help="Where to save logs, checkpoints and debugging images.")
    parser.add_argument("--phase", type=str, default='train', choices=['train', 'test', 'analysis'],
                        help="When phase is 'test', only test the model."
                             "When phase is 'analysis', only analysis the model.")
    parser.add_argument('--rfa', action='store_true', 
                        help='use of Robust Feature Adaptation')
    parser.add_argument('--alpha', default = 1000.0, type = float, 
                        help='Regularization parameter for RFA loss')
    
    args = parser.parse_args()
    main(args)

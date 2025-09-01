# Robust Fairness Codes

### Papers
* FAT
* CFA
* FRL
* WAT
* FAAL

### Initialization
`/data/share` is the absolute path for datasets - cifar10 / cifar100.
Follow each instructions. 
* FAAL - download pre-trained models. (no ckpts available now...)
* CFA - Split the validation set. 

### Examples
* python run.py --method FRL --model resnet50 --dataset cifar100
* python run.py --method CFA --model resnet50 --dataset cifar100
* python run.py --method WAT --model resnet18 --dataset cifar100
* python run.py --method FAT --model resnet50 --dataset cifar100
* python run.py --method FAAL --model WRN --distance PGD --loss TRADES --dataset cifar10



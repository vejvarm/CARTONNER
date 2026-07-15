import time
import random
import logging
from functools import partial

import numpy as np
import torch.optim
from tqdm import tqdm

from model import build_model
from dataset import CSQADataset, collate_fn, prepad_tensors_with_start_tokens
from torch.utils.data import DataLoader, SequentialSampler, BatchSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from utils import (NoamOpt, AverageMeter, MultiTaskLoss, save_checkpoint, init_weights,
                   MultiTaskAccTorchmetrics, calc_class_weights, build_targets_for_modules,
                   build_pad_dict, build_num_class_dict, module_to_vocab_name)

from helpers import setup_logger
from constants import *
from args import get_parser

parser = get_parser()
args = parser.parse_args()

LOGDIR = ROOT_PATH.joinpath(args.snapshots).joinpath(args.name).joinpath("logs")
LOGDIR.mkdir(exist_ok=True, parents=True)
# set LOGGER
LOGGER = setup_logger(__name__,
                      loglevel=logging.INFO,
                      handlers=[logging.FileHandler(LOGDIR.joinpath(f"{args.model_name.upper()}_{args.name}_train_{args.task}.log"), 'w'),
                                logging.StreamHandler()])

# set a seed value
random.seed(args.seed)
np.random.seed(args.seed)
if torch.cuda.is_available() and not args.no_cuda:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    DEVICE = f"{DEVICE}:{args.cuda_device}"
else:
    DEVICE = "cpu"


def main():
    # load data
    dataset = CSQADataset(args)  # load all data from all splits to build full vocab from all splits
    data_dict, helper_dict = dataset.preprocess_data()
    vocabs = dataset.build_vocabs(args.stream_data)

    # load model
    model = build_model(args.model_name, vocabs, DEVICE).to(DEVICE)
    active_modules = model.output_modules
    LOGGER.info(f"Using architecture: {args.model_name}")

    # initialize model weights
    init_weights(model)

    LOGGER.info(f"Model: `{args.model_name}`, Experiment: `{args.name}`")
    LOGGER.info(f'The model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters')

    # define loss function (criterion)
    ignore_indices = {task: vocabs[module_to_vocab_name(task)].stoi[PAD_TOKEN] for task in active_modules}
    class_weight_dict = None
    if args.weighted_loss:
        class_weights = calc_class_weights(vocabs)
        class_weight_dict = {task: class_weights[module_to_vocab_name(task)] for task in active_modules}

    criterion = MultiTaskLoss(ignore_indices=ignore_indices, device=DEVICE,
                              weights=class_weight_dict, module_names=active_modules)

    # define optimizer
    optimizer = NoamOpt(torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))

    if args.resume:
        if os.path.isfile(args.resume):
            LOGGER.info(f"=> loading checkpoint '{args.resume}''")
            checkpoint = torch.load(args.resume)
            args.start_epoch = checkpoint[EPOCH]
            best_val = checkpoint[BEST_VAL]
            model.load_state_dict(checkpoint[STATE_DICT])
            optimizer.optimizer.load_state_dict(checkpoint[OPTIMIZER])
            LOGGER.info(f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint[EPOCH]})")
        else:
            LOGGER.info(f"=> no checkpoint found at '{args.resume}'")
            best_val = float('inf')
    else:
        best_val = float('inf')

    # bs = CustomBatchSampler(data_dict['train'])
    # prepare training and validation loader
    train_loader = torch.utils.data.DataLoader(data_dict['train'],
                                               # batch_size=args.batch_size,
                                               # shuffle=True,
                                               pin_memory=True,
                                               collate_fn=partial(collate_fn, vocabs=vocabs, device=DEVICE),
                                               batch_sampler=BatchSampler(RandomSampler(data_dict['train']),
                                                                          batch_size=args.batch_size,
                                                                          drop_last=False),
                                               )

    val_loader = torch.utils.data.DataLoader(data_dict['val'],
                                             batch_size=args.batch_size,
                                             shuffle=False,
                                             collate_fn=partial(collate_fn, vocabs=vocabs, device=DEVICE))

    LOGGER.info('Loaders prepared.')
    LOGGER.info(f"Training data: {len(data_dict['train'])}")
    LOGGER.info(f"Validation data: {len(data_dict['val'])}")
    # LOGGER.info(f'Question example: {data_dict['train']}')
    # LOGGER.info(f'Logical form example: {data_dict['train'].examples[0].logical_form}')
    LOGGER.info(f"Unique tokens in input vocabulary: {len(vocabs[INPUT])}")
    LOGGER.info(f"Unique tokens in logical form vocabulary: {len(vocabs[LOGICAL_FORM])}")
    LOGGER.info(f"Unique tokens in ner vocabulary: {len(vocabs[NER])}")
    LOGGER.info(f"Unique tokens in coref vocabulary: {len(vocabs[COREF])}")
    LOGGER.info(f'Epochs: {args.epochs}')
    LOGGER.info(f'Batch size: {args.batch_size}')

    # LOGDIR.joinpath("tb").mkdir(parents=True, exist_ok=True)
    tb_writer = SummaryWriter(LOGDIR.joinpath("tb"))

    # run epochs
    for epoch in range(args.start_epoch, args.epochs):
        # evaluate on validation set
        if epoch % args.valfreq == 0:
            val_loss, accs = validate(val_loader, model, vocabs, helper_dict['val'], criterion)
            best_val = min(val_loss, best_val)  # log every validation step
            save_checkpoint({
                    EPOCH: epoch,
                    STATE_DICT: model.state_dict(),
                    BEST_VAL: best_val,
                    OPTIMIZER: optimizer.optimizer.state_dict(),
                    CURR_VAL: val_loss
                },
                experiment=args.name
            )
            tb_writer.add_scalar('val loss', val_loss, epoch)

            acc_sum = 0.
            for name, acc_meter in accs.items():
                acc_sum += acc_meter.avg
                tb_writer.add_scalar(f'val acc {name}', acc_meter.avg, epoch)
            acc_mean = acc_sum/len(accs)
            LOGGER.info(f'\tTOTAL Loss: {val_loss:.4f} | TOTAL Acc: {acc_mean:.4f}')

        # train for one epoch
        train_loss = train(train_loader, model, vocabs, helper_dict['train'], criterion, optimizer, epoch)
        tb_writer.add_scalar('training loss', train_loss, epoch+1)

    # Validate and save the final epoch
    val_loss, accs = validate(val_loader, model, vocabs, helper_dict['val'], criterion)
    best_val = min(val_loss, best_val)  # log every validation step
    save_checkpoint({
        EPOCH: args.epochs,
        STATE_DICT: model.state_dict(),
        BEST_VAL: best_val,
        OPTIMIZER: optimizer.optimizer.state_dict(),
        CURR_VAL: val_loss
    },
        experiment=args.name
    )
    tb_writer.add_scalar('val loss', val_loss, args.epochs)

    acc_sum = 0.
    for name, acc_meter in accs.items():
        acc_sum += acc_meter.avg
        tb_writer.add_scalar(f'val acc {name}', acc_meter.avg, args.epochs)
    acc_mean = acc_sum / len(accs)
    LOGGER.info(f'\tTOTAL Loss: {val_loss:.4f} | TOTAL Acc: {acc_mean:.4f}')


def train(train_loader, model, vocabs, helper_data, criterion, optimizer, epoch):
    batch_time = AverageMeter()
    losses = AverageMeter()
    active_modules = model.output_modules
    # total_batches = len(train_loader.dataset)//args.batch_size
    total_batches = (len(train_loader.dataset) + args.batch_size - 1) // args.batch_size
    # switch to train mode
    model.train()

    end = time.time()
    batch_progress_old = -1
    with tqdm(total=total_batches, desc=f'Epoch {epoch + 1}/{args.epochs}') as pbar:
        for i, batch in enumerate(train_loader):
            # get inputs
            input = batch.input

            # pad first position of Decoder output with `[START]` token and PP and TP with `NA` token
            logical_form, predicate_t, type_t = prepad_tensors_with_start_tokens(batch, vocabs, device=DEVICE)

            # compute output
            decoder_input = logical_form[:, :-1]
            if getattr(model, "requires_entity_pointer", False):
                output = model(input, decoder_input, batch.entity_pointer)
            else:
                output = model(input, decoder_input)
            if NER in active_modules:
                LOGGER.debug(f'output[NER] in train: ({output[NER].shape}) {output[NER]}')
            if COREF in active_modules:
                LOGGER.debug(f'output[COREF] in train: ({output[COREF].shape}) {output[COREF]}')

            # ner_out = output[NER].detach().argmax(1).tolist()
            # LOGGER.debug(f'ner_out in train: ({len(ner_out)}) {ner_out}')
            # ner_str = [vocabs[NER].itos[i] for i in ner_out][1:-1]
            # LOGGER.debug(f'ner_str in train: ({len(ner_str)}) {ner_str}')
            # ner_indices = {k: tag.split('-')[-1] for k, tag in enumerate(ner_str) if
            #                            tag.startswith(B) or tag.startswith(I)}  # idx: type_id
            # LOGGER.debug(f'ner_indices in train: ({len(ner_indices)}) {ner_indices}')

            # prepare targets
            target = build_targets_for_modules(batch, helper_data, vocabs, logical_form, predicate_t, type_t,
                                               active_modules, device=DEVICE)

            # compute and retrieve specific loss based on args.task
            loss_dict = criterion(output, target)
            task_key = args.task if args.task in loss_dict else MULTITASK
            loss = loss_dict[task_key]

            # record loss
            losses.update(loss.detach(), input.size(0))

            # compute gradient and do Adam step
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            pbar.set_postfix({'loss': losses.val, 'avg': losses.avg})
            pbar.update(1)

            # batch_progress = int(((i+1)/total_batches)*100)  # percentage
            # if batch_progress > batch_progress_old:
            #     LOGGER.info(f'{epoch}: Batch {batch_progress:02d}% - Train loss {losses.val:.4f} ({losses.avg:.4f})')
            # batch_progress_old = batch_progress

    LOGGER.info(f'{epoch}: Train loss: {losses.avg:.4f}')
    return losses.avg


def validate(val_loader, model, vocabs, helper_data, criterion):
    losses = AverageMeter()
    active_modules = model.output_modules
    loss_meters = {mn: AverageMeter() for mn in active_modules}
    metrics_modules = [mn for mn in active_modules if mn != ENTITY_POINTER]

    pad = build_pad_dict(vocabs, metrics_modules)
    num_classes = build_num_class_dict(vocabs, metrics_modules)
    acc_calculator = MultiTaskAccTorchmetrics(num_classes, pads=pad, device=DEVICE, averaging_types='micro',
                                              module_names=metrics_modules)  # micro to avoid class imbalance
    accuracies = {mn: AverageMeter() for mn in metrics_modules}

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        for _, batch in tqdm(enumerate(val_loader), desc="\tvalidation", total=len(val_loader)):
            # get inputs
            input = batch.input
            logical_form, predicate_t, type_t = prepad_tensors_with_start_tokens(batch, vocabs, device=DEVICE)

            # compute output
            decoder_input = logical_form[:, :-1]
            if getattr(model, "requires_entity_pointer", False):
                output = model(input, decoder_input, batch.entity_pointer)
            else:
                output = model(input, decoder_input)

            # prepare targets
            target = build_targets_for_modules(batch, helper_data, vocabs, logical_form, predicate_t, type_t,
                                               active_modules, device=DEVICE)

            # compute loss
            loss_dict = criterion(output, target)
            task_key = args.task if args.task in loss_dict else MULTITASK
            loss = loss_dict[task_key]

            # record loss
            losses.update(loss.detach(), input.size(0))
            for mn in active_modules:
                loss_meters[mn].update(loss_dict[mn].detach(), input.size(0))

            # compute accuracies
            if metrics_modules:
                accs = acc_calculator(output, target)
                for name, meter in accuracies.items():
                    meter.update(accs[name])

    LOGGER.info("VALIDATION")
    loss_summary = " | ".join([f"{mn}: {meter.avg:.4f}" for mn, meter in loss_meters.items()])
    acc_summary = " | ".join([f"{mn}: {meter.avg:.4f}" for mn, meter in accuracies.items()]) if metrics_modules else "n/a"
    LOGGER.info(f"\tLoss:: {loss_summary}")
    LOGGER.info(f"\tAccuracy:: {acc_summary}")
    return losses.avg, accuracies


if __name__ == '__main__':
    main()

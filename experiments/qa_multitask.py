import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import qa
from qa_v3 import constrained_loss


class MultiTaskQA(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.qa = backbone
        self.answerability = nn.Linear(backbone.config.hidden_size, 1)
        nn.init.normal_(self.answerability.weight, std=0.02)
        nn.init.zeros_(self.answerability.bias)

    def forward(self, inputs, cls):
        out = self.qa(**inputs, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]
        row = torch.arange(hidden.size(0), device=hidden.device)
        answer = self.answerability(hidden[row, cls]).squeeze(-1)
        return out.start_logits, out.end_logits, answer


def losses(start_logits, end_logits, answer_logits, start, end, roles, cls, answer_weight):
    weights = torch.ones_like(start, dtype=torch.float32)
    span_loss = constrained_loss(start_logits, end_logits, start, end, weights, roles, cls)
    positive = ((start != cls) | (end != cls)).float()
    answer_loss = F.binary_cross_entropy_with_logits(answer_logits.float(), positive)
    return span_loss + answer_weight * answer_loss, span_loss, answer_loss


@torch.inference_mode()
def predict_scores(model, loader, contexts, device, fusion_weight):
    model.eval()
    span = [('NONE', -np.inf) for _ in contexts]
    joint = span.copy()
    for inputs, batch in tqdm(loader, desc='Predicting', leave=False):
        cls = torch.tensor([f[4] for f in batch], device=device)
        starts, ends, answers = model(inputs.to(device), cls)
        starts = starts.float().cpu().numpy()
        ends = ends.float().cpu().numpy()
        answers = answers.float().cpu().numpy()
        for start, end, answer, (_, row, offsets, roles, c, _) in zip(starts, ends, answers, batch):
            price, margin = qa.best_span(start, end, offsets, roles, c, contexts[row])
            if not np.isfinite(margin):
                continue
            if margin > span[row][1]:
                span[row] = price, margin
            score = margin + fusion_weight * float(answer)
            if score > joint[row][1]:
                joint[row] = price, score
    return tuple(pd.DataFrame(x, columns=['price', 'score']) for x in (span, joint))


def report(df, span, joint):
    print('Span-only (same trained backbone):')
    qa.evaluate(df, qa.apply_threshold(span))
    print('Span + Answerability:')
    return qa.evaluate(df, qa.apply_threshold(joint))


def save_checkpoint(model, tokenizer, args, epoch, score):
    path = Path(args.checkpoint)
    model.qa.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(model.answerability.state_dict(), path / 'answerability.pt')
    settings = dict(epoch=epoch, internal_macro_f1=score, model=args.model, seed=args.seed,
                    loss='constrained_span_bce', answer_loss_weight=args.answer_loss_weight,
                    fusion_weight=args.fusion_weight, lr=args.lr, epochs=args.epochs,
                    batch_size=args.batch_size, precision=args.precision_used)
    (path / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print(f'Saved checkpoint: {path}')


def evaluate_checkpoint(args, device, name):
    path = Path(args.checkpoint)
    settings = json.loads((path / 'settings.json').read_text(encoding='utf-8'))
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = MultiTaskQA(AutoModelForQuestionAnswering.from_pretrained(path))
    model.answerability.load_state_dict(torch.load(path / 'answerability.pt', map_location='cpu', weights_only=True))
    model.to(device)
    df = qa.load_data(name)
    features, contexts = qa.make_features(df, tokenizer)
    loader = qa.make_loader(features, tokenizer, args.batch_size)
    span, joint = predict_scores(model, loader, contexts, device, settings['fusion_weight'])
    if name == 'val':
        report(df, span, joint)
    pred = qa.apply_threshold(joint)
    suffix = 'val_predictions' if name == 'val' else 'answer'
    output = Path('predictions') / name / f'{args.run_name}_{suffix}.csv'
    qa.save_predictions(df, pred, output)
    print(f'Saved {output}: {len(pred)} rows')


def train_model(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = MultiTaskQA(AutoModelForQuestionAnswering.from_pretrained(args.model)).to(device)
    train, dev = qa.split_train(qa.load_data('train'))
    if args.smoke:
        train = train.sample(n=min(128, len(train)), random_state=42).reset_index(drop=True)
        dev = dev.sample(n=min(64, len(dev)), random_state=42).reset_index(drop=True)
    print(f'Internal train: {len(train)}, internal val: {len(dev)}')
    train_features, _ = qa.make_features(train, tokenizer, training=True)
    dev_features, dev_contexts = qa.make_features(dev, tokenizer)
    positive = sum(f[-1] != (f[4], f[4]) for f in train_features)
    print(f'Answerability windows: positive={positive}, negative={len(train_features)-positive}')
    train_loader = qa.make_loader(train_features, tokenizer, args.batch_size, shuffle=True)
    dev_loader = qa.make_loader(dev_features, tokenizer, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.smoke else args.epochs
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    supported = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    bf16 = args.precision == 'bf16' or (args.precision == 'auto' and supported)
    if bf16 and not supported:
        raise ValueError('BF16 requires a supported CUDA GPU')
    args.precision_used = 'bf16' if bf16 else 'fp32'
    print(f'Precision: {args.precision_used}; evaluation: FP32; steps per epoch: {len(train_loader)}')
    best = -1.0
    for epoch in range(epochs):
        model.train()
        history = []
        bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for inputs, batch in bar:
            inputs = inputs.to(device)
            start = torch.tensor([f[-1][0] for f in batch], device=device)
            end = torch.tensor([f[-1][1] for f in batch], device=device)
            cls = torch.tensor([f[4] for f in batch], device=device)
            roles = torch.tensor([f[3] + [-1] * (inputs['input_ids'].size(1) - len(f[3])) for f in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
                s, e, a = model(inputs, cls)
                loss, span_loss, answer_loss = losses(s, e, a, start, end, roles, cls, args.answer_loss_weight)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            history.append((loss.item(), span_loss.item(), answer_loss.item()))
            bar.set_postfix(loss=f'{np.mean(history[-50:], axis=0)[0]:.4f}')
        total, span_avg, answer_avg = np.mean(history, axis=0)
        print(f'Epoch {epoch+1}: loss={total:.4f}; span={span_avg:.4f}; answerability={answer_avg:.4f}')
        span, joint = predict_scores(model, dev_loader, dev_contexts, device, args.fusion_weight)
        score = report(dev, span, joint)
        if score > best:
            best = score
            save_checkpoint(model, tokenizer, args, epoch+1, score)
    if not args.smoke:
        del s, e, a, loss, span_loss, answer_loss, optimizer, scheduler, model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        evaluate_checkpoint(args, device, 'val')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=qa.MODEL)
    parser.add_argument('--run-name', default='qa_multitask')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--answer-loss-weight', type=float, default=0.5)
    parser.add_argument('--fusion-weight', type=float, default=1.0)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'bf16'], default='auto')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--eval', action='store_true')
    mode.add_argument('--predict', action='store_true')
    args = parser.parse_args()
    if not args.run_name.startswith('qa_multitask') or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.run_name):
        parser.error('Use a run name starting with qa_multitask')
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite([args.lr, args.answer_loss_weight, args.fusion_weight]).all() or args.lr <= 0 or min(args.answer_loss_weight, args.fusion_weight) < 0:
        parser.error('Invalid hyperparameters')
    if args.smoke:
        args.run_name += '_smoke'
    args.checkpoint = str(Path('checkpoints') / args.run_name)
    path = Path(args.checkpoint)
    if args.eval or args.predict:
        if not all((path / f).is_file() for f in ('config.json', 'settings.json', 'answerability.pt')):
            raise SystemExit(f'Incomplete checkpoint: {path}')
    elif path.exists():
        raise SystemExit(f'Checkpoint already exists: {path}; use a new --run-name')
    set_seed(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    print(f'Device: {device}; run: {args.run_name}; answer loss weight: {args.answer_loss_weight}; fusion weight: {args.fusion_weight}')
    if args.eval or args.predict:
        evaluate_checkpoint(args, device, 'val' if args.eval else 'test')
    else:
        train_model(args, device)


if __name__ == '__main__':
    main()


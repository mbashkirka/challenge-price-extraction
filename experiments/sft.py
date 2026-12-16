import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from qa import load_data, split_train, make_context, evaluate, save_predictions

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
MAX_NEW_TOKENS = 32
SYSTEM = ('Найди максимальную цену, которую покупатель сам предложил или считает приемлемой. '
          'Для диапазона выбери верхнюю границу. Не учитывай цены продавца, скидки, доставку и доплату при обмене. '
          'Верни только исходный фрагмент цены, сохранив регистр, пробелы, валюту и разрядность. '
          'Не включай слова за, до, максимум и завершающий знак вопроса. Если цены нет, верни NONE.')


def safe_text(text):
    return ''.join('\ufffd' if 0xD800 <= ord(c) <= 0xDFFF else c for c in text)


def prompt_ids(row, tokenizer, max_length):
    context, _ = make_context(row)
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': safe_text(context)}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    limit = max_length - MAX_NEW_TOKENS
    truncated = len(ids) > limit
    if truncated:
        left = limit // 2
        ids = ids[:left] + ids[-(limit - left):]
    return ids, truncated


def make_features(df, tokenizer, max_length, training=False):
    features = []
    truncated = 0
    for row in tqdm(df.itertuples(index=False), total=len(df), desc='Tokenizing'):
        prompt, cut = prompt_ids(row, tokenizer, max_length)
        truncated += int(cut)
        answer = []
        if training:
            answer = tokenizer(safe_text(row.target), add_special_tokens=False)['input_ids']
            answer = answer + [tokenizer.eos_token_id]
            if len(answer) > MAX_NEW_TOKENS:
                raise ValueError(f'Target exceeds generation budget: {row.chat_id}')
        features.append((prompt, answer))
    print(f'Truncated dialogs: {truncated}/{len(df)}')
    return features


def make_loader(features, tokenizer, batch_size, training=False):
    pad = tokenizer.pad_token_id

    def collate(batch):
        if training:
            length = max(len(p) + len(a) for p, a in batch)
            ids, masks, labels = [], [], []
            for prompt, answer in batch:
                n = length - len(prompt) - len(answer)
                ids.append(prompt + answer + [pad] * n)
                masks.append([1] * (len(prompt) + len(answer)) + [0] * n)
                labels.append([-100] * len(prompt) + answer + [-100] * n)
            return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks),
                    'labels': torch.tensor(labels)}
        length = max(len(p) for p, _ in batch)
        ids, masks = [], []
        for prompt, _ in batch:
            n = length - len(prompt)
            ids.append([pad] * n + prompt)
            masks.append([0] * n + [1] * len(prompt))
        return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks)}

    return DataLoader(features, batch_size=batch_size, shuffle=training, collate_fn=collate)


def load_base(name, device, fp16):
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16 if fp16 else torch.float32,
        attn_implementation='sdpa'
    )
    return model.to(device)


@torch.inference_mode()
def predict(model, loader, tokenizer, device):
    model.eval()
    predictions = []
    for batch in tqdm(loader, desc='Predicting'):
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id)
        generated = output[:, batch['input_ids'].shape[1]:]
        for text in tokenizer.batch_decode(generated, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False):
            text = text.strip()
            predictions.append(text if text else 'NONE')
    return pd.Series(predictions, dtype=str)


def report(df, predictions):
    evaluate(df, predictions)
    found = 0
    positive = predictions.ne('NONE').sum()
    for row, price in zip(df.itertuples(index=False), predictions):
        if price != 'NONE':
            found += any(price in msg['text'] for msg in json.loads(row.payload) if not msg['side'])
    print(f'Predicted prices found in buyer messages: {found}/{positive}')


def evaluate_checkpoint(args, device, fp16, name, output):
    config = PeftConfig.from_pretrained(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    settings = json.loads((Path(args.checkpoint) / 'settings.json').read_text())
    base = load_base(config.base_model_name_or_path, device, fp16)
    model = PeftModel.from_pretrained(base, args.checkpoint)
    df = load_data(name)
    features = make_features(df, tokenizer, settings['max_length'])
    predictions = predict(model, make_loader(features, tokenizer, args.eval_batch_size), tokenizer, device)
    if name == 'val':
        report(df, predictions)
    save_predictions(df, predictions, output)
    print(f'Saved {output}: {len(predictions)} rows')


def train_model(args, device, fp16):
    train, dev = split_train(load_data('train'))
    if args.smoke:
        train = train.sample(n=min(128, len(train)), random_state=42).reset_index(drop=True)
        dev = dev.sample(n=min(64, len(dev)), random_state=42).reset_index(drop=True)
    print(f'Internal train: {len(train)}, internal val: {len(dev)}')
    start_epoch = 0
    best = -1
    if args.resume:
        checkpoint = Path(args.checkpoint)
        settings = json.loads((checkpoint / 'settings.json').read_text())
        config = PeftConfig.from_pretrained(checkpoint)
        args.model = config.base_model_name_or_path
        args.max_length = settings['max_length']
        start_epoch = int(settings['epoch'])
        best = float(settings['internal_macro_f1'])
        if start_epoch >= args.epochs:
            raise ValueError(f'Checkpoint is already at epoch {start_epoch}; set --epochs above it')
        print(f'Resuming from epoch {start_epoch}; best Macro-F1: {best:.4f}; lr: {args.lr:g}')
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    train_features = make_features(train, tokenizer, args.max_length, training=True)
    dev_features = make_features(dev, tokenizer, args.max_length)
    train_loader = make_loader(train_features, tokenizer, args.batch_size, training=True)
    dev_loader = make_loader(dev_features, tokenizer, args.eval_batch_size)
    model = load_base(args.model, device, fp16)
    if args.resume:
        model = PeftModel.from_pretrained(model, args.checkpoint, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                               target_modules='all-linear', task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.smoke else args.epochs
    steps = math.ceil(len(train_loader) / args.grad_accum) * (epochs - start_epoch)
    warmup = 0 if args.resume else int(steps * 0.05)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    scaler = torch.amp.GradScaler('cuda', enabled=fp16)
    if args.resume:
        set_seed(42 + start_epoch)
    for epoch in range(start_epoch, epochs):
        model.train()
        losses = []
        optimizer.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for i, batch in enumerate(bar):
            batch = {k: v.to(device) for k, v in batch.items()}
            group_size = min(args.grad_accum, len(train_loader) - (i // args.grad_accum) * args.grad_accum)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            scaler.scale(loss / group_size).backward()
            losses.append(loss.item())
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            bar.set_postfix(loss=f'{np.mean(losses[-50:]):.4f}')
        print(f'Epoch {epoch+1} loss: {np.mean(losses):.4f}')
        predictions = predict(model, dev_loader, tokenizer, device)
        score = evaluate(dev, predictions)
        if score > best:
            best = score
            model.save_pretrained(args.checkpoint)
            tokenizer.save_pretrained(args.checkpoint)
            (Path(args.checkpoint) / 'settings.json').write_text(json.dumps({
                'max_length': args.max_length, 'epoch': epoch + 1, 'internal_macro_f1': score
            }, indent=2))
            print(f'Saved checkpoint: {args.checkpoint}')
    if not args.smoke:
        del optimizer, scheduler, params, model, loss, batch
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        evaluate_checkpoint(args, device, fp16, 'val', 'predictions/val/sft_val_predictions.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--checkpoint', default='checkpoints/sft')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--max-length', type=int, default=768)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--fp32', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--eval', action='store_true')
    modes.add_argument('--predict', action='store_true')
    modes.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 5e-5 if args.resume else 1e-4
    if args.lr <= 0:
        parser.error('Learning rate must be positive')
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.grad_accum) < 1 or args.max_length < 512:
        parser.error('Invalid training configuration')
    if args.smoke:
        args.checkpoint = 'checkpoints/sft_smoke'
    set_seed(42)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    fp16 = device.type == 'cuda' and not args.fp32
    print(f'Device: {device}; FP16: {fp16}')
    if args.eval:
        evaluate_checkpoint(args, device, fp16, 'val', 'predictions/val/sft_val_predictions.csv')
    elif args.predict:
        evaluate_checkpoint(args, device, fp16, 'test', 'predictions/test/sft_answer.csv')
    else:
        train_model(args, device, fp16)


if __name__ == '__main__':
    main()


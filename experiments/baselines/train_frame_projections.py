"""Pretrain Frame Projections on DS03 train flights and fit frozen-view mappers."""
from __future__ import annotations

import argparse
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import build_model
from utils.experiment import append_history, save_config, save_experiment_checkpoint, start_run


def run(config_path: str, run_dir: str, device: str, smoke: bool = False):
    config, output, train, _ = start_run(config_path, run_dir, 'frame_projections', device, smoke)
    settings = config['training']
    batch_size = settings['batch_size']
    if not 2 <= batch_size <= len(train) or min(settings['pretrain_epochs'], settings['mapper_epochs']) < 1:
        raise ValueError('need at least two train flights per batch and positive budgets for both stages')
    if smoke:
        settings.update(pretrain_epochs=1, mapper_epochs=1, max_batches_per_epoch=1)
    if device == 'cuda':
        config['run_metadata'].update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    save_config(output, config)

    model = build_model(config, config['model']).to(device)
    data = TensorDataset(train.x, train.mask)
    generator = torch.Generator().manual_seed(settings['seed'])
    batches = DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True, generator=generator)
    adam = dict(lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    optimizer = torch.optim.Adam(model.parameters(), **adam)
    epochs = 0
    for stage in ('pretrain', 'mapper'):
        if stage == 'mapper':
            optimizer.zero_grad(set_to_none=True)
            model.eval().requires_grad_(False)
            model.fourier_mapper.train().requires_grad_(True)
            model.gabor_mapper.train().requires_grad_(True)
            with torch.no_grad():
                pairs = [model.encode_views(x.to(device), mask.to(device))
                         for x, mask in DataLoader(data, batch_size=batch_size)]
                embeddings = TensorDataset(*(torch.cat(view) for view in zip(*pairs, strict=True)))
            del pairs
            batches = DataLoader(embeddings, batch_size=batch_size, shuffle=True, generator=generator)
            optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), **adam)
        for stage_epoch in range(1, settings[f'{stage}_epochs'] + 1):
            started = time.perf_counter()
            steps = samples = 0
            contrast_total = mapping_total = 0.0
            for batch in batches:
                if stage == 'pretrain':
                    x, mask = batch
                    contrast, mapping = model.pretraining_losses(x.to(device), mask.to(device))
                    loss = contrast + mapping
                    contrast_total += float(contrast.detach()) * len(x)
                else:
                    time_view, fourier, gabor = batch
                    mapping = (F.l1_loss(model.fourier_mapper(time_view), fourier)
                               + F.l1_loss(model.gabor_mapper(time_view), gabor))
                    loss = mapping
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'nonfinite {stage} loss at epoch {stage_epoch}, step {steps + 1}')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                samples += len(batch[0])
                mapping_total += float(mapping.detach()) * len(batch[0])
                steps += 1
                if smoke:
                    break
            epochs += 1
            append_history(output, dict(epoch=epochs, stage=stage, stage_epoch=stage_epoch,
                contrastive_loss=contrast_total / samples if stage == 'pretrain' else None,
                mapping_loss=mapping_total / samples, optimizer_steps=steps, samples_drawn=samples,
                seconds=time.perf_counter() - started), first=epochs == 1)

    save_experiment_checkpoint(output / 'best.pt', model, optimizer, config, 'mapper', epochs)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/baselines/frame_projections.yaml')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA device unavailable')
    torch.set_num_threads(args.threads)
    run(args.config, args.run_dir, args.device, args.smoke)


if __name__ == '__main__':
    main()

"""Fit the UIHAE observation autoencoder and within-unit time regularizer."""
import argparse
import time

import numpy as np
import torch

from dataset import WithinUnitPairBatches, window_end_times
from models import build_model
from models.uihae import within_unit_correlation
from utils.experiment import append_history, save_config, save_experiment_checkpoint, start_run


def run(config_path: str, run_dir: str, device: str, smoke: bool = False):
    config, output, train, val = start_run(config_path, run_dir, 'uihae', device, smoke)
    settings = config['training']
    if settings['epochs'] < 1:
        raise ValueError('UIHAE requires at least one epoch')
    if smoke:
        settings.update(epochs=1, max_batches_per_epoch=1)
    sampler = WithinUnitPairBatches(train, settings['batch_size'], settings['seed'])
    config['run_metadata'].update(n_train_windows=len(train), n_val_windows=len(val),
                                  n_train_flights=len(train.flight_keys),
                                  sampling='shuffle within-unit pairs, then mix them across batches')
    if str(device).startswith('cuda'):
        config['run_metadata'].update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
    save_config(output, config)
    model = build_model(config, dict(config['model'], window_length=train.window_length)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'],
                                 weight_decay=settings['weight_decay'])
    times = torch.as_tensor(window_end_times(train), dtype=torch.float32, device=device)
    # Materialize each flight once. Overlapping windows are gathered per batch.
    signals = torch.cat(train.flights_x).to(device)
    conditions = torch.cat(train.flights_w).to(device)
    offsets = np.cumsum([0, *(len(x) for x in train.flights_x[:-1])])
    starts = offsets[train.index[:, 0]] + train.index[:, 1]
    steps = torch.arange(train.window_length, device=device)
    units = train.samples[:, 0]
    for epoch in range(1, settings['epochs'] + 1):
        started = time.perf_counter()
        totals = torch.zeros(4, device=device, dtype=torch.float64)
        n_windows = n_groups = 0
        for batch_index, batch in enumerate(sampler):
            indices = torch.as_tensor(starts[batch], device=device)[:, None] + steps
            batch_units = units[batch]
            membership = torch.as_tensor(np.unique(batch_units)[:, None] == batch_units, device=device)
            x, w = signals[indices], conditions[indices]
            optimizer.zero_grad(set_to_none=True)
            prediction, z = model(x, w)
            reconstruction = (prediction - x).abs().mean()
            correlation, active, constant = within_unit_correlation(z, times[batch], membership)
            loss = reconstruction + settings['correlation_weight'] * correlation
            loss.backward()
            optimizer.step()
            totals += torch.stack((reconstruction.detach() * len(batch),
                                   correlation.detach() * len(membership), active, constant))
            n_windows += len(batch)
            n_groups += len(membership)
            if smoke:
                break
        if not torch.isfinite(totals).all():
            raise FloatingPointError(f'nonfinite UIHAE training loss at epoch {epoch}')
        rec, corr, active, constant = totals.tolist()
        append_history(output, dict(epoch=epoch, reconstruction_mae=rec / n_windows,
                                    correlation_penalty=corr / n_groups, active_fraction=active / n_groups,
                                    zero_variance_groups=int(constant), unit_groups=n_groups,
                                    windows=n_windows, optimizer_steps=batch_index + 1,
                                    seconds=time.perf_counter() - started), first=epoch == 1)
    save_experiment_checkpoint(output / 'best.pt', model, optimizer, config, 'uihae', epoch)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/baselines/uihae.yaml')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.config, args.run_dir, args.device, args.smoke)


if __name__ == '__main__':
    main()

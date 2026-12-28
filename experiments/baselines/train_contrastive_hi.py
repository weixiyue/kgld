"""Train Contrastive HI using only sensors, validity masks and train flight keys."""
from __future__ import annotations

import argparse
import time

import torch

from dataset import healthy_training_indices, resample_flights
from models import build_model
from models.contrastive_hi import temporal_triplet_loss
from utils.experiment import append_history, save_config, save_experiment_checkpoint, start_run


def run(config_path: str, run_dir: str, device: str, smoke: bool = False):
    config, output, train, _ = start_run(config_path, run_dir, 'contrastive_hi', device, smoke)
    settings = config['training']
    if (config['data'].get('input_mode', 'flight') != 'flight' or settings['epochs'] < 1
            or settings['positive_cycle_radius'] < 1 or settings['margin'] <= 0
            or not 0 < settings['svm_nu'] <= 1):
        raise ValueError('invalid flight input, epoch budget or temporal triplet/OC-SVM settings')
    if smoke:
        settings['epochs'] = 1
    model = build_model(config, config['model']).to(device)
    cycles = torch.tensor([cycle for _, cycle in train.samples], device=device)
    gap = (cycles[:, None] - cycles).abs()
    diagonal = torch.eye(len(train), dtype=torch.bool, device=device)
    positives = (gap <= settings['positive_cycle_radius']) & ~diagonal
    if not (positives.any(dim=1) & (gap > settings['positive_cycle_radius']).any(dim=1)).all():
        raise ValueError('every training anchor requires a temporal positive and negative')
    reference = healthy_training_indices(train, settings['healthy_cycle_threshold'])
    config['run_metadata'].update(n_train=len(train), sampling='one full train batch per epoch',
                                  healthy_reference_keys=[list(train.samples[i]) for i in reference])
    if device == 'cuda':
        config['run_metadata'].update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    save_config(output, config)
    signals = resample_flights(train.x, train.mask, model.length).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    for epoch in range(1, settings['epochs'] + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = temporal_triplet_loss(model.encoder(signals), positives, settings['margin'])
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite triplet loss at epoch {epoch}')
        loss.backward()
        optimizer.step()
        append_history(output, dict(epoch=epoch, triplet_loss=float(loss.detach()),
                                    optimizer_steps=1, samples_drawn=len(train),
                                    seconds=time.perf_counter() - started),
                       first=epoch == 1, echo=epoch in (1, settings['epochs']) or epoch % 50 == 0)

    model.eval()
    with torch.no_grad():
        model.fit_reference(model.encoder(signals[reference]), nu=settings['svm_nu'])
    save_experiment_checkpoint(output / 'best.pt', model, optimizer, config, 'contrastive_hi', epoch)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/baselines/contrastive_hi.yaml')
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

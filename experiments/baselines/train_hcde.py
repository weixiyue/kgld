"""Train the DS03 H-CDE with next-knot sensor prediction on train flights."""
import argparse
import time

import torch

from dataset import flight_trajectories
from models import build_model
from utils.experiment import append_history, save_config, save_experiment_checkpoint, start_run


def run(config_path: str, run_dir: str, device: str, smoke: bool = False):
    config, output, train, _ = start_run(config_path, run_dir, 'hcde', device, smoke)
    settings = config['training']
    if settings['epochs'] < 1:
        raise ValueError('H-CDE requires at least one epoch')
    if smoke:
        settings['epochs'] = 1
    model = build_model(config, config['model']).to(device)
    keys, *packed = flight_trajectories(train, model.fast_length)
    packed = [value.to(device) for value in packed]
    target = packed[-1][:, 1:, model.condition_dim:]
    config['run_metadata'].update(n_train=len(keys), forecast_knots_per_flight=target.shape[1],
                                  sampling='one full batch of independent training trajectories per epoch')
    if str(device).startswith('cuda'):
        config['run_metadata'].update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
    save_config(output, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'],
                                 weight_decay=settings['weight_decay'])
    for epoch in range(1, settings['epochs'] + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        prediction, _, _ = model(*packed)
        loss = (prediction - target).square().mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['max_grad_norm'],
                                              error_if_nonfinite=True)
        optimizer.step()
        append_history(output, dict(epoch=epoch, forecast_mse=float(loss.detach()),
                                    grad_norm=float(grad), flights=len(keys), optimizer_steps=1,
                                    seconds=time.perf_counter() - started), first=epoch == 1,
                       echo=epoch in (1, settings['epochs']) or epoch % 10 == 0)
    save_experiment_checkpoint(output / 'best.pt', model, optimizer, config, 'hcde', epoch)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/baselines/hcde.yaml')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.config, args.run_dir, args.device, args.smoke)


if __name__ == '__main__':
    main()

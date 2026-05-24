#!/usr/bin/env python3
"""
Sanity check for collected episodes. No ROS needed.
Usage: python3 verify_dataset.py /tmp/nav_episodes
"""
import sys
import os
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def verify(ep_dir: str):
    files = sorted(Path(ep_dir).glob('*.hdf5'))
    if not files:
        print(f'No HDF5 files found in {ep_dir}')
        return

    print(f'Found {len(files)} episodes\n')
    total_steps   = 0
    success_count = 0
    all_actions   = []

    for i, fp in enumerate(files):
        with h5py.File(fp) as f:
            images  = f['images'][:]
            actions = f['actions'][:]
            instr   = f.attrs.get('instruction', '?')
            success = f.attrs.get('success', False)

        total_steps += len(images)
        all_actions.append(actions)
        if success:
            success_count += 1

        if i < 5:
            print(f'[{fp.name}]')
            print(f'  instruction : {instr}')
            print(f'  steps       : {len(images)}')
            print(f'  success     : {success}')
            print(f'  image shape : {images.shape}  dtype={images.dtype}')
            print(f'  action range: '
                  f'vx=[{actions[:,0].min():.3f}, {actions[:,0].max():.3f}]  '
                  f'wz=[{actions[:,1].min():.3f}, {actions[:,1].max():.3f}]')
            print()

    all_actions = np.concatenate(all_actions)
    print('─── Summary ─────────────────────────────────')
    print(f'  Episodes    : {len(files)}')
    print(f'  Successful  : {success_count} '
          f'({100 * success_count / len(files):.1f}%)')
    print(f'  Total steps : {total_steps}')
    print(f'  Avg steps   : {total_steps / len(files):.1f}')
    print(f'  vx  mean={all_actions[:,0].mean():.3f} '
          f'std={all_actions[:,0].std():.3f}')
    print(f'  wz  mean={all_actions[:,1].mean():.3f} '
          f'std={all_actions[:,1].std():.3f}')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(all_actions[:, 0], bins=50, color='steelblue')
    axes[0].set_title('Linear velocity (vx)')
    axes[0].set_xlabel('m/s')
    axes[1].hist(all_actions[:, 1], bins=50, color='coral')
    axes[1].set_title('Angular velocity (wz)')
    axes[1].set_xlabel('rad/s')
    plt.tight_layout()
    out = os.path.join(ep_dir, 'action_distributions.png')
    plt.savefig(out)
    print(f'\nPlot saved → {out}')


if __name__ == '__main__':
    ep_dir = sys.argv[1] if len(sys.argv) > 1 else '/tmp/nav_episodes'
    verify(ep_dir)

"""
Convert collected HDF5 episodes to RLDS TFRecord format.
Usage:
    python3 convert_to_rlds.py \
        --hdf5_dir /tmp/nav_episodes \
        --output_dir /tmp/rlds/sim_nav_dataset/1.0.0
"""
import argparse, json, os
from pathlib import Path
import h5py, numpy as np, tensorflow as tf


def compute_stats(hdf5_dir):
    acts = np.concatenate([
        h5py.File(f)['actions'][:]
        for f in Path(hdf5_dir).glob('*.hdf5')
        if h5py.File(f).attrs.get('success', False)
    ])
    return {'sim_nav_dataset': {'action': {
        'min':  acts.min(0).tolist(),
        'max':  acts.max(0).tolist(),
        'mean': acts.mean(0).tolist(),
        'std':  acts.std(0).tolist(),
        'q01':  np.quantile(acts, 0.01, 0).tolist(),
        'q99':  np.quantile(acts, 0.99, 0).tolist(),
    }}}


def serialize(images, actions, instruction):
    T = len(images)
    def b(v): return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))
    def i(v): return tf.train.Feature(int64_list=tf.train.Int64List(value=[v]))
    img_f, act_f, ins_f, lst_f = [], [], [], []
    for t in range(T):
        img_f.append(b(tf.image.encode_jpeg(tf.constant(images[t])).numpy()))
        act_f.append(b(actions[t].astype(np.float32).tobytes()))
        ins_f.append(b(instruction.encode()))
        lst_f.append(i(int(t == T - 1)))
    def fl(feats): return tf.train.FeatureList(feature=feats)
    return tf.train.SequenceExample(
        context=tf.train.Features(feature={
            'episode_id': b(instruction.encode())}),
        feature_lists=tf.train.FeatureLists(feature_list={
            'image': fl(img_f), 'action': fl(act_f),
            'instruction': fl(ins_f), 'is_last': fl(lst_f),
        }))


def convert(hdf5_dir, output_dir, shard_size=50):
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(Path(hdf5_dir).glob('*.hdf5'))

    episodes = []
    for fp in files:
        with h5py.File(fp) as f:
            if not f.attrs.get('success', False):
                continue
            episodes.append({
                'images':      f['images'][:],
                'actions':     f['actions'][:],
                'instruction': str(f.attrs['instruction']),
            })
    print(f'Converting {len(episodes)} successful episodes...')

    stats = compute_stats(hdf5_dir)
    with open(f'{output_dir}/dataset_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print('Saved dataset_statistics.json')

    total = (len(episodes) // shard_size) + 1
    for si, start in enumerate(range(0, len(episodes), shard_size)):
        path = (f'{output_dir}/sim_nav_dataset-train'
                f'.tfrecord-{si:05d}-of-{total:05d}')
        with tf.io.TFRecordWriter(path) as w:
            for ep in episodes[start:start + shard_size]:
                w.write(serialize(
                    ep['images'], ep['actions'],
                    ep['instruction']).SerializeToString())
        print(f'  Shard {si} → {path}')
    print('Done.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hdf5_dir',    default='/tmp/nav_episodes')
    p.add_argument('--output_dir',  default='/tmp/rlds/sim_nav_dataset/1.0.0')
    p.add_argument('--shard_size',  type=int, default=50)
    args = p.parse_args()
    convert(args.hdf5_dir, args.output_dir, args.shard_size)

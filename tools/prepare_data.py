"""Check downloaded annotations and paired image paths without modifying data."""
import argparse
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {'mbu': 'AUBD', 'mmuav': 'MMUAV-SF', 'mmfw': 'MMFW-UAV'}
COUNTS = {
    'mbu': [(3765, 3731), (1561, 1521), (2147, 2119)],
    'mmuav': [(3397, 3397), (1460, 1460), (2628, 2628)],
    'mmfw': [(6678, 6678), (1555, 1555), (1609, 1609)],
}


def inside(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f'Path outside the data directory: {relative}')
    return path


def prepare(dataset, data_root):
    data_root = Path(data_root).resolve()
    config = yaml.safe_load((ROOT / f'configs/raoc_det/{dataset}.yml').read_text(encoding='utf-8'))
    missing = []
    for split, expected_counts in zip(('train', 'val', 'test'), COUNTS[dataset]):
        relative = Path(config['__profiles__'][f'export_{split}']['val_dataloader']['dataset']['ann_file']).relative_to('data')
        target = inside(data_root, relative)
        if not target.is_file():
            raise FileNotFoundError(f'Missing {target}. Download the dataset and arrange its annotation files as described in docs/USAGE.md.')
        data = json.loads(target.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in ('images', 'annotations', 'categories')):
            raise ValueError(f'{target}: expected COCO-style images, annotations and categories.')
        actual_counts = (len(data['images']), len(data['annotations']))
        if actual_counts != expected_counts:
            raise ValueError(f'{target}: expected {expected_counts} images/annotations, found {actual_counts}. Check the split.')
        ids = {record['id'] for record in data['images']}
        if len(ids) != len(data['images']) or any(a['image_id'] not in ids for a in data['annotations']):
            raise ValueError(f'{target}: duplicate image IDs or annotations referencing absent images.')
        dataset_root = (data_root / DATASETS[dataset]).resolve()
        count = 0
        for record in data['images']:
            for key in ('file_name_ir', 'file_name_rgb_ori'):
                relative = record.get('file_name_ir', record.get('file_name')) if key == 'file_name_ir' else record.get(key)
                if not isinstance(relative, str) or not relative:
                    raise ValueError(f'{target}: image {record["id"]} is missing {key}.')
                image = inside(dataset_root, relative)
                if not image.is_file():
                    count += 1
                    if len(missing) < 6:
                        missing.append(str(image))
        print(f'{dataset}/{split}: {actual_counts[0]} pairs, {actual_counts[1]} annotations, {count} missing images')
    if missing:
        raise FileNotFoundError('Place the original images at the paths recorded in the annotations. Examples:\n' + '\n'.join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--check-only', action='store_true', help='Compatibility option; all operations are read-only.')
    args = parser.parse_args()
    try:
        prepare(args.dataset, args.data_root)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()

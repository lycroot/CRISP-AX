from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()
"""CPU-only behavioral checks and full validation re-evaluation for three R2 runs.

Original files stay unchanged. Synthetic training uses a tiny diagnostic model
in a temporary directory, not R3D-18 retraining or new paper results.
"""
import contextlib
import csv
import hashlib
import io
import json
import platform
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = external("context_task_root")
BACKEND = ROOT / 'source/reproducibility/baseline-video-r3d18'
sys.path.insert(0, str(BACKEND))
from axhome_video.cache import VideoCacheConfig, cache_path
from axhome_video.data import VideoSampleRecord, load_video_manifest
from axhome_video.model import build_video_model
from axhome_video.torch_data import CachedVideoDataset
import axhome_video.training as training

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
TZ = timezone(timedelta(hours=8))
CLASSES = ('fall_like', 'post_fall_wave', 'sit_down', 'stand_up')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def independent_scores(true, pred):
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (true, pred), 1)
    f1 = []
    for c in range(4):
        denominator = int(matrix[c].sum() + matrix[:, c].sum())
        f1.append(2 * int(matrix[c, c]) / denominator if denominator else 0)
    return {'accuracy': float(np.trace(matrix) / len(true)), 'macro_f1': float(np.mean(f1)),
            'confusion_matrix': matrix.tolist()}


def progress(text):
    print(text, file=sys.stderr, flush=True)


report = {'started_at': datetime.now(TZ).isoformat(), 'python': platform.python_version(),
          'torch': torch.__version__, 'device': 'cpu', 'real_model_training_performed': False}

# Test the original full trainer, dataset loader, optimizer and metric writer
# using a tiny model. Only test labels differ between two otherwise equal runs.
control_trace = []
initial_states = []
control_outputs = []
original_epoch = training._run_epoch


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(3)
        self.fc = nn.Linear(3, 4)

    def forward(self, inputs):
        return self.fc(self.bn(inputs.mean(dim=(2, 3, 4))))


def factory(_count):
    model = TinyModel()
    initial_states.append(state_digest(model))
    return model


def traced_epoch(model, loader, criterion, device, **kwargs):
    phase = loader.dataset.samples[0].sample_id.split('_')[0]
    sample_ids = {s.sample_id for s in loader.dataset.samples}
    assert all(s.startswith(phase + '_') for s in sample_ids)
    assert (kwargs['optimizer'] is not None) == (phase == 'train')
    before = state_digest(model)
    forward_calls = []

    def hook(_module, args):
        forward_calls.append({'argument_count': len(args), 'grad_enabled': torch.is_grad_enabled(),
                              'training_flag': model.training})
        assert len(args) == 1 and args[0].ndim == 5

    handle = model.register_forward_pre_hook(hook)
    result = original_epoch(model, loader, criterion, device, **kwargs)
    handle.remove()
    after = state_digest(model)
    assert set(result[2]) == sample_ids
    if phase != 'train':
        assert before == after
        assert all(not call['grad_enabled'] and not call['training_flag'] for call in forward_calls)
    else:
        assert before != after
        assert all(call['grad_enabled'] and call['training_flag'] for call in forward_calls)
    control_trace.append({'phase': phase, 'samples': len(sample_ids), 'state_changed': before != after,
                          'forward_calls': forward_calls})
    return result


with tempfile.TemporaryDirectory(prefix='r2-leakage-control-') as temporary:
    temp = Path(temporary)
    cache_config = VideoCacheConfig(frames=2, height=112, width=112)
    config = training.TrainingConfig(epochs=2, batch_size=4, learning_rate=0.01,
        patience=5, num_workers=0, seed=2026, device='cpu', amp=False, pretrained=False)
    rng = np.random.default_rng(20261111)
    arrays = {(part, i): rng.integers(0, 256, (2, 112, 112, 3), dtype=np.uint8)
              for part in ('train', 'validation', 'test') for i in range(8)}
    try:
        training._run_epoch = traced_epoch
        for variant in ('original_test_labels', 'rotated_test_labels'):
            parts = {}
            cache = temp / variant / 'cache'
            for part in ('train', 'validation', 'test'):
                records = []
                for i in range(8):
                    label = (i + (1 if variant == 'rotated_test_labels' and part == 'test' else 0)) % 4
                    record = VideoSampleRecord(f'{part}_{i}', 'synthetic', 'synthetic', part, 'synthetic',
                        CLASSES[label], str(i), temp / 'unused.mp4', 2, 30., 'ok', 'ok')
                    destination = cache_path(cache, record, cache_config)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    np.save(destination, arrays[(part, i)], allow_pickle=False)
                    records.append(record)
                parts[part] = records
            output = temp / variant / 'result'
            with contextlib.redirect_stdout(io.StringIO()):
                training.train_sample_split(temp, train_samples=parts['train'], val_samples=parts['validation'],
                    test_samples=parts['test'], output_dir=output, run_metadata={'audit_control': variant},
                    cache_root=cache, cache_config=cache_config, training_config=config,
                    class_names=CLASSES, model_factory=factory)
            checkpoint = torch.load(output / 'best_model.pt', map_location='cpu', weights_only=True)
            control_outputs.append({'history': rows(output / 'history.csv'),
                'predictions': rows(output / 'predictions.csv'), 'state': checkpoint['model_state_dict']})
        assert initial_states[0] == initial_states[1]
        assert control_outputs[0]['history'] == control_outputs[1]['history']
        assert all(torch.equal(value, control_outputs[1]['state'][name]) for name, value in control_outputs[0]['state'].items())
        assert [r['pred_index'] for r in control_outputs[0]['predictions']] == [r['pred_index'] for r in control_outputs[1]['predictions']]
        assert all(a['true_index'] != b['true_index'] for a, b in zip(control_outputs[0]['predictions'], control_outputs[1]['predictions']))
        try:
            training._validate_partitions(parts['train'], parts['train'], parts['test'])
        except ValueError as exc:
            overlap_guard = str(exc)
        else:
            raise AssertionError('Overlap rejection missing')
    finally:
        training._run_epoch = original_epoch
report['synthetic_controls'] = {'same_initial_state_on_each_fresh_training_call': True,
    'changing_only_test_labels_does_not_change_training_history': True,
    'changing_only_test_labels_does_not_change_selected_weights': True,
    'changing_only_test_labels_does_not_change_predictions': True,
    'validation_and_test_leave_parameters_and_bn_buffers_unchanged': True,
    'model_receives_only_pixel_tensor': True, 'overlap_guard': overlap_guard, 'trace': control_trace,
    'scope': 'Two two-epoch synthetic CPU runs using the original trainer and a tiny model. These are code controls, not additional dataset experiments.'}
progress('Original training-code behavioral controls passed.')

release = ROOT / 'inputs/CRISP-AX'
sample_map = {s.sample_id: s for s in load_video_manifest(release)}
selected_runs = ['E1_test_P01_P02_seen_env', 'E2_test_P03_P04_unseen_env', 'E3_test_P07_P08_unseen_env']
report['validation_rechecks'] = []
for run_id in selected_runs:
    started = time.monotonic()
    progress(f'Re-evaluating complete validation set: {run_id} (224 clips, CPU)')
    split = rows(ROOT / 'runs' / run_id / 'split_assignments.csv')
    chosen = [sample_map[r['sample_id']] for r in split if r['split'] == 'validation']
    assert len(chosen) == 224
    dataset = CachedVideoDataset(chosen, cache_root=ROOT / 'video-cache', cache_config=VideoCacheConfig(),
        action_to_index={name: i for i, name in enumerate(CLASSES)}, training=False)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    checkpoint = torch.load(ROOT / 'runs' / run_id / 'best_model.pt', map_location='cpu', weights_only=True)
    model = build_video_model(num_classes=4, arch='r3d_18', pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    before = state_digest(model)
    loss, metrics, sample_ids, true, predicted = original_epoch(model, loader, nn.CrossEntropyLoss(),
        torch.device('cpu'), optimizer=None, scaler=None, amp_enabled=False, class_names=CLASSES)
    assert state_digest(model) == before
    calculated = independent_scores(true, predicted)
    assert calculated['macro_f1'] == metrics['macro_f1']
    recorded = rows(ROOT / 'runs' / run_id / 'history.csv')[checkpoint['best_epoch'] - 1]
    # Report, rather than conceal, any discrepancy from recorded validation.
    predictions = [{'sample_id': sid, 'true_index': int(a), 'pred_index': int(b)}
                   for sid, a, b in zip(sample_ids, true, predicted)]
    recheck = {'run_id': run_id, 'checkpoint_epoch': checkpoint['best_epoch'], 'samples': len(chosen),
        'metrics': calculated, 'recorded_macro_f1': float(recorded['val_macro_f1']),
        'matches_recorded_validation_macro_f1': abs(calculated['macro_f1'] - float(recorded['val_macro_f1'])) < 1e-12,
        'cpu_float32_loss': loss, 'original_gpu_amp_loss': float(recorded['val_loss']),
        'parameters_and_bn_buffers_unchanged': True,
        'cyclically_relabelled_scores_from_same_predictions': independent_scores((true + 1) % 4, predicted),
        'predictions': predictions, 'elapsed_seconds': time.monotonic() - started}
    report['validation_rechecks'].append(recheck)
    progress(f'Validation finished: {run_id}, F1={calculated["macro_f1"]:.6f}, {recheck["elapsed_seconds"]:.1f}s')
report['finished_at'] = datetime.now(TZ).isoformat()
report['validation_rechecked_total_clips'] = sum(r['samples'] for r in report['validation_rechecks'])
print(json.dumps(report, ensure_ascii=False, indent=2))

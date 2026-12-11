"""Checkpoint rotation must preserve the best NLL and a usable latest model."""

from pathlib import Path

import pytest

from ctrlg.checkpoints import CheckpointRetention


class Model:
    def __init__(self):
        self.saved = []

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True)
        (path / 'weights').write_text(path.name)
        self.saved.append(path.name)


def checkpoints(root):
    return {path.name for path in root.glob('checkpoint-*') if path.is_dir()}


def test_rotates_latest_and_best_after_successful_saves(tmp_path):
    model = Model()
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, -10, -5, force=True)
    retention.save(model, 1, -10, -3)  # best saved outside the periodic interval
    assert checkpoints(tmp_path) == {'checkpoint-1'}
    retention.save(model, 2, -1, -4, force=True)  # train score must not select best
    assert checkpoints(tmp_path) == {'checkpoint-1', 'checkpoint-2'}
    retention.save(model, 3, -1, -6)
    assert checkpoints(tmp_path) == {'checkpoint-1', 'checkpoint-2'}
    retention.save(model, 4, -10, -3)  # exact tie prefers the later step
    assert checkpoints(tmp_path) == {'checkpoint-4'}
    retention.save(model, 5, -10, -7, force=True)  # final off-interval step
    retention.save(model, 5, -10, -7, force=True)  # avoid duplicate final writes
    assert checkpoints(tmp_path) == {'checkpoint-4', 'checkpoint-5'}
    assert model.saved == ['checkpoint-0', 'checkpoint-1', 'checkpoint-2',
                           'checkpoint-4', 'checkpoint-5']
    assert (tmp_path / 'checkpoint-4/weights').read_text() == 'checkpoint-4'


@pytest.mark.parametrize('dev_ll', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_score_cannot_replace_best(tmp_path, dev_ll):
    model = Model()
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, -1, -2, force=True)
    retention.save(model, 1, -1, dev_ll, force=True)
    assert retention.best == (0, -1, -2)
    assert checkpoints(tmp_path) == {'checkpoint-0', 'checkpoint-1'}


def test_failed_save_preserves_previous_checkpoints(tmp_path):
    model = Model()
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, -1, -2, force=True)
    retention.save(model, 1, -1, -3, force=True)

    class FailingModel:
        def save_pretrained(self, path):
            raise OSError('disk full')

    with pytest.raises(OSError, match='disk full'):
        retention.save(FailingModel(), 2, -1, -1)
    assert checkpoints(tmp_path) == {'checkpoint-0', 'checkpoint-1'}
    assert retention.best == (0, -1, -2)
    assert retention.latest == 1


def test_without_validation_keeps_only_latest_and_preserves_other_artifacts(tmp_path):
    model = Model()
    (tmp_path / 'checkpoint-backup').mkdir()
    (tmp_path / 'checkpoint-99').write_text('a file, not a model directory')
    (tmp_path / 'training_data_metadata.json').write_text('{}')
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, force=True)
    retention.save(model, 8, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-8', 'checkpoint-backup'}
    assert (tmp_path / 'checkpoint-99').is_file()
    assert (tmp_path / 'training_data_metadata.json').read_text() == '{}'


def test_resume_recovers_best_saved_score_from_preceding_run(tmp_path):
    for step in (0, 1, 2, 3, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    log = tmp_path / 'train.log'
    run = "{'model_path': 'model', 'em_schedule': '4,1'}\n"
    log.write_text(run + '0\t-1\t100\n' + run
                   + '1\t-9\t-2\n2\t-1\t-4\n3\t-1\t-1\n4\t-1\t-5\n'
                   + run)
    # Ignore older runs and checkpoints beyond an explicitly rolled-back step.
    retention = CheckpointRetention(tmp_path, 2, log)
    assert retention.best == (1, -9, -2)
    retention.save(Model(), 2, -1, -4, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-1', 'checkpoint-2'}
    assert CheckpointRetention(tmp_path, 0, log).best is None

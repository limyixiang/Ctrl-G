"""Bound HMM training storage to the latest checkpoint and the best dev NLL."""

import math
from pathlib import Path
import re
import shutil


CHECKPOINT_DIRECTORY = re.compile(r'checkpoint-(\d+)$')


class CheckpointRetention:
    """Save new dev optima immediately; rotate periodic and final checkpoints.

    Only rank zero should use this class. Scores are log likelihoods, so a
    larger development score means a smaller NLL. Exact ties prefer later steps.
    """

    def __init__(self, model_path, checkpoint, log_file=None):
        self.root = Path(model_path).resolve()
        self.latest = checkpoint
        self.best = None  # (step, train log likelihood, dev log likelihood)
        if checkpoint > 0 and log_file is not None and Path(log_file).is_file():
            self._restore_best(log_file, checkpoint)

    def _restore_best(self, log_file, checkpoint):
        # The CLI has already appended this run's arguments. Use the preceding
        # nonempty run, whose best score will also be logged in the resumed run.
        metrics, previous = {}, {}
        with open(log_file, encoding='utf-8') as source:
            for line in source:
                if line.startswith('{') and "'em_schedule'" in line and "'model_path'" in line:
                    if metrics:
                        previous = metrics
                    metrics = {}
                    continue
                columns = line.strip().split('\t')
                if len(columns) != 3:
                    continue
                try:
                    step, train_ll, dev_ll = int(columns[0]), float(columns[1]), float(columns[2])
                except ValueError:
                    continue
                if math.isfinite(dev_ll):
                    metrics[step] = (step, train_ll, dev_ll)
        candidates = [scores for step, scores in (metrics or previous).items()
                      if step <= checkpoint and (self.root / f'checkpoint-{step}').is_dir()]
        if candidates:
            self.best = max(candidates, key=lambda scores: (scores[2], scores[0]))

    def save(self, model, checkpoint, train_ll=None, dev_ll=None, *, force=False):
        is_best = (dev_ll is not None and math.isfinite(dev_ll)
                   and (self.best is None or (dev_ll, checkpoint) >= (self.best[2], self.best[0])))
        if not force and not is_best:
            return
        path = self.root / f'checkpoint-{checkpoint}'
        # The initial model and a final step already saved as a new optimum do
        # not need to be written again. Never prune until saving has succeeded.
        if checkpoint != self.latest or not path.is_dir():
            model.save_pretrained(str(path))
        self.latest = checkpoint
        if is_best:
            self.best = (checkpoint, train_ll, dev_ll)
        keep = {self.latest}
        if self.best is not None:
            keep.add(self.best[0])
        for candidate in self.root.iterdir():
            match = CHECKPOINT_DIRECTORY.fullmatch(candidate.name)
            if (match and int(match[1]) not in keep and candidate.is_dir()
                    and not candidate.is_symlink() and candidate.resolve().parent == self.root):
                shutil.rmtree(candidate)

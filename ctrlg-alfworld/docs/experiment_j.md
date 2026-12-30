# Experiment J · First-turn reproducibility

In the 9B grid (Experiment I, array 1486424), k8 and hard masking produced
identical first-turn thought text in 22 of 134 games. The thought request
precedes state and action guidance. This probe checks whether each client
sends the same request, then compares the token IDs returned by vLLM.

## Design

The [12 frozen starts](../configs/experiment_j.json) contain the task and
initial observation recorded in both Experiment I traces. Games 3, 4, 8 and
56 had matching thought text. Games 1, 2, 12, 38, 44, 71, 82 and 132 differed.
Each replay uses the normal chat template, skill document, empty trajectory
and first-turn decoder. The reference hashes and actions are only for analysis.
No simulator step, new rollout collection or HMM training is needed.

Both array tasks request one H100-47 for up to four hours. Each starts two
separate vLLM processes in sequence on its allocated GPU. Task 0 runs hard
masking then k8. Task 1 reverses the order. Slurm may place them on the same
host or run them at different times. Each process runs the 12 games in the
same order twice, using greedy decoding, seed 42 and thinking enabled.
Ctrl-G uses Experiment I's k8 checkpoint with both guidance weights at 0.5.

Each k8 process then makes a third pass with hard masking alone while the
checkpoint remains loaded. This gives 120 first turns across four launches.
Prefix caching remains enabled throughout each server's lifetime. The first
pass can already have cache hits. The third pass has a different cache history.

## Inspect the hardware before submitting

From the login node, check the GPU resources (GRES) and available and active
features in the target partition.

```bash
sinfo -N -p gpu-long -o '%N %G %f %b'
scontrol show node xgpi20
```

To inspect one allocation on a candidate node, run this short probe from
the repository root. Change `xgpi20` to check another eligible node.
It uses the shared PyTorch environment and skips loading vLLM and the model.

```bash
srun -p gpu-long -N1 -n1 -w xgpi20 --gres=gpu:h100-47:1 -t 00:05:00 \
  .venv-alfworld/bin/python ctrlg-alfworld/scripts/experiment_j.py hardware
```

`gpu.mig_profile` and `gpu.multi_processor_count` describe the CUDA device
assigned to the probe. `nvidia_smi_L` records the visible inventory, which
may include other slices or only a subset of the node. The probe matches the
CUDA UUID to the listing or reads the profile from the CUDA device name.
An unverified profile is `null`. If the shared Python lacks PyTorch, use
`nvidia-smi -L` in place of the Python command for inventory alone.

The H100 [3g.47gb and 4g.47gb profiles](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html)
have the same memory size and different compute allocations. If Slurm exposes
only `gpu:h100-47`, specifying a node with `--nodelist` or a node feature with
`--constraint` cannot select a particular slice on a mixed node. A later job
may receive a different device. Verify the actual allocation in each run.

## Submit from the repository root

Use the same cached Qwen3.5-9B model and runtime as Experiment I. The job
defaults to `results/alfworld/hmm_context_model_9b_k8_v1/checkpoint-824`.
Set `HMM_K8` only to relocate that same checkpoint. The probe verifies its
hash, the training metadata, and the skills hash.

```bash
mkdir -p logs
job=$(sbatch --parsable ctrlg-alfworld/slurm/experiment_j.sh)
job=${job%%;*}
echo "$job"
squeue -r -j "$job"
```

After both tasks finish, use Python 3.7+ on the login node. If you opened a
new shell, set `job` to the array ID printed at submission.

```bash
run="results/alfworld/experiment_j_9b_$job"
python3 ctrlg-alfworld/scripts/experiment_j.py compare --root "$run" &&
  zip -r "experiment_j_9b_${job}.zip" "$run" -x '*/server.log'
```

## Optional separate submissions for different hardware

Use this **instead of** the default array if Slurm advertises two distinct
[GPU resource types](https://slurm.schedmd.com/gres.html#MIG_Management).
For each prompt enter just the type between `gpu:` and the count in `sinfo`.
Keep the two replicas in separate submissions so each can request its own type.

```bash
mkdir -p logs
script=ctrlg-alfworld/slurm/experiment_j.sh
read -r -p "Slurm type for 3g.47gb: " type0
read -r -p "Slurm type for 4g.47gb: " type1
job0=$(sbatch --parsable --array=0 --gres="gpu:${type0:?}:1" "$script")
job1=$(sbatch --parsable --array=1 --gres="gpu:${type1:?}:1" "$script")
job0=${job0%%;*}
job1=${job1%%;*}
echo "$job0 $job1"
```

If only generic `h100-47` is available and you want to compare two nodes,
replace the two `--gres` arguments with `--nodelist=xgpi16` and
`--nodelist=xgpi20`, for example. The script already requests one
`h100-47` and excludes xgpi15, xgpi17 and xgpi18. Neither example node
has a confirmed profile.

After both submissions finish, use the two numeric job IDs to assemble a fresh
comparison directory. The warning about different array IDs is expected here.
Check any other warnings separately.

```bash
base=results/alfworld/experiment_j_9b
run="${base}_${job0:?}_${job1:?}"
mkdir "$run" &&
  cp -R "${base}_${job0}/replica_0" "${base}_${job1}/replica_1" "$run/" &&
  python3 ctrlg-alfworld/scripts/experiment_j.py compare --root "$run" &&
  zip -r "experiment_j_9b_${job0}_${job1}.zip" "$run" -x '*/server.log'
```

## Read the results

Each arm saves `runtime.json`, a server manifest, `server.log` and
`turns.jsonl`. The trace records the actual thought prompt IDs and settings,
the raw completion IDs before stop cropping, parsed thought hashes, state
and action IDs, and phase timing and cache telemetry. Treat missing cache
counts as unknown. The ZIP command leaves the verbose server logs on the cluster.
Each `runtime.json` includes the hardware probe and raw inventory. The Slurm
output and comparison print the host, GPU name, MIG profile, SM count and UUID.
The comparison also saves the assigned device details in `summary.json` under
`launches`. Look for the same UUID within each replica and verify the profiles
across replicas before interpreting hardware differences.

The comparison writes `summary.json`. Names use `replica/server/pass`.
First check that all 12 inputs match in each pair. The thought-ID column
counts exact matches only among identical inputs. Difference offsets start at
zero. Check these comparisons in order.

1. **Same server** · Compare `first` and `repeat` for the same replica and arm.
2. **Fresh servers** · Compare matching passes across replicas, then compare
   mask and k8 within each replica. Check the host, GPU UUID, and runtime.
3. **Loaded checkpoint** · Compare `k8/repeat` with `k8/mask_control` on the
   same server, then `mask_only/repeat` with `k8/mask_control` across servers.
4. **Historical agreement** · The Experiment I reference supports parsed
   thought text and prompt length comparisons only. Its original token IDs
   were not recorded.

Differences in state or action can be expected when guidance changes. A
thought difference on identical requests warrants investigation before
attributing an action difference to the HMM. This selected sample checks
repeatability and cannot estimate success rates or isolate the effects of
hardware, process restarts and cache history on its own.

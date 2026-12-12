# Moving the CORR2 LingBot-VA handoff to a cloud GPU

This launcher runs the batches in [Praneeth's handoff](corr2_handoff.md) on an x86-64 Linux NVIDIA host without Slurm. It uses the same capture, preflight, measurement and analysis programs. Each batch starts in a fresh environment. The seven frozen readers are checked against their recorded hashes.

## Set up a replacement host

Use a CUDA 12.8-compatible NVIDIA driver and headless NVIDIA EGL. Capture was budgeted at 110 GiB of host RAM on the original cluster. Measurement calls for a GPU with at least 24 GB VRAM. Choose a scratch disk with room for the CUDA environment, the 24 GB checkpoint, and the downloaded and extracted LIBERO-Plus assets at the same time. The host needs Bash, Python 3, Git, curl, tar, bzip2, flock, a C compiler, and outbound HTTPS to GitHub, PyPI, PyTorch, Hugging Face and conda-forge. On minimal Ubuntu images the launcher can extract driver-matched EGL packages from configured APT repositories into scratch. The kernel driver stays under the cloud provider's management.

```bash
git clone --branch codex/corr2-cloud https://github.com/Neural-Representation-Dynamics-Lab/wam_interp.git
cd wam_interp
# For a continuation, checkout the full commit from the previous batch's cloud_run.txt.
curl -fsSL https://astral.sh/uv/0.13.12/install.sh -o /tmp/corr2-install-uv.sh
env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh /tmp/corr2-install-uv.sh
rm /tmp/corr2-install-uv.sh
bash scripts/cluster/corr2-cloud.sh doctor
```

For offline **source** recovery, copy the Git bundle from the previous host or laptop and use `git clone -b codex/corr2-cloud /path/to/corr2-cloud.bundle wam_interp`. The dependency and model downloads still need network access. To create a complete bundle, run `git bundle create /path/to/corr2-cloud.bundle refs/heads/codex/corr2-cloud` in the source checkout.

The default output root is `~/kv_results/corr2`. Set `CORR2_RESULTS_ROOT` to a mounted persistent volume to survive instance deletion. Set `CORR2_SCRATCH_ROOT` to a separate scratch directory and `CORR2_GPU` to one numeric NVIDIA device index as needed. Keep both directories outside the checkout. Use a different volume or an off-host copy for backups.

## Check the environment

Two image-dependent libraries affect simulator replay. The x86 MuJoCo 3.3.2 wheel exposes `mj_copyData` through its C library. The simulator uses that same function when the Python binding is absent. On Ubuntu 22.04, the Plus process loads the pinned C++ and JPEG libraries before Torch and other image libraries, so the codecs can resolve their required symbols. The scripted replay and blur tests exercise both paths.

```bash
bash scripts/cluster/corr2-cloud.sh preflight id
bash scripts/cluster/corr2-cloud.sh preflight plus
bash scripts/cluster/corr2-cloud.sh preflight measure
```

The capture checks exercise a scripted policy and the real simulator, including the Plus assets and ImageMagick. The measurement checks exercise known-answer tests. Each command writes its commit, GPU, dependency versions, log and exit code to a timestamped directory. A successful preflight does not validate a real checkpoint rollout.

## Run the handoff

Use tmux if the SSH connection may drop. Start one batch per command. Inspect the first episode of `ood-1` before releasing batches 2–10. Use the handoff's gate for round-trip alignment, visible gripper projections, suite and category. Check the saved final imagined and real frames as well. A failed first gate stops the release.

```bash
bash scripts/cluster/corr2-cloud.sh capture ood-1
# After the first-episode gate passes:
for n in {2..10}; do bash scripts/cluster/corr2-cloud.sh capture "ood-$n" || break; done
bash scripts/cluster/corr2-cloud.sh capture idb-a
bash scripts/cluster/corr2-cloud.sh capture idb-b
```

The batch names select the 49 frozen variants or tasks 0–9 × inits 7 and 8 at seed 42. The capture downloads LingBot-VA at revision `0e89d1e753019988aba484e8da2dc0810e264d9f`. For measurement, assemble the episode NPZs and their JSONs from completed batches. Run the commands below in Bash after all batches have completed.

```bash
set -e
root=${CORR2_RESULTS_ROOT:-$HOME/kv_results/corr2}
for group in ood idb; do
    mkdir "$root/${group}_eps"
    for run in "$root"/"$group"-*; do
        test "$(cat "$run/exit_code")" = 0
        ln "$run"/episodes/*.npz "$run"/episodes/*.json "$root/${group}_eps/"
    done
    bash scripts/cluster/corr2-cloud.sh measure "$group" "$root/${group}_eps"
done
```

The hard links above stay on the results volume and survive a directory move. The launcher checks the complete expected episode names before loading CoTracker3 and Qwen. Outputs are stored in `an-ood/` and `an-idb/`, including `an-ood/ood_conf.json` and `an-ood/ood_sens.json`. Preserve the per-batch `episodes/` and `check/` directories for labeling and audit.

## Back up before releasing a GPU

Finish or stop writers first. On the source host, archive the complete output tree to a directory outside it. Then copy both files to a laptop or persistent storage. For example, with destination filenames that are still unused:

```bash
root=${CORR2_RESULTS_ROOT:-$HOME/kv_results/corr2}
mkdir -p "$HOME/corr2-transfer"
cd "$HOME/corr2-transfer"
tar -C "$root" -czf results.tar.gz .
sha256sum results.tar.gz > results.tar.gz.sha256
```

On the laptop, `scp -r ubuntu@OLD_HOST:~/corr2-transfer .` retrieves the archive. Upload that directory to the new host. On the new host:

```bash
set -e
cd ~/corr2-transfer
sha256sum -c results.tar.gz.sha256
root=${CORR2_RESULTS_ROOT:-$HOME/kv_results/corr2}
mkdir -p "$root"
test -z "$(ls -A "$root")"
tar -C "$root" -xzf results.tar.gz
```

A batch with `exit_code` equal to zero finished. Keep partial runs and their logs if a VM stops mid-batch. The launcher refuses to overwrite an existing batch. Reconcile completed episode IDs with the handoff before recovering a partial batch. There is no mid-episode checkpoint. A different GPU or driver can produce different numerical results; each batch records both.

The launcher removes its scratch when a process exits normally. After an abrupt stop, `bash scripts/cluster/corr2-cloud.sh clean` removes marked, unlocked scratch directories. The checkout, results and other projects live outside that cleanup scope.

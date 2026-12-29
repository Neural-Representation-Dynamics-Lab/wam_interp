#!/usr/bin/env bash
# E1/E3 experiments for the WAM paper.
#
#   bash run.sh setup     environments, model files and tests in a new folder
#   bash run.sh smoke     a short test of everything on the GPUs. Needs setup
#   bash run.sh full      experiments 1 to 4. Needs smoke
#   bash run.sh more      experiments 5 to 9, one stage at a time (see STAGES). If another run is still at work in the folder, wait for it
#   bash run.sh status    print where things stand (safe at any time, also from a second terminal)
#   bash run.sh pack      make the tables and two zips to send back (safe at any time)
#
# Options, set in front of the command:
#   GPUS="0 1 2 3"        which GPUs to use (default: all of them)
#   WORK=~/e1e3_h200      the folder everything is kept in
#   JOBS=16               how many CPU processes render at the same time
#   STAGES="bright"       for more: which stages. late (experiment 5), views (6), partchunk and parts (7), scripted and rest (8), bright (9)
#   MODELS="fastwam"      only these models (fastwam, lingbot_va, openwam)
#
# "more" is the version that ran experiment 9: without STAGES it runs that one, and its report and zips only hold that one. The
# records of every stage are in $WORK/results.
#
# Every step can be stopped and started again. Finished work is never repeated.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:-$HOME/e1e3_h200}
case "${1:-}" in full|more) GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ' | sed 's/ *$//')} ;; esac
GPUS=${GPUS:-0}
CPUS=$(nproc 2>/dev/null || echo 8)
# A container may be allowed fewer CPUs than it sees (cgroup v2, then v1).
read -r QUOTA PERIOD <<<"$(cat /sys/fs/cgroup/cpu.max 2>/dev/null ||
  cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null | tr '\n' ' ')"
if [[ "${QUOTA:-}" =~ ^[0-9]+$ && "${PERIOD:-}" =~ ^[1-9][0-9]*$ ]] && [ $(( QUOTA / PERIOD )) -lt "$CPUS" ]; then
  CPUS=$(( QUOTA / PERIOD > 1 ? QUOTA / PERIOD : 1 ))
fi
JOBS_GIVEN=${JOBS:-}
JOBS=${JOBS:-$(( CPUS / 4 < 2 ? 2 : CPUS / 4 > 24 ? 24 : CPUS / 4 ))}
case "${1:-}" in setup|smoke|full|more|status|pack) ;; *) set -- help ;; esac
[ "$1" = help ] || mkdir -p "$WORK"/{logs,done,results,tools} || exit 1
[ "$1" = help ] || WORK=$(cd "$WORK" && pwd)

# Nothing from the machine's own Python set-up may leak in, and nothing of ours leaks out of $WORK.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX MUJOCO_EGL_DEVICE_ID HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export E1E3_WORK="$WORK" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$HERE:$HERE/repo:$HERE/tests"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBERO_CONFIG_PATH="$WORK/libero_config"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 LP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$WORK/cache/hf" XDG_CACHE_HOME="$WORK/cache" UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/cache/uv}"
export UV_PYTHON_INSTALL_DIR="$WORK/tools/python" UV_LINK_MODE=hardlink HF_HUB_DOWNLOAD_TIMEOUT=60
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface DIFFSYNTH_MODEL_BASE_PATH="$WORK/weights/wan"
export MODELSCOPE_CACHE="$WORK/cache/modelscope" MPLCONFIGDIR="$WORK/cache/matplotlib"
MAIN="$WORK/env_main/bin/python" OPENWAM="$WORK/env_openwam/bin/python"
PLUS_COMMIT=4976dc30028e805ff8094b55501d532c48fec182

say() { echo "[$(date '+%F %T')] $*" | tee -a "$WORK/logs/run.log"; }
stop() { say "$1"; shift; for line in "$@"; do echo "    $line"; done; exit 1; }

# once NAME WHAT command...: run a step, keep its log, and skip it next time if it passed
once() {
  local name=$1 what=$2; shift 2
  if [ -e "$WORK/done/$name" ]; then say "ready  $what"; return 0; fi
  say "start  $what"
  local began=$SECONDS log="$WORK/logs/$name.log"
  if "$@" </dev/null >"$log" 2>&1; then
    touch "$WORK/done/$name"; say "PASS   $what ($(( SECONDS - began )) s): $(grep -v '^ *$' "$log" | tail -1 | cut -c1-150)"
  else
    say "FAIL   $what. The last lines of $log:"; tail -25 "$log" | sed 's/^/    /'
    [ -n "${GOES_ON:-}" ] && exit 1
    echo; echo "    Nothing else was started. Running the same command again continues from here."
    [ -n "${HINT:-}" ] && echo "    $HINT"
    exit 1
  fi
}

# The lock lives in /tmp: network disks do not always support locks.
lock() { exec 9>"${TMPDIR:-/tmp}/e1e3_$(id -u)_$(echo "$WORK" | cksum | cut -d' ' -f1).lock"; flock -n 9 || stop "Another run.sh is working in $WORK. 'bash run.sh status' shows where it is."; }
# The same, but if a run.sh is still at work in $WORK (part 2, for example), wait for it instead of stopping.
lock_or_wait() {
  exec 9>"${TMPDIR:-/tmp}/e1e3_$(id -u)_$(echo "$WORK" | cksum | cut -d' ' -f1).lock"
  flock -n 9 && return
  echo "[$(date '+%F %T')] Another run.sh is still working in $WORK. This one starts by itself when it has ended. Ctrl-C ends the wait."
  flock 9
}

# --- set-up steps ------------------------------------------------------------------------------------------------------
APT="git libosmesa6 libgl1 libglib2.0-0 libmagickwand-dev"
system_libraries() {
  export PATH="$PATH:/usr/sbin:/sbin"
  have() { command -v git >/dev/null && ldconfig -p | grep 'libOSMesa\.so' >/dev/null && ldconfig -p | grep 'libMagickWand' >/dev/null; }
  if ! have; then
    local sudo=""
    if [ "$(id -u)" != 0 ]; then sudo="sudo -n"; $sudo true 2>/dev/null || {
      echo "These system packages are missing and I cannot install them without root. Please run:"
      echo "sudo apt-get update && sudo apt-get install -y $APT"; return 1; }; fi
    $sudo apt-get update || echo "apt-get update had errors, trying to install anyway"
    $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $APT
    $sudo ldconfig
  fi
  have || { echo "Still missing after apt-get. Needed: $APT"; return 1; }
  echo "git, OSMesa and ImageMagick are installed"
}

network() {
  local url bad=0
  timeout 60 git ls-remote -q https://github.com/sylvestf/LIBERO-plus.git HEAD >/dev/null ||
    { echo "This machine cannot reach github.com"; bad=1; }
  for url in https://pypi.org/simple/uv/ https://huggingface.co/api/models/yuanty/fastwam; do
    if command -v curl >/dev/null; then curl -fsSL -o /dev/null --max-time 40 --retry 2 "$url"
    else python3 -c "import sys, urllib.request as u; u.urlopen(sys.argv[1], timeout=40)" "$url"; fi ||
      { echo "This machine cannot reach $url"; bad=1; }
  done
  [ $bad = 0 ] && echo "PyPI, GitHub and Hugging Face can be reached"
}

disk_space() {
  local free used need
  free=$(df -Pk "$WORK" | awk 'NR==2 {print int($4/1048576)}'); used=$(du -sk "$WORK" 2>/dev/null | awk '{print int($1/1048576)}')
  need=$(( ${DISK_GB:-130} - used )); echo "$free GB free, $used GB already used in $WORK"
  [ "$free" -ge "$need" ] || { echo "About $need GB more are needed. Set WORK=/path/on/a/larger/disk"; return 1; }
}

get_uv() {
  UV=$(command -v uv || true)
  [ -n "$UV" ] || { [ -x "$WORK/tools/uv/bin/uv" ] && UV="$WORK/tools/uv/bin/uv"; }
  if [ -z "$UV" ]; then
    python3 -m pip install -q --target "$WORK/tools/uv" uv >"$WORK/logs/uv.log" 2>&1 && UV="$WORK/tools/uv/bin/uv"
    [ -n "$UV" ] && [ -x "$UV" ] || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/tools/uv/bin" UV_NO_MODIFY_PATH=1 sh >>"$WORK/logs/uv.log" 2>&1; UV="$WORK/tools/uv/bin/uv"; }
  fi
  [ -x "$UV" ] || stop "Could not install uv. See $WORK/logs/uv.log" "Any of these fixes it: pip install uv, or https://docs.astral.sh/uv"
}

make_env() {  # make_env FOLDER REQUIREMENTS: exactly the pinned versions, no resolver
  if [ ! -x "$1/bin/python" ]; then
    rm -rf "$1"
    "$UV" venv --python 3.10 --seed "$1" ||
      UV_PYTHON_INSTALL_MIRROR=https://github.com/astral-sh/python-build-standalone/releases/download \
        "$UV" venv --python 3.10 --seed "$1" || return 1
  fi
  for attempt in 1 2 3; do
    "$UV" pip install --python "$1/bin/python" --no-deps -r "$HERE/$2" && break
    [ $attempt = 3 ] && return 1; sleep 10
  done
  "$1/bin/python" -m e1e3.check packages "$2"
}

libero_plus() {
  local dir="$WORK/LIBERO-plus" root="$WORK/LIBERO-plus/libero/libero"
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$PLUS_COMMIT" ]; then
    mkdir -p "$dir" && git -C "$dir" init -q || return 1
    git -C "$dir" remote add origin https://github.com/sylvestf/LIBERO-plus.git 2>/dev/null
    for attempt in 1 2 3; do git -C "$dir" fetch -q --depth 1 origin "$PLUS_COMMIT" && break; [ $attempt = 3 ] && return 1; sleep 10; done
    git -C "$dir" checkout -q --detach "$PLUS_COMMIT" || return 1
  fi
  mkdir -p "$LIBERO_CONFIG_PATH" "$WORK/libero_data"
  printf 'benchmark_root: %s\nbddl_files: %s\ninit_states: %s\ndatasets: %s\nassets: %s\n' \
    "$root" "$root/bddl_files" "$root/init_files" "$WORK/libero_data" "$root/assets" >"$LIBERO_CONFIG_PATH/config.yaml"
  for env in main openwam; do
    "$UV" pip install --python "$WORK/env_$env/bin/python" --no-deps --config-settings editable_mode=compat -e "$dir" || return 1
    (cd "$WORK" && "$WORK/env_$env/bin/python" -c "import libero.libero, wam_interp; print('LIBERO-Plus and wam_interp import')") || return 1
  done
  echo "LIBERO-Plus at ${PLUS_COMMIT:0:7}"
}

tests() { cd "$HERE" && CUDA_VISIBLE_DEVICES="" "$1" -m pytest -q -x -p no:cacheprovider "${@:2}"; }

wait_for_downloads() {
  [ -z "${DOWNLOAD:-}" ] || wait "$DOWNLOAD" || true
  "$MAIN" -m e1e3.download  # checks everything; fetches only what is missing
}

gpu_check() { CUDA_VISIBLE_DEVICES=${GPUS%% *} "$OPENWAM" -m e1e3.check gpu && CUDA_VISIBLE_DEVICES="${GPUS// /,}" "$MAIN" -m e1e3.check gpu; }

setup() {
  lock; cd "$WORK" || exit 1
  say "set-up in $WORK, GPUs: $GPUS, $JOBS CPU processes"
  once system "system libraries" system_libraries
  once network "network" network
  once disk "disk space" disk_space
  get_uv
  once env_main "Python environment for Fast-WAM and LingBot-VA" make_env "$WORK/env_main" requirements/main.txt
  once code "package files" "$MAIN" -m e1e3.check code
  once render "CPU renderer (one test picture)" "$MAIN" -m e1e3.check render
  once env_openwam "Python environment for OpenWAM" make_env "$WORK/env_openwam" requirements/openwam.txt
  once libero "LIBERO-Plus simulator" libero_plus
  DOWNLOAD=""
  trap '[ -n "$DOWNLOAD" ] && kill "$DOWNLOAD" 2>/dev/null' EXIT  # a stopped download continues where it was
  if [ ! -e "$WORK/done/downloads" ]; then
    say "start  downloads in the background (82 GB, log: $WORK/logs/downloads_first.log)"
    "$MAIN" -m e1e3.download </dev/null >"$WORK/logs/downloads_first.log" 2>&1 & DOWNLOAD=$!
  fi
  once tests_main "our code on tiny random models (Fast-WAM, LingBot-VA)" tests "$MAIN" tests/test_models.py tests/test_report.py
  once tests_openwam "our code on tiny random models (OpenWAM)" tests "$OPENWAM" tests/test_models.py
  once downloads "model files and scenes, every file checked" wait_for_downloads
  once gpu "GPU" gpu_check
  once tests_sim "simulator repeats the earlier E7 runs exactly" tests "$MAIN" tests/test_sim.py tests/test_episodes.py
  once tests_sim_openwam "the same in the OpenWAM environment" tests "$OPENWAM" tests/test_sim.py tests/test_episodes.py
  touch "$WORK/done/setup"
  say "SETUP: PASS. Next: bash run.sh smoke"
}

smoke() {
  [ -e "$WORK/done/setup" ] || stop "Run 'bash run.sh setup' first."
  lock; cd "$WORK" || exit 1
  say "smoke test on GPU(s) $GPUS"
  gpu_check </dev/null >"$WORK/logs/gpu.log" 2>&1 || { tail -5 "$WORK/logs/gpu.log"; stop "The GPU check failed."; }
  forget_failures
  once scenes "building and checking the clips on the CPU ($JOBS processes)" env CUDA_VISIBLE_DEVICES="" "$MAIN" -m e1e3.prepare follow smoke --jobs "$JOBS"
  "$MAIN" -m e1e3.schedule smoke --gpus $GPUS </dev/null 2>&1 | tee -a "$WORK/logs/run.log"
  echo; "$MAIN" -m e1e3.report </dev/null; local code=$?
  echo; pack quiet
  echo "Please send back: $WORK/smoke_report.txt (paste the text) and $ZIP"
  exit $code
}

# Failed units, and scenes that could not be opened, are tried again after a restart.
forget_failures() {
  find "$WORK/results" "$WORK/scenes" -name '*.failed' -delete 2>/dev/null
  { grep -rlF --include='*.json' '"error": ' "$WORK/scenes/success"
    grep -rlF --include='*.json' '"skipped": "the scene cannot be opened' "$WORK/results/success" "$WORK/results/check"
  } 2>/dev/null | tr '\n' '\0' | xargs -0 -r rm -f
  return 0
}

full() {
  [ -e "$WORK/done/setup" ] || stop "Run 'bash run.sh setup' first (with the same WORK as before)."
  lock; cd "$WORK" || exit 1
  local stamp; stamp=$(sha256sum "$HERE/SHA256SUMS" | cut -c1-8)  # the checks run again if the package changes
  once "code_$stamp" "package files" "$MAIN" -m e1e3.check code
  if [ -z "${ANYWAY:-}" ] && ! grep -q '"verdict": "SMOKE TEST: PASS' "$WORK/results/smoke_report.json" 2>/dev/null; then
    stop "The smoke test has not passed in $WORK." "Please run it first (bash run.sh smoke) and send us its report."
  fi
  "$MAIN" -c "from e1e3.stages import models, stages; models(); stages()" || exit 1  # a misspelt name in MODELS or STAGES
  local memory most; memory=$("$MAIN" -c "from e1e3.common import memory; print(int(memory()[0]))") || exit 1
  most=$(( memory / 12 < 40 ? memory / 12 : 40 ))  # a process that renders takes up to 4 GB; leave most to the GPU jobs
  JOBS=${JOBS_GIVEN:-$(( CPUS / 3 < 2 || most < 2 ? 2 : CPUS / 3 > most ? most : CPUS / 3 ))}
  say "full run on GPU(s) $GPUS, $CPUS CPUs, $memory GB of memory, $JOBS CPU processes for the clips"
  gpu_check </dev/null >"$WORK/logs/gpu.log" 2>&1 || { tail -5 "$WORK/logs/gpu.log"; stop "The GPU check failed."; }
  once disk2 "disk space for the clips" disk_more
  local HINT="Please send us this. Only if we tell you to go on without the tests: SKIP_TESTS=1 bash run.sh full"
  if [ -z "${SKIP_TESTS:-}" ]; then
    once "tests_main_$stamp" "our code on tiny random models (Fast-WAM, LingBot-VA)" tests "$MAIN" tests/test_models.py tests/test_report.py tests/test_results.py tests/test_schedule.py
    once "tests_openwam_$stamp" "our code on tiny random models (OpenWAM)" tests "$OPENWAM" tests/test_models.py
    once "tests_sim_$stamp" "simulator, episodes and edits" tests "$MAIN" tests/test_sim.py tests/test_episodes.py tests/test_full.py
    once "tests_sim_openwam_$stamp" "simulator and episodes in the OpenWAM environment" tests "$OPENWAM" tests/test_sim.py tests/test_episodes.py
  fi
  trap 'echo; say "stopped. The same command goes on from here."; exit 130' INT TERM HUP
  local round
  for round in 1 2; do
    forget_failures
    GPUS="$GPUS" JOBS="$JOBS" "$MAIN" -m e1e3.schedule full --gpus $GPUS </dev/null 2>&1 | tee -a "$WORK/logs/run.log"
    [ "${PIPESTATUS[0]}" = 130 ] && { say "stopped. The same command goes on from here."; exit 130; }
    GPUS="$GPUS" "$MAIN" -m e1e3.fullreport </dev/null >"$WORK/logs/report.log" 2>&1 && break
    [ $round = 1 ] && say "some units are missing, trying them once more"
  done
  pack; echo; cat "$WORK/full_report.txt"; echo
  echo "Please send back these three files (a Drive or Hugging Face link is fine for the last one):"
  echo "  $WORK/full_report.txt"; echo "  $WORK/e1e3_results.zip"; echo "  $WORK/e1e3_paths.zip"
}

forget_failures_more() {
  find "$WORK"/results/{late,views,partchunk,parts,scripted,rest,bright} "$WORK/scenes/views" -name '*.failed' -delete 2>/dev/null
  { grep -rlF --include='*.json' '"error": ' "$WORK/scenes/views"
    grep -rlF --include='*.json' '"skipped": "the scene cannot be used' "$WORK"/results/{views,scripted,rest,bright} "$WORK/results/check3"
  } 2>/dev/null | tr '\n' '\0' | xargs -0 -r rm -f
  return 0
}

# This may start hours after it was typed, with nobody watching. So a GPU that something else is using is left out, and the
# run goes on with the others.
leave_out_busy_gpus() {
  command -v nvidia-smi >/dev/null || return 0
  local try=0 gpu used total free busy told=""
  while :; do
    free="" busy="" try=$(( try + 1 ))
    for gpu in $GPUS; do
      read -r used total <<<"$(nvidia-smi -i "$gpu" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ',')"
      if [[ "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]] && [ "$used" -gt $(( total * 15 / 100 )) ]; then busy="$busy $gpu"; else free="$free $gpu"; fi
    done
    [ -z "$busy" ] && return 0
    [ $try -ge 10 ] && [ -n "$free" ] && break  # a run that has just ended may need some seconds to give its memory back
    if [ $try -ge 10 ] && [ -z "$told" ]; then told=yes; say "something else is using every GPU ($GPUS ). This one starts by itself when one is free"; fi
    if [ $try -ge 10 ]; then sleep "${GPU_WAIT_LONG:-60}"; else sleep "${GPU_WAIT:-6}"; fi
  done
  GPUS="${free# }"
  say "something else is using GPU(s)$busy. Going on with GPU(s) $GPUS. To use the others later, stop this with Ctrl-C and start it again"
}

more() {
  [ -e "$WORK/done/setup" ] || stop "There is no finished set-up in $WORK." "Please use the WORK folder of the earlier parts."
  lock_or_wait; cd "$WORK" || exit 1
  leave_out_busy_gpus
  local stamp; stamp=$(sha256sum "$HERE/SHA256SUMS" | cut -c1-8)  # the checks run again if the package changes
  once "code_$stamp" "package files" "$MAIN" -m e1e3.check code
  "$MAIN" -c "from e1e3 import more, stages; stages.models(); more.stages()" || exit 1  # a misspelt name in MODELS or STAGES
  local memory most; memory=$("$MAIN" -c "from e1e3.common import memory; print(int(memory()[0]))") || exit 1
  most=$(( memory / 12 < 40 ? memory / 12 : 40 ))
  JOBS=${JOBS_GIVEN:-$(( CPUS / 3 < 2 || most < 2 ? 2 : CPUS / 3 > most ? most : CPUS / 3 ))}
  say "$STAGES on GPU(s) $GPUS, $CPUS CPUs, $memory GB of memory, $JOBS CPU processes for the scenes"
  gpu_check </dev/null >"$WORK/logs/gpu.log" 2>&1 || { tail -5 "$WORK/logs/gpu.log"; stop "The GPU check failed."; }
  CLIPS_GB=${CLIPS_GB:-10} once disk3 "disk space" disk_more
  if [ -z "${SKIP_TESTS:-}" ]; then
    local pids=() pid good=yes GOES_ON=yes  # side by side: they only use the CPU
    once "tests7_$stamp" "our new code on the simulator and a tiny random Fast-WAM" tests "$MAIN" tests/test_bright.py 9>&- & pids+=($!)
    trap 'for pid in "${pids[@]}"; do pkill -P "$pid"; kill "$pid"; done 2>/dev/null; echo; say "stopped. The same command goes on from here."; exit 130' INT TERM HUP
    for pid in "${pids[@]}"; do wait "$pid" || good=no; done
    # A test does not hold the GPUs up: every model is checked on its real weights before its episodes start.
    [ $good = yes ] || say "a test failed (see above). Please send us this. The run goes on: the check on the real models decides"
  fi
  trap 'echo; say "stopped. The same command goes on from here."; exit 130' INT TERM HUP
  local round
  for round in 1 2; do
    forget_failures_more
    GPUS="$GPUS" JOBS="$JOBS" "$MAIN" -m e1e3.schedule more --gpus $GPUS </dev/null 2>&1 | tee -a "$WORK/logs/run.log"
    [ "${PIPESTATUS[0]}" = 130 ] && { say "stopped. The same command goes on from here."; exit 130; }
    GPUS="$GPUS" "$MAIN" -m e1e3.more </dev/null >"$WORK/logs/part7_report.log" 2>&1 && break
    [ $round = 1 ] && say "some units are missing, trying them once more"
  done
  pack_more; echo; cat "$WORK/part7_report.txt"; echo
  echo "Please send back these three files (a Drive link is fine for the last one):"
  echo "  $WORK/part7_report.txt"; echo "  $WORK/e1e3_part7_results.zip"; echo "  $WORK/e1e3_part7_paths.zip"
}

pack_more() {
  { nvidia-smi; lscpu; free -g; df -h "$WORK"; } >"$WORK/logs/machine.log" 2>&1
  GPUS="$GPUS" "$MAIN" -m e1e3.more </dev/null >"$WORK/logs/part7_report.log" 2>&1  # writes part7_report.txt
  "$MAIN" -m e1e3.pack more </dev/null || stop "Packing failed."
}

disk_more() {
  local free; free=$(df -Pk "$WORK" | awk 'NR==2 {print int($4/1048576)}')
  echo "$free GB free in $WORK"; [ "$free" -ge "${CLIPS_GB:-40}" ] || { echo "About ${CLIPS_GB:-40} GB are needed for the clips and results"; return 1; }
}

status() {
  [ -x "$MAIN" ] || stop "Set-up has not built its environment yet. Last steps:" "$(tail -3 "$WORK/logs/run.log" 2>/dev/null)"
  echo "--- last steps"; tail -8 "$WORK/logs/run.log" 2>/dev/null
  echo "--- logs written in the last 10 minutes"
  find "$WORK/logs" -name '*.log' ! -name run.log -mmin -10 | sort | while read -r log; do echo "$(basename "$log"): $(grep -v '^ *$' "$log" | grep -v -i 'task orders\|gymnasium\|robosuite' | tail -1 | cut -c1-160)"; done
  command -v nvidia-smi >/dev/null && { echo "--- GPUs"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader; }
  echo "--- load $(cut -d' ' -f1-3 /proc/loadavg) on $CPUS CPUs, $("$MAIN" -c "from e1e3.common import memory; m = memory(); print(f'{m[1]:.0f} of {m[0]:.0f}')") GB of memory free, $(df -Ph "$WORK" | awk 'NR==2 {print $4}') disk free"
  if [ ! -e "$WORK/done/setup" ]; then echo "--- set-up is not finished"
  elif [ -d "$WORK/scenes/views" ] || [ -d "$WORK/results/late" ]; then echo "--- report"; GPUS="$GPUS" "$MAIN" -m e1e3.more </dev/null
  elif [ -e "$WORK/results/full_jobs.json" ] || [ -d "$WORK/scenes/calibration" ]; then echo "--- report"; "$MAIN" -m e1e3.fullreport </dev/null
  else echo "--- report"; "$MAIN" -m e1e3.report </dev/null; fi
  return 0
}

pack() {
  { nvidia-smi; lscpu; free -g; df -h "$WORK"; } >"$WORK/logs/machine.log" 2>&1
  if [ -d "$WORK/results/cells" ] || [ -d "$WORK/results/competence" ]; then  # the full run has begun
    "$MAIN" -m e1e3.fullreport </dev/null >"$WORK/logs/report.log" 2>&1  # writes full_report.txt
    if "$MAIN" -m e1e3.results </dev/null >"$WORK/logs/tables.txt" 2>"$WORK/logs/tables.log"; then
      { echo; cat "$WORK/logs/tables.txt"; } >>"$WORK/full_report.txt"
    else say "the tables could not be made here (see $WORK/logs/tables.log). They can be made later from the zip"; fi
  fi
  "$MAIN" -m e1e3.pack </dev/null || stop "Packing failed."
  ZIP="$WORK/e1e3_results.zip"
}

later() { [ -n "${STAGES:-}" ] || MODELS=${MODELS:-fastwam}; export STAGES=${STAGES:-bright} MODELS=${MODELS:-}; }
case "${1:-}" in
  setup) setup ;;
  smoke) smoke ;;
  full) full ;;
  more) later; more ;;
  status) if [ -d "$WORK/scenes/views" ] || [ -d "$WORK/results/late" ]; then later; fi; status ;;
  pack) if [ -d "$WORK/scenes/views" ] || [ -d "$WORK/results/late" ]; then
          later; pack_more; echo "Please send back the files listed above and $WORK/part7_report.txt"
        else pack; echo "Please send back the files listed above and $WORK/full_report.txt"; fi ;;
  *) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "${BASH_SOURCE[0]}"; exit 2 ;;
esac

set -eu
umask 077
base=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$base"
mkdir -p .private/{tmp,cache}
export TMPDIR="$base/.private/tmp" XDG_CACHE_HOME="$base/.private/cache" HF_HOME="$base/.private/cache/hf"
export TORCHINDUCTOR_CACHE_DIR="$base/.private/cache/torch" TRITON_CACHE_DIR="$base/.private/cache/triton" CUDA_CACHE_PATH="$base/.private/cache/cuda"
export PYTHONPATH="$base/inference:$base/loop_v6:$base/oof_v5:$base/select_v4:$base/contrast_v3:$base/submission_v1:$base/rerank_v1:$base/finetune_v1:$base"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=2
export USE_TORCH=1 USE_TF=0 USE_FLAX=0 CUDA_MODULE_LOADING=LAZY CUBLAS_WORKSPACE_CONFIG=:4096:8

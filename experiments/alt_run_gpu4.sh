#!/usr/bin/env bash
# Alt queue 4 (after alt_run_gpu3.sh): detected-tracklet crop embeddings for the new Re-ID models (needed to tune the
# clustering threshold on S02 and to run the S05 pipeline/e2e evaluations), then the CPU evaluations.
set -u
cd "$(dirname "$0")"
STEPS=logs/alt/steps.log
step() {
  local name=$1; shift
  echo "$(date +%F_%T) START $name | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
  "$@"
  local rc=$?
  echo "$(date +%F_%T) END   $name rc=$rc | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
}
until [ -f logs/alt/gpu3.done ]; do sleep 15; done
M="ft_clipreid_s134 ft_siglip2b_s134 siglip2_b"
step emb_pred_new ./run_safe.sh 10G logs/alt/emb_pred_new.log .venv/bin/python exp4b_embed.py --crops cache/crops_pred --scen S02 S05 --models $M
E=.env312/bin/python
for m in $M; do
  step "exp5c_$m" ./run_safe.sh 8G "logs/alt/exp5c_$m.log" $E exp5c_mtmc_cluster.py --val S02 --test S05 --model "$m"
done
step exp5b_new ./run_safe.sh 8G logs/alt/exp5b_new.log $E exp5b_pipeline_eval.py --val S02 --test S05 --models clipreid_pt_c05 siglip2_reid $M
step exp4c_ft_sig ./run_safe.sh 8G logs/alt/eval_ft_siglip2b.log $E exp4c_eval_reid.py --models ft_siglip2b_s134 --tag ft_siglip2b
step alt5_all ./run_safe.sh 8G logs/alt/alt5_eval_all.log $E alt5_e2e_gallery.py eval --models clipreid_pt_c05 ft_clipreid_s134 siglip2_b ft_siglip2b_s134 siglip2_reid
touch logs/alt/gpu4.done

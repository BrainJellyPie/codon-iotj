#!/usr/bin/env bash
# Runs all steps in the order of the README.   usage: bash run_all.sh [STEP ...]      without a STEP: all steps
set -e; cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PYTHON:-python}; ALL="har motor kws cifar"; SMALL="har motor"
seeds() { case $1 in har|motor) echo 0 1 2 3 4;; *) echo 0 1 2;; esac; }      # seeds of the main comparison
some() { case $1 in har|motor) echo 0 1 2;; *) echo 0;; esac; }              # seeds of the additional comparisons

data() { $PY core/prep_data.py; $PY core/prep_memory.py; }
lists() { for a in "0.025 1" "0.05 1" "0.08 1" "0.12 0" "0.16 0" "0.2 0"; do $PY core/design_list.py $a; done; $PY core/selftest.py; }
base() { for t in $ALL; do $PY core/train_base.py $t $(seeds $t); done; }
select_settings() {
  for t in $SMALL; do $PY core/select_p.py $t post tune; done; for t in kws cifar; do $PY core/select_p.py $t post; done; $PY core/merge_sel.py
  for t in $ALL; do $PY core/select_hi.py $t; done; $PY core/merge_sel.py; }
main() {
  for t in $ALL; do for s in $(seeds $t); do $PY core/run_main.py $t $s; done; done; $PY core/run_keep.py
  for t in $ALL; do for s in $(seeds $t); do $PY evaluation/run_codewords.py $t $s; $PY evaluation/run_binary.py main $t $s; $PY evaluation/interleaved.py $t $s main golay hamming two twofixed cosq triple rquant; done; done; }
design_rates() { for t in $SMALL; do $PY evaluation/select_design.py $t; $PY evaluation/design_beyond.py $t; done; }
chips() {
  for t in $SMALL; do $PY evaluation/run_chips.py $t; $PY evaluation/run_binary.py chips $t 0; for s in 0 1 2; do $PY evaluation/run_faults.py $t $s; $PY evaluation/run_binary.py faults $t $s; done; done; }
estimation() {
  $PY evaluation/codeword_list.py; $PY evaluation/estimation.py; $PY evaluation/test_bytes.py; $PY evaluation/voltage.py; $PY evaluation/image_classes.py
  for t in $ALL; do for s in $(seeds $t); do $PY evaluation/run_rates.py $t $s; done; done; for t in $SMALL; do for s in 0 1 2; do $PY evaluation/run_parts.py $t $s; done; done
  for t in $ALL; do for s in $(some $t); do $PY evaluation/run_adaptive_cosq.py $t $s; $PY evaluation/run_eight_parts.py $t $s two golay vote cosq; done; done; }
low() {
  for t in $SMALL; do $PY evaluation/run_low.py $t 0 select; done
  for a in "har 0" "har 1" "har 2" "motor 0" "motor 1" "motor 2" "kws 0" "cifar 0"; do $PY evaluation/run_low.py $a two bch golay ldpc rquant triple hamming cosq vote; $PY evaluation/interleaved.py $a low golay hamming two triple cosq rquant; done
  for a in "kws 1" "kws 2"; do $PY evaluation/run_low.py $a two bch golay ldpc hamming cosq vote; $PY evaluation/interleaved.py $a low golay hamming two cosq; done; }
protected() {
  for t in $ALL; do for s in $(some $t); do $PY evaluation/run_protected.py $t $s; $PY core/run_reliable_cosq.py $t $s; done; done; for n in two bch rel relinf; do $PY evaluation/run_resnet20.py $n; done; }
other() { for t in $ALL; do $PY evaluation/larger_test.py $t; $PY evaluation/run_binary_true.py $t 0; done; for t in kws cifar; do $PY evaluation/run_binary.py full $t 0; done; $PY evaluation/share_of_ones.py; }
cost() { $PY cost/count.py; $PY cost/count_bch45.py; $PY cost/gather.py; }
summary() { $PY evaluation/summary.py; $PY figures/collect.py; $PY figures/make_figures.py; }

for step in ${@:-data lists base select_settings main design_rates chips estimation low protected other cost summary}; do echo "== $step"; $step; done

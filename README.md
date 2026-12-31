# Storing Neural Network Weights in Low-Voltage IoT Memory With Codewords That Reveal the Damage

Code for the experiments, tables, and figures of the article. The memories are simulated on the basis of public measurements.

## Folders

| Path | Content |
|---|---|
| `core/` | Codeword list, reading with estimated flip rates, compared formats, simulated memories, networks, training, preparation of the data |
| `evaluation/` | One script for each group of experiments, and the summary of all tables |
| `cost/` | Reading functions in C and the count of their instructions in an Armv7E-M simulator |
| `figures/` | Collection of the plotted values, drawing of the figures, and the font Inter with its license |
| `config/selected.json` | Design rates and training ranges of the compared formats, chosen on validation data |
| `run_all.sh` | All commands in the required order |

The folders `data/`, `tables/`, `cache/`, and `out/` are created by the scripts.

## Environment

Python 3.13 on Linux with the packages in `requirements.txt`:

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`unicorn`, `ziglang`, and `pyelftools` are needed only for `cost/`, and `pyarrow` and `pillow` only for the image data. About 15 GB of free disk space and 16 GB of memory are sufficient, and a GPU is not required.

## Input data

The data are not included. Create `data/` and `cache/` in this folder and store the following files under the given names. The archives are used as downloaded and are not unpacked.

| File | Source and content |
|---|---|
| `data/har.zip` | UCI Human Activity Recognition Using Smartphones, https://doi.org/10.24432/C54S4K (contains `UCI HAR Dataset.zip`) |
| `data/sdd.zip` | UCI Dataset for Sensorless Drive Diagnosis, https://doi.org/10.24432/C5VP5F (contains `Sensorless_drive_diagnosis.txt` with 48 features and the class in each row) |
| `data/speech.tar.gz` | Speech Commands, version 0.02, https://arxiv.org/abs/1804.03209 (archive: https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) |
| `data/cifar_train.parquet`, `data/cifar_test.parquet` | CIFAR-10, https://huggingface.co/datasets/uoft-cs/cifar10 (`plain_text/train-00000-of-00001.parquet` and `plain_text/test-00000-of-00001.parquet` with the columns `img` and `label`) |
| `data/cifar100_train.parquet`, `data/cifar100_test.parquet` | CIFAR-100, https://huggingface.co/datasets/uoft-cs/cifar100 (`cifar100/train-00000-of-00001.parquet` and `cifar100/test-00000-of-00001.parquet` with the columns `img` and `fine_label`) |
| `data/crps.csv` | Power-up values of the static memory of microcontrollers, https://doi.org/10.5281/zenodo.7529513 (`crps.csv`) |
| `data/fpga-brams-undervoltig-study/` | Clone of https://github.com/behzadsalami/fpga-brams-undervoltig-study |
| `data/pytorch-cifar-models/` | Clone of https://github.com/chenyaofo/pytorch-cifar-models |
| `cache/cifar100_resnet20-23dac2f1.pt` | Trained ResNet-20 for CIFAR-100, https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar100_resnet20-23dac2f1.pt |

The step `data` converts these files into the following inputs. In addition, `evaluation/voltage.py` and `figures/collect.py` read the clone with the failures of the memory blocks, and `evaluation/run_resnet20.py` reads the clone with the networks.

| File | Content |
|---|---|
| `data/har.npz` | `X`, `Xt`: windows (examples x 9 channels x 128 samples); `y`, `yt`: classes from 0 to 5; `s`: subject of each training window |
| `data/motor.npz` | `X`, `Xt`: examples x 48 features; `y`, `yt`: classes from 0 to 10 |
| `data/kws.npz` | `X`, `Xv`, `Xt`: recordings (examples x 49 frames x 10 coefficients); `y`, `yv`, `yt`: ten words, other words (10), and silence (11) |
| `data/cifar.npz`, `data/cifar100*.npz` | `X`, `Xt`: images (examples x 32 x 32 x 3) with values from 0 to 255; `y`, `yt`: classes |
| `data/sram_pref.npz` | `cnt`: number of ones in nine power-up readings (84 chips x bytes x 8 bits) |
| `data/fpga_profile.npz` | `block`, `lane`: relative vulnerability of the memory blocks and of the bit positions |

If the two repositories are stored elsewhere, set the variables `FPGA_STUDY` and `CIFAR_MODELS` to their folders. The data, the networks, and the repositories remain under the terms of their providers.

## Run

```
bash run_all.sh                 # all steps
bash run_all.sh cost summary    # single steps
```

The steps have to be run in this order:

| Step | Scripts | Results |
|---|---|---|
| `data` | `core/prep_data.py`, `core/prep_memory.py` | `data/*.npz` |
| `lists` | `core/design_list.py RATE SEED`, `core/selftest.py` | `tables/normal_RATE.npz` |
| `base` | `core/train_base.py TASK SEED ...` | `cache/base_*.pt` |
| `select_settings` | `core/select_p.py`, `core/select_hi.py`, `core/merge_sel.py` | `config/selected.json`, `cache/tuned_*_0_*.pt` |
| `main` | `core/run_main.py`, `core/run_keep.py`, `evaluation/run_codewords.py`, `evaluation/run_binary.py main`, `evaluation/interleaved.py` | `cache/tuned_*.pt`, `cache/one_*.pt`, `cache/bin_*.pt`, `out/*.json` |
| `design_rates` | `evaluation/select_design.py`, `evaluation/design_beyond.py` | `out/select_design_*.json`, `out/design_beyond_*.json` |
| `chips` | `evaluation/run_chips.py`, `evaluation/run_faults.py`, `evaluation/run_binary.py chips` and `faults` | `out/*chips_*.json`, `out/*faults_*.json` |
| `estimation` | `evaluation/codeword_list.py`, `estimation.py`, `test_bytes.py`, `voltage.py`, `image_classes.py`, `run_rates.py`, `run_parts.py`, `run_adaptive_cosq.py`, `run_eight_parts.py` | `out/*.json`, `out/codeword_list.npz` |
| `low` | `evaluation/run_low.py`, `evaluation/interleaved.py` | `cache/low_*.pt`, `out/*low_*.json` |
| `protected` | `evaluation/run_protected.py`, `core/run_reliable_cosq.py`, `evaluation/run_resnet20.py` | `out/protected_*.json`, `out/reliable_cosq_*.json`, `out/resnet20_*.json` |
| `other` | `evaluation/larger_test.py`, `run_binary_true.py`, `run_binary.py full`, `share_of_ones.py` | `out/*.json` |
| `cost` | `cost/count.py`, `cost/count_bch45.py`, `cost/gather.py` | `out/cost_*.json` |
| `summary` | `evaluation/summary.py`, `figures/collect.py`, `figures/make_figures.py` | `out/tables/`, `out/figures/` |

Each script prints its progress and starts with a line that describes its use. Most scripts take a task (`har`, `motor`, `kws`, `cifar`) and a seed, so that the runs can be distributed across processes. All steps together take more than a day. The chosen settings are included in `config/selected.json`. Hence, `select_settings` can be omitted, and `core/run_main.py` then trains the missing networks. The random numbers are fixed by the seeds, but the training can differ slightly between processors and library versions.

## Conditions of the experiments

These conditions are fixed in the scripts and do not have to be set.

| | Activity | Motor | Speech | Image |
|---|---|---|---|---|
| Training examples | 5867 | 35,000 | 41,455 | 46,000 |
| Validation examples | 1485 | 5000 | 4992 | 4000 |
| Division | official subjects, validation: last four subjects of the training part | random order (seed 0) | official validation and test lists | official test images, validation: last 4000 training images |
| Test examples used | 2947 (all) | 6000 | 1500 | 1000 |
| Seeds of the main comparison | 0 to 4 | 0 to 4 | 0 to 2 | 0 to 2 |
| Devices for each seed, memory, and error rate | 5 | 5 | 3 | 3 |

- **Data:** The features of the activity and motor tasks are normalized with the training and validation examples, those of the speech task with the training examples. One in seven recordings of the other words is used, selected by a hash of the file name. The test recordings and images are the first ones of a fixed random order (seed 1). The images are taken from the first 5000 test images.
- **Bit error rates:** 1, 2, 5, 8, 12, 16, and 20 % in the main comparison, and 1, 2, 3, and 5 % for the formats that are prepared for up to 5 % (`low`).
- **Selection of settings:** The accuracy is averaged across 24 virtual devices (`select_p.py`, `select_hi.py`, `select_design.py`, `design_beyond.py`, `run_low.py`; seed 0) and the first 1500 validation examples in the stored order, which are all 1485 for activity. The stored speech examples are sorted by word. Hence, their first 1500 contain the classes down, go, left, and other words. For the choice between the original and the fine-tuned network (`run_keep.py`), speech and image use the first 1000 validation examples and 12 virtual devices.
- **Averages:** Accuracies are averaged across the devices, seeds, memories, and error rates of a task, and then across the four tasks with equal weights. Standard deviations refer to the seeds.
- **Additional comparisons:** They use seeds 0 to 2 for activity and motor and seed 0 for speech and image. In the step `low`, speech uses seeds 0 to 2 except for RandBET and MSET. The larger network uses one seed, two devices, and 1000 test images.
- **Single chips:** 84 chips, 2400 test examples, error rates of 12 and 20 %, seed 0.
- **Failed columns and rows, parts of the method (`run_faults.py`, `run_parts.py`):** 2947 test examples in both tasks. The compared formats use their fine-tuned networks for all seeds of the failed columns and rows. The variant without fine-tuning uses the codeword list for 5 %, all others the list for 12 %.
- **Protected memory (`run_protected.py`, `run_reliable_cosq.py`) and binary weights with true flip rates (`run_binary_true.py`):** Two devices instead of three for speech and image.

## Results

| Output | Content |
|---|---|
| `out/tables/table_II_*.csv`, `table_III_*.csv` | Tables II and III of the article |
| `out/tables/table_S01_*.csv` to `table_S25_*.csv` | Tables S-I to S-XXV of the supplement (S-V, S-VI, and S-VIII contain descriptions and are not computed) |
| `out/tables/other_numbers.txt` | Further numbers of the text |
| `out/figures/fig1_*.pdf` to `fig8_*.pdf` | Figs. 1 to 8 of the article |

## Names in the code

| Code | Article |
|---|---|
| `har`, `motor`, `kws`, `cifar` | Activity, motor, speech, and image task |
| `even`, `leaky`, `lanes`, `mcu`, `banks` | Even, leaky, weak-bit, chip, and block memory |
| `fleet` | Virtual devices of the fine-tuning |
| `rquant`, `triple`, `hamming`, `golay`, `ldpc`, `bch`, `cosq` | RandBET, MSET, Hamming (8,4), Golay (24,12), LDPC (2048), BCH (127,50), COSQ |
| `strong`, `vote` | BCH (255,37) and majority vote with binary weights |
| `two`, `twofixed` | Two-byte codewords with adaptive reading and with fixed reading |
| `twoi` | Two-byte codewords with interleaved cells (`two`: bytes in place) |
| `lane` | Bit position in a byte |
| `cache/one_*`, `cache/bin_*` | Networks fine-tuned for the two-byte codewords and for binary weights |

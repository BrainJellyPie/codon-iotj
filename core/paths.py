"""Folders of the project. All paths are relative to the root folder that contains the README."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, TABLES, CACHE, OUT, CONFIG = [os.path.join(ROOT, d) for d in ('data', 'tables', 'cache', 'out', 'config')]      # inputs, codeword lists, trained networks, results, chosen settings
FPGA = os.environ.get('FPGA_STUDY', os.path.join(DATA, 'fpga-brams-undervoltig-study'))                               # clone of the repository with the failure maps
MODELS = os.environ.get('CIFAR_MODELS', os.path.join(DATA, 'pytorch-cifar-models'))                                    # clone of the repository with the trained CIFAR-100 networks
for d in (DATA, TABLES, CACHE, OUT): os.makedirs(d, exist_ok=True)

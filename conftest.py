"""Make the ``sne_tsne`` package importable when running ``pytest`` from root."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

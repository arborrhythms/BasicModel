"""Execute the education notebook with the current Python environment."""
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient


def main(args):
    root = Path(__file__).resolve().parents[1]
    directory = root/'output/education'
    directory.mkdir(parents=True,exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='education-',dir=directory))
    path = output/'BasicModel.ipynb'
    os.environ.update(BASICMODEL_ROOT=str(root), BASICMODEL_RUN_DIR=str(output),
                      BASICMODEL_TRAIN_ARGS=json.dumps(args))
    notebook = nbformat.read(root/'BasicModel.ipynb',as_version=4)
    print(f'Notebook and training log: {output}',flush=True)
    try:
        NotebookClient(notebook,timeout=None,kernel_name='python3',
                       resources={'metadata':{'path':str(root)}}).execute()
    finally:
        nbformat.write(notebook,path)


if __name__ == '__main__':
    main(sys.argv[1:])

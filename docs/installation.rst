Installation
============

Requirements
------------

* **Python 3.11–3.13**, with anndata 0.11 or later (0.13 included) and pandas
  1.5 or later (3.0 included, whose string metadata is stored on disk in the
  nullable-string encoding)
* A working C compiler for Numba JIT (usually ships with your OS)
* Memory: the streaming steps hold a chunk of cells or genes, sized from
  ``memory_limit_gb`` where the function takes it, rather than the whole
  matrix. Some terms still grow with the screen (per-perturbation results
  or accumulators, the control cells of a cell-level NB-GLM with covariates,
  about 50 GB for 535,000 controls); :ref:`memory-model` lists each
  function's peak.

Install from PyPI
-----------------

.. code-block:: bash

   pip install crispyx

Install from source (development)
----------------------------------

Clone the repository and install in editable mode:

.. code-block:: bash

   git clone https://github.com/jinhongdu-lab/crispyx.git
   cd crispyx
   pip install -e .

Optional extras
---------------

crispyx offers optional dependency groups for different use cases:

.. code-block:: bash

   # Testing dependencies (pytest, statsmodels, pydeseq2)
   pip install -e ".[test]"

   # Benchmarking dependencies (pertpy, pyyaml)
   pip install -e ".[benchmark]"

   # Documentation dependencies (sphinx, nbsphinx, etc.)
   pip install -e ".[docs]"

   # Install everything
   pip install -e ".[test,benchmark,docs]"

Conda environment
-----------------

A ``env.yml`` file is provided for setting up a full Conda environment
including R packages for edgeR benchmarking:

.. code-block:: bash

   conda env create -f env.yml
   conda activate pert
   pip install -e .

This installs R 4.1.1 with Bioconductor edgeR and rpy2 for cross-language
benchmarking.

Verifying the installation
--------------------------

.. code-block:: python

   import crispyx as cx
   print(cx.__version__)

   # Quick check: open a dataset without loading into memory
   adata = cx.read_h5ad_ondisk("data/demo_benchmark.h5ad")
   print(adata)

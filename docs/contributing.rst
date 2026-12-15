Contributing
============

Contributions are welcome! This page covers how to set up a development
environment and submit changes.

Development setup
-----------------

1. Fork and clone the repository:

   .. code-block:: bash

      git clone https://github.com/<your-user>/crispyx.git
      cd crispyx

2. Create a virtual environment and install in editable mode with test
   dependencies:

   .. code-block:: bash

      python -m venv .venv
      source .venv/bin/activate
      pip install -e ".[test,docs]"

3. Verify the test suite passes:

   .. code-block:: bash

      pytest

Running tests
-------------

The tests mirror the subpackages: ``tests/core``, ``tests/io``,
``tests/preprocessing``, ``tests/de``, ``tests/effects`` and
``tests/singlecell``, with the checks that span the package (layering,
docstrings, documented examples, memory budgets) at the top of ``tests/``.

.. code-block:: bash

   # Run the full suite
   pytest

   # Run one subpackage's tests, or one file
   pytest tests/de
   pytest tests/test_workflow.py

   # Leave out the memory-budget tests, which take about a minute
   pytest -m "not slow"

Building documentation
----------------------

.. code-block:: bash

   # Install doc dependencies
   pip install -e ".[docs]"

   # Build HTML docs; CI and Read the Docs fail on any warning
   sphinx-build -W --keep-going -b html docs docs/_build/html

   # Open in browser
   open docs/_build/html/index.html    # macOS
   xdg-open docs/_build/html/index.html  # Linux

Code style
----------

* ``ruff check src tests`` passes (CI runs it; the rules are in
  ``pyproject.toml``).
* Every public function and class has a NumPy-style docstring that documents
  each parameter and what it returns; ``tests/test_docstrings.py`` checks
  this and runs the examples.
* Type annotations are encouraged for function signatures.

Adding a streaming function
---------------------------

A function that reads an ``.h5ad`` a block at a time and writes a result
takes the same steps as the existing ones, and a test fails for most of them
until the step is done. ``residual_effects`` (``crispyx/effects/residual.py``)
is a compact example of all of them.

1. **Place it by concern.** Put it in the subpackage that matches what it
   does, beside the kernels it uses. A module imports only from its own
   layer or those below it: ``_core``, then ``io``, then ``de``, then
   ``preprocessing``, ``effects`` and ``singlecell``, then ``plotting``
   (``tests/test_layering.py``).
2. **Take a file or an AnnData.** Decorate it with ``@accepts_in_memory``
   (``crispyx.io.backed``): an in-memory AnnData is written to a scratch file
   that the function streams and that is removed when it returns. Name the
   output with ``resolve_output_path``.
3. **Reuse a finished result.** List the arguments that change how the call
   runs but not what it writes in the module's ``_OPERATIONAL_ARGS``.
   ``call_fingerprint(path, locals(), _OPERATIONAL_ARGS)`` identifies the
   call by the rest and by its input file, and ``reusable(output_path, kind,
   fingerprint, verbose)`` says whether an existing output was made by the
   same call. A DE test gets both from ``crispyx.de.driver._start``.
4. **Stamp the output.** Write ``stamp(kind, fingerprint)`` to
   ``uns["crispyx"]``. A new kind of output gets an entry in ``SCHEMAS``
   (``crispyx._core.checkpoint``). When a release changes what a kind stores,
   its layout or its values, set the kind's entry to that release, so files
   from before are recomputed instead of read.
5. **Size the work from the budget.** Create ``Budget(memory_limit_gb,
   name)`` (``crispyx._core.budget``), ``take`` what the call holds
   throughout, size each block with ``share`` and print the ledger with
   ``report(verbose)``. Add a case to ``tests/test_memory_contract.py``,
   which runs the function on a 200 MB budget and fails if its memory grows
   by more.
6. **Write the output whole.** Write it through ``_replace_on_success``
   (``crispyx.io.convert``), so a killed run leaves the previous file, never a
   half-written one. A run long enough to be worth resuming fills a
   ``ResumableRun`` (``crispyx._core.checkpoint``) and calls its ``save``
   after each block.
7. **Take scratch files from the one helper.** Any temporary file or folder
   comes from ``crispyx.io.files.scratch``, which places it, names it so a
   later run removes it after a kill, and removes it on exit
   (``tests/io/test_temp_file_cleanup.py`` fails on any other ``tempfile``
   call).
8. **Warn before filling the disk.** Call ``warn_if_disk_space_low`` with
   the bytes the run needs beside its output, and add the function's resolver
   to ``_RESOLVERS`` (``crispyx._namespaces``) so ``estimate_disk_usage``
   answers before the call (``tests/test_preflight_dispatch.py`` fails until
   it has one).
9. **Print through the message helpers.** ``vprint(verbose, name,
   message)`` prints at a verbosity level, and a path is shown with
   ``shown_path``: as the caller gave it, never naming a host or the
   temporary directory, since notebooks commit what crispyx prints.
10. **Expose it.** Add it to its namespace (``pp``, ``pb``, ``tl`` or
    ``pl``) in ``crispyx._namespaces``, where the entry is the function
    itself, and to ``docs/api.rst``. A DE test is an entry of ``METHODS``
    (``crispyx.de.methods``) under the names
    ``rank_genes_groups(method=...)`` accepts.
11. **Document it.** A docstring as under `Code style`_, a line in
    ``docs/changelog.rst``, and a row in a basic tutorial's table of its
    area's functions (``tests/test_tutorial_coverage.py``).
12. **Test the rest.** Its result against a reference (Scanpy, statsmodels
    or PyDESeq2 where one exists), a second call that reuses the output and
    one that recomputes it, a killed run that leaves the previous output
    (``tests/io/test_atomic_outputs.py``), and an in-memory AnnData that gives
    the file's result (``tests/test_in_memory_input.py``).

Submitting changes
------------------

1. Create a feature branch:

   .. code-block:: bash

      git checkout -b feature/my-improvement

2. Make your changes and add tests if applicable.
3. Ensure all tests pass and the documentation builds without errors.
4. Open a pull request against the ``main`` branch.

Reporting issues
----------------

Please use the `GitHub issue tracker
<https://github.com/jinhongdu-lab/crispyx/issues>`_ to report bugs or request
features. Include:

* A minimal reproducible example
* Python version and OS
* crispyx version (``cx.__version__``)
* Full traceback for errors

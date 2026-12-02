"""Real-object (CAD mesh) transfer test for the frozen V1 generator + checkpoints.

Nothing in this package edits or re-implements the generator: meshes go through
``inverse_pipeline.save_pairs`` and the evaluation calls the same model
loaders / degradation / pad-support functions as ``analytic_eval.py`` and
``eval_compare.py``.
"""

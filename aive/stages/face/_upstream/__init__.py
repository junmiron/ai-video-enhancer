"""Vendored face-restoration architectures (upstream code, imports adapted).

* ``codeformer_arch.py`` / ``vqgan_arch.py`` — CodeFormer (sczhou/CodeFormer,
  S-Lab License 1.0, non-commercial).  Source:
  https://github.com/sczhou/CodeFormer/tree/master/basicsr/archs
* ``gfpganv1_clean_arch.py`` / ``stylegan2_clean_arch.py`` — GFPGANv1 clean
  architecture (TencentARC/GFPGAN, Apache-2.0).  Source:
  https://github.com/TencentARC/GFPGAN/tree/master/gfpgan/archs

The only edits are import lines: BasicSR's registry / logger / init helpers are
replaced by :mod:`aive.stages.face._upstream.compat`. Weight layouts are
unchanged — verified against the official checkpoints by
``tests/test_face_restoration.py``.
"""

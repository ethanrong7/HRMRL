# HRP model and simulator code

This directory provides the CoGHP and HRM agent implementations, shared training utilities, and configurations used by the experiment drivers under `retrieval_study`. The CoGHP-derived implementation is distributed under the accompanying MIT license. The simulator code and data interface originate from [OGBench](https://github.com/seohongpark/ogbench). The model descriptions retain their respective license files.

Use the experiment driver's requirements and put both `HRP` and `HRP/impls` on `PYTHONPATH`. OGBench locomotion environments include their MuJoCo XML descriptions. For manipulation environments such as `scene-play-v0` and `cube-single-play-v0`, install the robot meshes and textures first from the repository root.

```bash
python HRP/fetch_assets.py
```

The asset script retrieves the public upstream files at a pinned RLC or HRP revision and verifies each SHA-256 checksum before installation. Alternatively, `python HRP/fetch_assets.py --source YOUR_CHECKOUT` reads matching assets from an existing upstream checkout. The source package itself contains no model meshes, textures, checkpoints or datasets.

Use `OGBENCH_DATASET_DIR` to select a dataset location, or let OGBench use its default under `~/.ogbench/data`.

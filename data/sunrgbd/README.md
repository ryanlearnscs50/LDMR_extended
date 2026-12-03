### Prepare SUN RGB-D Data

We follow the procedure in [votenet](https://github.com/facebookresearch/votenet/).

1. Download SUNRGBD data [HERE](http://rgbd.cs.princeton.edu/data/). Then, move SUNRGBD.zip, SUNRGBDMeta2DBB_v2.mat, SUNRGBDMeta3DBB_v2.mat and SUNRGBDtoolbox.zip to the OFFICIAL_SUNRGBD folder, unzip the zip files.

2. Enter the `matlab` folder, Extract point clouds and annotations by running `extract_split.m`, `extract_rgbd_data_v2.m` and `extract_rgbd_data_v1.m`.

3. Enter the project root directory, Generate training data by running

```bash
python tools/create_data.py sunrgbd --root-path ./data/sunrgbd --out-dir ./data/sunrgbd --extra-tag sunrgbd --use-40-classes
```

The published SUN40 recipe uses the V2 labels in `sunrgbd_trainval/label/` and assigns class IDs 0–39 in the training-frequency order. Its MATLAB extractor pairs each 3D box with the 2D box at the same array position. If the class names differ, it stops writing labels for that scene. In training scene `005051`, the ninth 3D annotation is a table and the ninth 2D annotation is a chair. The extracted labels and published training index therefore omit that table.

For checkpoint comparisons, use the published train and validation indices with the corresponding point files. The optional UniDet3D `--official-3d` preparation restores 1,369 training boxes across 512 scenes and 1,542 validation boxes across 528 scenes. Report results on these expanded targets as a separate dataset variant. [Published SUN40 annotation indices](https://huggingface.co/datasets/Peisheng/LDMR-data/tree/main/sunrgbd) · [UniDet3D SUN40 preparation](../../adapters/ldmr_unidet3d/README.md#sun40-host-experiments)

The overall process could be achieved through the following script

```bash
cd matlab
matlab -nosplash -nodesktop -r 'extract_split;quit;'
matlab -nosplash -nodesktop -r 'extract_rgbd_data_v2;quit;'
matlab -nosplash -nodesktop -r 'extract_rgbd_data_v1;quit;'
cd ../../..
python tools/create_data.py sunrgbd --root-path ./data/sunrgbd  --out-dir ./data/sunrgbd --extra-tag sunrgbd --use-40-classes
```

NOTE: SUNRGBDtoolbox.zip should have MD5 hash `18d22e1761d36352f37232cba102f91f` (you can check the hash with `md5 SUNRGBDtoolbox.zip` on Mac OS or `md5sum SUNRGBDtoolbox.zip` on Linux)

NOTE: If you pre-processed the data before mmdet3d version 0.12.0, please pre-process the data again due to some updates in data pre-processing

```bash
python tools/create_data.py sunrgbd --root-path ./data/sunrgbd  --out-dir ./data/sunrgbd --extra-tag sunrgbd --use-40-classes
```

The directory structure after pre-processing should be as below

```
sunrgbd
├── README.md
├── matlab
│   ├── extract_rgbd_data_v1.m
│   ├── extract_rgbd_data_v2.m
│   ├── extract_split.m
├── OFFICIAL_SUNRGBD
│   ├── SUNRGBD
│   ├── SUNRGBDMeta2DBB_v2.mat
│   ├── SUNRGBDMeta3DBB_v2.mat
│   ├── SUNRGBDtoolbox
├── sunrgbd_trainval
│   ├── calib
│   ├── depth
│   ├── image
│   ├── label
│   ├── label_v1
│   ├── seg_label
│   ├── train_data_idx.txt
│   ├── val_data_idx.txt
├── points
├── sunrgbd_infos_train_40class.pkl
├── sunrgbd_infos_val_40class.pkl

```

# Sample photos

Stock CCTV parking lot photos for trying the website without uploading your own. The website reads `manifest.json`
and shows each entry as a thumbnail on the start screen. Vite copies this folder to `dist/samples/` on build, and the
backend serves it at `/samples/`.

## Every photo is from a test split

There is one frame per camera (12 cameras). All of them come from the test sets that `colab_v2/merge_datasets.py`
builds with its default settings: seed 0, 900 frames per PKLot camera, 300 per CNRPark-EXT camera, holdout cameras
3 and 8. E5 and E6 use these same splits, so neither model trained or validated on these photos.

- `test_cnr_holdout`: CNRPark-EXT cameras 3 and 8, never used in training. Shown as "New camera".
- `test_days`: a camera the model trained on, but a day it never saw. Shown as "New day".

The split was recomputed locally from the MetaPKLot annotation files, using the converter's own functions. It
reproduces the E5 test sets exactly: 677 `test_days` and 600 `test_cnr_holdout` frames, the same counts as the E5
evaluation. Among the test frames, the picks are daytime (10:00 to 15:00) and, where possible, 30 to 80% occupied
according to the labels, so the demo shows both available and occupied stalls. Each photo was re-encoded as JPEG
(quality 85, longest side at most 1280 px, metadata dropped) with a 320 px thumbnail. Nothing else was changed.

| File | Original path in MetaPKLot | Split | Labeled occupancy |
|---|---|---|---|
| pklot-pucpr-sunny.jpg | PKLot/PUCPR/Sunny/2012-09-19/2012-09-19_14_43_39.jpg | `test_days` | 67% of 195 |
| pklot-ufpr04-cloudy.jpg | PKLot/UFPR04/Cloudy/2012-12-17/2012-12-17_12_20_08.jpg | `test_days` | 95% of 37 |
| pklot-ufpr05-sunny.jpg | PKLot/UFPR05/Sunny/2013-04-09/2013-04-09_12_25_07.jpg | `test_days` | 76% of 46 |
| cnr-camera1-rainy.jpg | CNRPark-EXT/camera1/RAINY/2015-12-22/2015-12-22_14_18_00.jpg | `test_days` | 63% of 35 |
| cnr-camera2-sunny.jpg | CNRPark-EXT/camera2/SUNNY/2016-01-16/2016-01-16_12_04_00.jpg | `test_days` | 30% of 10 |
| cnr-camera3-rainy.jpg | CNRPark-EXT/camera3/RAINY/2016-01-08/2016-01-08_13_19_00.jpg | `test_cnr_holdout` | 74% of 23 |
| cnr-camera4-sunny.jpg | CNRPark-EXT/camera4/SUNNY/2015-11-12/2015-11-12_14_16_00.jpg | `test_days` | 74% of 43 |
| cnr-camera5-sunny.jpg | CNRPark-EXT/camera5/SUNNY/2016-01-15/2016-01-15_13_10_00.jpg | `test_days` | 78% of 55 |
| cnr-camera6-sunny.jpg | CNRPark-EXT/camera6/SUNNY/2016-01-18/2016-01-18_14_10_00.jpg | `test_days` | 76% of 55 |
| cnr-camera7-sunny.jpg | CNRPark-EXT/camera7/SUNNY/2016-01-15/2016-01-15_14_41_00.jpg | `test_days` | 76% of 53 |
| cnr-camera8-overcast.jpg | CNRPark-EXT/camera8/OVERCAST/2015-11-25/2015-11-25_13_05_00.jpg | `test_cnr_holdout` | 76% of 55 |
| cnr-camera9-sunny.jpg | CNRPark-EXT/camera9/SUNNY/2016-01-13/2016-01-13_10_22_00.jpg | `test_days` | 76% of 37 |

These are full frames. The model was trained on frames cropped to the labeled area, and CNRPark-EXT labels only
some stalls per camera. So the website may find stalls that have no label, or miss them, and neither tells you much
about accuracy.

## Licences and credit

- **PKLot**: CC BY 4.0. Credit: P. R. L. de Almeida, L. S. Oliveira, A. S. Britto Jr., E. J. Silva Jr., A. L.
  Koerich, "PKLot: A robust dataset for parking lot classification", Expert Systems with Applications 42(11), 2015.
- **CNRPark-EXT**: Open Database License (ODbL) v1.0, as stated by third-party pages. The official cnrpark.it page
  could not be opened to confirm it. Credit: G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Meghini, C. Vairo,
  "Deep learning for decentralized parking lot occupancy detection", Expert Systems with Applications 72, 2017.
- **MetaPKLot** (the copy we downloaded from): Hugging Face dataset `DSBD-Research/MetaPKLot-Dataset`.

ACPDS test photos are not included: its data licence is not stated, so we do not redistribute them.

## Adding a photo

Use only frames from a test split. Put the JPEG and a 320 px `.thumb.jpg` here, add an entry to `manifest.json`, add
a row above with its source, split and licence, then rebuild the frontend (`npm run build`).

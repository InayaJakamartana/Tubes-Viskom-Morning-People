# Colab guide: training E1 (HBB) and E2 (OBB)

Everything in this folder goes to Google Drive. Nothing else from the repo is needed in Colab.

| File | Purpose |
|---|---|
| `PKLot_training.ipynb` | the notebook you open in Colab |
| `pklot_common.py` | reads the PKLot XML (used by the scripts below) |
| `make_splits.py` | day-based train/val/test split lists |
| `convert_pklot_xml.py` | XML → YOLO OBB + HBB labels |
| `draw_labels.py` | draws labels on images for the visual check |
| `evaluate.py` | test-split metrics, with and without NMS, per camera |
| `build_notebook.py` | regenerates the notebook (not needed in Colab) |

## 1. Upload the folder (once)

1. Open <https://drive.google.com>, then **New → New folder** and name it `viskom_tubs`.
2. Open `viskom_tubs`, then **New → Folder upload** and pick this `colab` folder.
   You should end up with `My Drive/viskom_tubs/colab/PKLot_training.ipynb`.

If you use another folder name, change `PROJECT_DIR` in the first code cell.

## 2. Open the notebook with a GPU

1. In Drive, double-click `PKLot_training.ipynb` and choose **Open with → Google Colaboratory**.
   (If Colab isn't listed: **Open with → Connect more apps**, search "Colaboratory", install it.)
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Run cells one at a time with **Shift+Enter**. The first cell asks for access to your Drive: allow it.

## 3. What to do in each step

| Step | Time | What you do |
|---|---|---|
| 1 Settings | 1-2 min | leave the defaults; `BATCH = 8` at `IMGSZ = 1280` |
| 2 Download | ~5-15 min | wait; it prints how many XML/JPG per camera |
| 3 Splits + convert | a few min | **look at the label montage**. Boxes must sit on the stalls, green = empty, amber = occupied. If they don't, stop and tell me |
| 3b Cache | a few min | optional; saves the converted dataset to Drive so the next session skips steps 2-3 |
| 4 Smoke test | a few min | must finish without errors before the long runs |
| 5 E2 OBB | hours | the long run; keep the tab open |
| 6 E1 HBB | hours | same settings as E2 |
| 7 Evaluate | ~10 min | prints the results table |
| 8 Weights | seconds | copies `best_e2_obb.pt` to `outputs/` |

Training time depends on the GPU Colab gives you, so the times above are rough.

## 4. If Colab disconnects

Free Colab sessions stop after a few hours of use or when idle. Training checkpoints are on Drive, so nothing is lost:

1. Reconnect, set the GPU runtime again.
2. Run the step 1 cells.
3. Run step 2's first cell. If you ran 3b, it restores the dataset; otherwise run steps 2-3 again (the same seed gives the same split).
4. Run the **RESUME** cell of the step that was interrupted (not the training cell, which would start over).

**"CUDA out of memory":** set `BATCH = 4` in step 1 and use the same value for both E1 and E2.

## 5. Bring the results back

From `My Drive/viskom_tubs/outputs/`, download:

- `best_e2_obb.pt` → save as `backend/models/best.pt` in the repo (the website uses it)
- `splits/` → copy into `data/splits/` in the repo and commit
- `eval/summary.csv` and `eval/*.json` → for the report
- `label_check/` → screenshots for the report, if useful

Then start the website (see the main README) and it uses your trained model.

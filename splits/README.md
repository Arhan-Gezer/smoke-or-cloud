# splits/

`manifest.csv` lists every image used in the project and the split it belongs to
(`yolo_train`, `yolo_val`, `lgbm_train`, `test`). It is created once by

```
python scripts/make_splits.py
```

after both downloads have finished, and then **committed**, so everyone trains and tests on
exactly the same images. Do not regenerate it after experiments have started; if it has to
change, say so in the commit message, because every result before that commit is no longer
comparable.

Columns: `image_name, rel_path, label_rel_path, source, group, has_boxes, has_smoke, split`.
Paths are relative to `SOC_DATA_DIR`. `group` is the camera site: `partner/site` for
Pyro-SDIS (the viewing direction at the end of the camera name is dropped) and `figlib/site`
for FIgLib. A group never appears in more than one of `yolo_*`, `lgbm_train`, `test`.

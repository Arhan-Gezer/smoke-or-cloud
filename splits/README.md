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
Paths are relative to `SOC_DATA_DIR`. `group` is the tower for Pyro-SDIS: the camera name
without the partner and without its trailing numbers (unit number and viewing direction),
e.g. `nemours-01-100` -> `nemours`. For FIgLib it is `figlib/site`. A group never appears in
more than one of `yolo_*`, `lgbm_train`, `test`.

History: regenerated on 16.12.2026. The first version used `partner/site` with only the
viewing direction removed, so 7 towers (e.g. `nemours` / `nemours-01`, and Courmettes listed
under two partners) were on two sides. The images and their order did not change, only
`group` and `split` of the Pyro-SDIS rows. Results produced before that commit are not
comparable.

Changed again on 20.12.2026: every FIgLib row is now `test` (1,958 rows moved from
`lgbm_train`). The Pyro-SDIS rows did not change, so YOLO training is not affected.

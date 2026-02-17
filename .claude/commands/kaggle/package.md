# Kaggle Package Build Command

Build model weights and/or dependency wheels for Kaggle submission.

## Arguments
- `$ARGUMENTS` - Required: "weights", "deps", or "all"
  - `weights` - Export model weights from checkpoint (fast)
  - `deps` - Build all dependency wheels (slow, rarely needed)
  - `all` - Build both

## Instructions

### Exporting Weights (frequent)

1. **Run the weight export script** (create if it doesn't exist):
   ```bash
   ./scripts/export-weights.sh
   ```

   This should:
   - Extract the model state_dict from the checkpoint
   - Save to `kaggle/datasets/<dataset-name>/model.pt`
   - Copy any config files alongside it

2. **Upload to Kaggle**:

   First time:
   ```bash
   kaggle datasets create -p kaggle/datasets/<dataset-name>/
   ```

   Or update:
   ```bash
   kaggle datasets version -p kaggle/datasets/<dataset-name>/ -m "Update weights"
   ```

### Building Dependencies (infrequent)

Only needed when dependencies change.

1. **Build wheels for offline install**:
   ```bash
   pip wheel -w kaggle/datasets/<deps-dataset>/pip-packages/ -r requirements-kaggle.txt
   ```

2. **Upload to Kaggle** (must use `--dir-mode zip` for directory structure):

   First time:
   ```bash
   kaggle datasets create -p kaggle/datasets/<deps-dataset>/ --dir-mode zip
   ```

   Or update:
   ```bash
   kaggle datasets version -p kaggle/datasets/<deps-dataset>/ --dir-mode zip -m "Update deps"
   ```

## Dataset Structure

```
kaggle/datasets/
├── <weights-dataset>/           # Model weights (updates frequently)
│   ├── model.pt                 # State dict
│   ├── config.yaml              # Architecture config
│   └── dataset-metadata.json
└── <deps-dataset>/              # Dependencies (rarely changes)
    ├── pip-packages/            # Pre-built wheels
    ├── requirements.txt
    └── dataset-metadata.json
```

## Notes
- Competition: `animal-clef-2026`
- Internet may be disabled in competition notebooks — all deps must be packaged
- Check Kaggle GPU environment (usually T4/P100) for wheel compatibility

# Kaggle Push Command

Push a notebook to Kaggle and optionally submit to the competition.

## Arguments
- `$ARGUMENTS` - Experiment ID (e.g., `001_baseline`)

## Instructions

1. **Validate the experiment directory** exists:
   ```bash
   ls kaggle/experiments/$ARGUMENTS/
   ```
   Should contain: `submission.py`, `kernel-metadata.json`

2. **Push the notebook** to Kaggle:
   ```bash
   kaggle kernels push -p kaggle/experiments/$ARGUMENTS/
   ```

3. **Extract the kernel ID** from `kernel-metadata.json`:
   ```bash
   KERNEL_ID=$(jq -r '.id' kaggle/experiments/$ARGUMENTS/kernel-metadata.json)
   ```

4. **Poll for completion** every 3 minutes:
   ```bash
   kaggle kernels status $KERNEL_ID
   ```
   Keep checking until status is COMPLETE or ERROR.

5. **If ERROR**, download and show the log:
   ```bash
   kaggle kernels output $KERNEL_ID -p /tmp/kaggle-output/
   ```
   Read the log file and report the error.

6. **If COMPLETE**, download output and ask user if they want to submit:
   ```bash
   kaggle kernels output $KERNEL_ID -p /tmp/kaggle-output/
   ```

7. **To submit**, get the competition name and current version:
   ```bash
   COMPETITION=$(jq -r '.competition_sources[0]' kaggle/experiments/$ARGUMENTS/kernel-metadata.json)
   kaggle competitions submit $COMPETITION \
     -k $KERNEL_ID \
     -f submission.csv \
     -v <version_number> \
     -m "$ARGUMENTS submission"
   ```

8. **Check submission score**:
   ```bash
   kaggle competitions submissions -c $COMPETITION
   ```

9. **Report results** with score and rank.

## Notes
- Competition: `animal-clef-2026`
- Internet may be disabled in competition notebooks
- Kernel must output the expected submission file to `/kaggle/working/`

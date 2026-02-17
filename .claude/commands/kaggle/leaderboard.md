# Kaggle Leaderboard Check

Check the current leaderboard status for the competition.

## Arguments
- `$ARGUMENTS` - Optional: competition slug (default: `animal-clef-2026`)

## Instructions

1. **Download the latest leaderboard**:
   ```bash
   COMPETITION=${ARGUMENTS:-animal-clef-2026}
   kaggle competitions leaderboard $COMPETITION -d
   unzip -o $COMPETITION.zip -d /tmp/leaderboard
   ```

2. **Show top 10 entries**:
   ```bash
   head -12 /tmp/leaderboard/*.csv
   ```

3. **Report**:
   - Top scores for comparison
   - Current standings

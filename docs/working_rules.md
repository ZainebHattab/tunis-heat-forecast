# Working Rules (BU-07)

Agreed by Zaineb and Chaima. These rules apply for the whole project. After Day 2, changing a rule needs both of us to agree.

## 1. Data and modeling rules
1. **Time-based splits only. Never shuffle.** We always train on the past and test on the future.
2. **Fit on training data only.** The heat-alert threshold, the climatology and any scaling are computed on training data only, never on validation or test data.
3. **`src/features.py` is the single source of features.** Training, the API and the daily job all import it. No copy-pasted feature code.
4. **Every result is logged** (MLflow run or `docs/` entry), so any number in the report can be traced back to its experiment.

## 2. Git and review rules
5. **One PR per task.** The PR title starts with the task ID (e.g. `DP-02: features.py`).
6. **The other person reviews and merges.** Nobody merges their own PR. Nobody pushes directly to `main`.
7. **Review within 24 hours** (the same day if the PR is marked blocking). Every review checks for **data leakage**.
8. **Each of us writes the tests for the other's code.**
9. **`main` always stays green.** Run `pytest` locally before requesting a review.
10. **Never commit data, models or secrets.** Use `.env` locally and GitHub Secrets in CI.

## 3. Communication rules
11. **Tell the other person early** when blocked or running late. No silent delays.
12. **Decisions D1 to D5 are closed on Day 2** and written in `docs/`. After that, a change needs both of us to agree and a line in the Sync log.
13. **The Tasks sheet is updated before each sync** (status, actual hours). Blockers and decisions go in the Sync log.

## 4. Daily sync
- **When:** every day at **21:00 Tunis time**, fixed.
- **Where:**  WhatsApp call.
- **Length:** 15 minutes maximum.
- **Agenda:**
  1. Done since the last sync
  2. Plan for today
  3. Blockers
  4. PR queue: who reviews what
  5. Decisions needed
- **If one of us can't join:** post the same points in writing in the group chat by the sync time.
- **After each sync:** whoever spoke last writes 2 lines of notes in the Sync log.

6. **Every change goes through a PR.** The other person reviews and merges when available. Either of us may merge our own PR if the reviewer has not responded within 24 hours (same day for blocking PRs) and `pytest` passes. Mark it "self-merged, reviewer unavailable" in the PR and add a line to the Sync log. We do not push directly to `main` (by agreement; GitHub does not enforce it).
7. **Review within 24 hours.** Every review checks for **data leakage**. A self-merged PR is reviewed by the other person afterwards, and problems found are fixed in a new PR.
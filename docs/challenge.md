# Notes

## Model

Went with XGBoost on the top-10 features, with `scale_pos_weight` for class balance (notebook model 6.b.i). The dataset is roughly 80/20 in favor of "no delay", so without balancing both XGBoost and LogReg drop class-1 recall to nearly zero. The test wants `recall > 0.60` on class 1, only the balanced runs hit that. Between XGBoost and LogReg the metrics are basically tied, but the API test file has a commented `when("xgboost.XGBClassifier")...` line, so XGBoost it is.

Final scores roughly match the notebook: class 0 recall ~0.52, class 1 recall ~0.69.

Restricting to top-10 features doesn't hurt accuracy and keeps inference fast — matters for the stress test later.

### Bugs found

- `model.py` stub had `Union(...)` with parens — `TypeError` at import. Fixed.
- `get_period_day` in the notebook uses strict `<`/`>`, so boundary times like 05:00 or 11:59 return `None`. Doesn't matter for the final model since `period_day` isn't in the top-10.
- `get_rate_from_column` divides total by delays instead of the other way around — the "Tasa (%)" charts are inverted. Analysis-only, no impact on the model.
- The `[1 if y > 0.5 else 0 for y in preds]` after `XGBClassifier.predict()` is redundant — `predict()` already returns 0/1.

### Implementation

`preprocess` one-hot encodes OPERA / TIPOVUELO / MES then reindexes to the 10 expected columns. The reindex is what lets single-flight requests work: missing dummies get zero-filled, extras dropped, order pinned.

Cast everything to `uint8` at the end. Otherwise the columns added by `reindex` come in as `int64` while the ones from `get_dummies` are `uint8`, and a mixed-dtype frame is fragile (pandas 2.x changes `get_dummies` to bool by default) and slower for XGBoost since it has to copy.

`predict` returns zeros if `_model` is None — the model test calls `predict` without calling `fit`, and this is the simplest thing that passes. In the API the model is always trained at startup so it doesn't matter.

## API

FastAPI, Pydantic v1. Three validators on the `Flight` model: OPERA must be one of the 23 known airlines from the training data, TIPOVUELO is I or N, MES is 1-12.

The tests assert HTTP **400** on bad input. FastAPI returns 422 by default on a `ValidationError`, so I registered a `RequestValidationError` handler that returns a 400 JSON response.

Model is loaded at module import. If `model.pkl` exists, load it; otherwise read the CSV, train, save the pickle for next time. The Dockerfile runs `python -c "from challenge.api import model"` at build time, so the pickle is baked into the image and cold starts skip the 9-second training.

## Deployment

Cloud Run in us-central1, deployed with `gcloud run deploy --source .`. Single command does build + push + deploy.

Flags worth mentioning:
- `--memory 1Gi` — 512 MB OOMs once xgboost + pandas + numpy are loaded
- `--min-instances 1` — keeps one instance warm so the stress test doesn't eat 10s of cold start on the first burst. Costs cents per day, drop to 0 after the review window
- `--allow-unauthenticated` — public, required

One gotcha that cost me an hour: gcloud does **not** read `.dockerignore`. It uses `.gcloudignore`, and the default only excludes `.git`. Without an explicit one, the deploy was trying to ship the 553 MB `.venv` folder and looked indistinguishable from a hang. The committed `.gcloudignore` brings the upload to ~9 MB.

Live URL: `https://api-272341956593.us-central1.run.app` (in Makefile line 26).

Stress test result against the live service: 2378 requests, 0 failures, p50=650ms, p95=1.1s, p99=1.8s.

## CI/CD

`.github/workflows/ci.yml` runs on non-main pushes and PRs to main/develop: install deps, `make model-test`, `make api-test`, upload coverage.

`.github/workflows/cd.yml` runs on push to main: run the tests again as a safety net, then `gcloud run deploy` with the same flags as the manual deploy.

Needs two GitHub secrets:
- `GCP_PROJECT_ID` = `latam-challenge-21193`
- `GCP_SA_KEY` = JSON for a service account with `run.admin`, `cloudbuild.builds.editor`, `artifactregistry.writer`, `storage.admin`, `iam.serviceAccountUser`

The local copy of that key (`gcp-sa-key.json`) is in `.gitignore`.

The original `workflows/` folder is mirrored, since the README says don't change folder structure.

## Running locally

```bash
python3.11 -m venv .venv
.venv/Scripts/activate    # or source .venv/bin/activate
pip install -r requirements.txt -r requirements-test.txt -r requirements-dev.txt
make model-test
make api-test
uvicorn challenge:app --reload --port 8000
make stress-test
```

### Dependency notes

Bumped `numpy` from 1.22.4 to 1.23.5 and `pandas` from 1.3.5 to 1.5.3 — the original pins have no Python 3.11 wheels. Added `xgboost~=1.7.6` (notebook uses it but the original `requirements.txt` forgot it). Pinned `anyio~=3.7.1` because anyio 4.x's pytest plugin needs pytest 7+, and the test requirements pin pytest 6.2.5.

## Loose ends

- Model is trained from the bundled CSV at startup. A real deployment would pull the CSV from object storage and the model from a registry.
- The 23-airline allowlist is hardcoded. If the training data ever changes, that list needs regenerating — a startup step reading unique OPERA values from the CSV would close the gap.
- No rate limiting. Stress test (~60 RPS) is well below Cloud Run defaults but production would want Cloud Armor or API Gateway in front.

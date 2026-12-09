# Chest X-ray Intelligence Platform — Clinical Decision Support System

An academic full-stack AI-assisted Chest X-ray clinical decision support platform built with **FastAPI**, **PostgreSQL**, **Redis/Celery**, **PyTorch (DenseNet-121 & Swin-T)**, **Grad-CAM**, and **React + TypeScript + Vite + Tailwind CSS**.

> **Academic Clinical Safety Notice:** This prototype is strictly an AI-assisted decision-support tool. It does not provide autonomous medical diagnoses. All predictions, Grad-CAM spatial heatmaps, and draft reports require review and verification by a qualified healthcare professional.

---

## Key Capabilities

- **Authentication & RBAC:** `bcrypt` password hashing, JWT access & refresh token rotation, PostgreSQL-backed token revocation on logout, `ADMIN` and `HEALTHCARE_PROFESSIONAL` roles, and immutable audit logging.
- **Patient Management:** Register, search, update permitted demographics/notes, and view isolated chronological patient history.
- **Secure X-ray Upload:** PNG, JPEG, and DICOM validation (magic-byte inspection, size guard, real image decoding, non-blank verification) stored privately outside public routes and streamed via authenticated endpoints.
- **AI Preprocessing & Multi-Label Classification:** Deterministic inference preprocessing (`224x224` RGB normalization), primary **DenseNet-121** and comparison **Swin Transformer (`swin_t`)** 14-class architectures, sigmoid outputs, per-class thresholds, and honest **strict-mode unavailability** when fine-tuned CXR checkpoints are absent.
- **Grad-CAM Explainability:** Non-inplace gradient capture over DenseNet-121 feature maps, normalized heatmap and overlay generation at exact original image dimensions, with non-segmentation disclaimers.
- **Structured Reports & Review Workflow:** AI-generated draft impression, disease probabilities, explainability references, professional observation editing, and formal `APPROVED` / `REJECTED` review audit trails.
- **Evaluation Pipeline:** Real calculation of AUROC, precision, recall/sensitivity, specificity, F1-score, macro/micro averages, confusion matrices, ROC/PR curves, inference latency, and validation-set threshold tuning (`backend/ml/evaluate.py`).

---

## Prerequisites

- Python 3.13 (`backend/.venv`)
- Node.js 22+ / 24+ and npm
- PostgreSQL 16
- Redis 8+ (for optional Celery async inference mode)

---

## Setup & Startup

1. **Configure Environment Variables:**
   Copy `.env.example` to `.env` and supply local PostgreSQL credentials and a generated `JWT_SECRET_KEY`:
   ```bash
   cp .env.example .env
   ```

2. **Start PostgreSQL & Redis:**
   ```bash
   brew services start postgresql@16
   brew services start redis
   ```

3. **Run Database Migrations & Provision an Operator Account:**
   ```bash
   cd backend
   .venv/bin/python -m alembic upgrade head
   .venv/bin/python scripts/seed_dev.py \
     --email clinician@hospital.org \
     --password 'ReplaceWithStrongLocalPassword!' \
     --full-name 'Dr. Clinical Operator' \
     --role HEALTHCARE_PROFESSIONAL
   ```

4. **Start Backend & Frontend:**
   ```bash
   ./scripts/start_app.sh
   ```
   Or individually:
   ```bash
   # Terminal 1 (Backend)
   cd backend && .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

   # Terminal 2 (Frontend)
   cd frontend && npm run dev -- --host 127.0.0.1 --port 5173

   # Optional Terminal 3 (when INFERENCE_EXECUTION_MODE=celery)
   cd backend && .venv/bin/celery -A app.workers.celery_app worker --loglevel=info
   ```

5. **Supplying Trained Model Weights & CheXpert Manifest Preparation:**
   See [docs/MODEL_WEIGHTS_GUIDE.md](docs/MODEL_WEIGHTS_GUIDE.md) for checkpoint schema, Stanford CheXpert manifest conversion (`backend/ml/prepare_chexpert.py`), training (`backend/ml/train.py`), evaluation (`backend/ml/evaluate.py`), and `MODEL_RUNTIME_MODE=strict` vs `integration_test` configuration.
   *(Note: CheXpert radiographs require signing Stanford AIMI's Research Use Agreement and are never committed to Git or bundled in this repository.)*

---

## Testing

```bash
# Backend static checks
cd backend && .venv/bin/ruff check app ml scripts && .venv/bin/mypy app ml scripts

# Backend unit & PostgreSQL integration tests
cd backend && .venv/bin/python -m pytest -v tests/unit tests/integration

# Frontend typecheck, lint, unit tests, and build
cd frontend && npm run typecheck && npm run lint && npm test && npm run build

# Full browser Playwright E2E tests (isolated test DB & ephemeral servers)
./scripts/run_e2e.sh
```

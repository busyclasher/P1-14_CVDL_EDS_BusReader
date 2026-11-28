# Deploying EDS Reader

| Target | How | Detector served by | Status |
| --- | --- | --- | --- |
| Local computer | `bash scripts/run.sh` (see the main README) | PyTorch, or OpenVINO / ONNX via `EDS_DETECTOR_WEIGHTS`, inside the web app | Used for development and the measured latency |
| Local Docker | `docker build` + `docker run` (below) | PyTorch inside the web app | Container used as the base for the cloud image |
| Azure Container Apps (Azure for Students) | Container image with TorchServe + web gateway (below) | TorchServe 0.12 model server | Cloud deployment |
| Google Cloud Run | `gcloud run deploy` (below) | PyTorch inside the web app | Alternative; needs a billing account |

The base container holds the website, the YOLO11s detector, EasyOCR, both
PaddleOCR models and fine-tuned TrOCR. The PaddleOCR worker runs in its own
Python environment inside the image (`/opt/paddle`).

## Prepare the build context

Start with a working checkout that reports all three engines in `/api/health`. The packaging script verifies the detector and TrOCR checkpoints and copies the local model files, application, route references, and curated samples into a new directory. It leaves out credentials, virtual environments, uploaded videos, and raw datasets.

```sh
python3 scripts/prepare_container_context.py .runtime/eds-deploy/context
docker build -t eds-reader .runtime/eds-deploy/context
docker run --rm -p 127.0.0.1:8080:8080 eds-reader
curl -fsS http://127.0.0.1:8080/api/health
```

Run the context preparation command with a fresh directory name after making changes. Allow time for model startup. The Docker health check verifies that all three engines are available.

## Publish on Cloud Run

Run the following from the repository root after signing in to Google Cloud and selecting a project with Cloud Run, Cloud Build, Artifact Registry, and billing enabled. Cloud Build builds the image for Linux x86-64.

```sh
gcloud run deploy eds-reader \
  --source .runtime/eds-deploy/context \
  --region asia-southeast1 \
  --port 8080 --cpu 2 --memory 8Gi \
  --concurrency 8 --min-instances 0 --max-instances 1 \
  --allow-unauthenticated
```

Keep one Uvicorn worker and at most one instance: the video-session API keeps state in process memory, and a restart clears it. See [Scalability](../README.md#9-scalability-and-future-work) for how to lift this limit.

Open the HTTPS URL and check `/api/health`, then run a sample on Detect, compare all three OCR engines on Evaluation, and try the camera on Live (the browser needs HTTPS for camera access). The site uses browser speech by default. Configure ElevenLabs only through the host's secret settings when its API quota is intended for the deployment.

## Azure for Students deployment (TorchServe)

Live app: <https://eds-reader.livelystone-f8250308.southeastasia.azurecontainerapps.io/>

Release path: local project → Linux Docker image (`linux/amd64`) → private Azure
Container Registry (`edsreaderp114.azurecr.io`) → Azure Container Apps in the
Southeast Asia (Singapore) region → public HTTPS website.

The `eds-reader` Azure Container App in resource group `eds-reader-demo` serves the
website on HTTPS. One container per replica starts two processes
(`backend/app/hosted.py`):

```mermaid
flowchart LR
    U["Browser"] -- HTTPS --> G["Web gateway<br/>(FastAPI/Starlette, port 8080)"]
    G -- "frame (loopback, port 8180)" --> T["TorchServe 0.12<br/>eds-detector.mar<br/>(YOLO11s)"]
    G --> O["OCR engines<br/>PaddleOCR worker · EasyOCR · TrOCR"]
    G --> M["Reference matching<br/>+ speech"]
```

The detector is packaged as `eds-detector.mar` from the hash-checked YOLO11s
checkpoint, with the custom handler `deploy/torchserve/eds_handler.py`. TorchServe
listens only on the container's loopback interface; only the gateway port 8080
receives Azure ingress. TorchServe settings (`deploy/torchserve/config.properties`):
one worker per model, CPU only, 16 MB request limit, 30 s response timeout.

Build for Linux x86-64 from the verified base image. That base already contains
the local OCR weights and frozen sample assets.

```sh
python3 -m pip install torch-model-archiver==0.12.0
python3 scripts/prepare_torchserve_context.py .runtime/eds-deploy/torchserve-next
az acr login --name edsreaderp114
docker buildx build --platform linux/amd64 --push \
  --build-arg EDS_BASE_IMAGE=YOUR_VERIFIED_BASE_IMAGE \
  --tag edsreaderp114.azurecr.io/eds-reader:YOUR_TAG \
  .runtime/eds-deploy/torchserve-next
az containerapp update --resource-group eds-reader-demo --name eds-reader \
  --image edsreaderp114.azurecr.io/eds-reader:YOUR_TAG
```

Use HTTP `/readyz` on port 8080 for the TorchServe revision's startup and
readiness probes. The endpoint returns 200 after the detector worker and all
three OCR engines are available. Verify `/api/health` reports
`detector_runtime: torchserve`, then check Detect, Live, and Evaluation. Keep
one Uvicorn worker and zero to one replicas (scale to zero when idle keeps the
student credit low); the video-session API keeps state in that process.

For rollback, restore both the earlier image and its probe configuration.
The earlier standalone gateway image does not implement `/readyz`. Keep the
student subscription spending limit enabled.

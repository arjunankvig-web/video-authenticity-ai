# Video Authenticity AI

A web app that scores how natural a video looks and labels it "Real" or "AI-Generated". It shows the individual scores behind each result. Built with FastAPI, OpenCV, YOLOv8 and MediaPipe.

> This is an experiment, not a reliable detector. The scoring rules are hand-written and have not been measured on a labelled dataset, so don't treat a result as proof.

## How it scores a video

| Check | Weight | What it looks at |
|---|---|---|
| Motion | 50% | Whether movement between frames varies naturally (optical flow) |
| Pose | 25% | How steadily a person's body moves (MediaPipe) |
| Physics | 25% | Brightness changes and flicker between frames |

If no person can be tracked, the pose check is skipped and the other two share its weight. An overall score above 0.533 is labelled "Real". YOLOv8 also lists the objects it sees, but they don't affect the score.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
cd backend
uvicorn main:app --reload
```

Open http://localhost:8000 and upload a video. The first analysis downloads the YOLO and MediaPipe models, so it needs an internet connection.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/analyze-video` | Upload and analyse a video |
| GET | `/videos` | List past results |
| GET | `/videos/{id}` | Show one result |

## Limitations

- All frames are loaded into memory, so use short clips.
- There is no login, so don't expose the app to the internet.

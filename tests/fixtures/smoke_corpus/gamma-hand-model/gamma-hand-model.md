# GammaHand: Hand Pose Recovery from Video

## Abstract

GammaHand recovers three-dimensional hand pose from a single image and runs at 24 frames per second on an NVIDIA GPU. It reduces the mean joint error by 12 percent against the previous method.

## 3 Method

The method estimates the hand pose for each frame and refines it over time. Algorithm 1 shows the procedure.

| for each frame t do
|   estimate hand pose p_t
|   refine p_t with temporal filter
| end for

## 4 Results

We evaluate on a public benchmark. The mean joint error in millimetres and the frame rate are listed below.

| Method | Error (mm) | FPS |
|---|---|---|
| Previous | 9.1 | 10 |
| GammaHand | 8.0 | 24 |

# Cross-Camera Vehicle Re-Identification Using Visual Features and Temporal Tracking

## Computer Vision Project Proposal 

Wooyoung Kang (wk2376) • Yoonji Choi (yc8571) • Wonmin Shin (ws2301) • Minkyu Lee (ml10160)

### Abstract

Our project focuses on identifying the same vehicle across videos captured by different cameras. Given an image of a specific vehicle, our goal is to build a system that can search through multiple videos and find where that vehicle appears. The system will use visual features to find possible matches and tracking to follow the vehicle within each video. The final system will return where and when the target vehicle appears in the provided footage.

### Motivation

Identifying the same vehicle across different cameras can be challenging because its appearance may change depending on the camera angle, lighting, distance, and image quality. Additionally, many vehicles can have similar features such as colors and models, making visual matching alone rather difficult.

The goal of our project is to explore how computer vision can be used to recognize and track a specific vehicle across multiple videos. A system like this could be extremely useful for finding stolen or missing vehicles, locating vehicles related to an investigation, or tracking vehicle movement across different locations without having to manually go through hours of footage.

### Methodology

Given a reference photo of a specific vehicle, our system will search CityFlowV2 footage for appearances of the same vehicle across multiple cameras. We will detect vehicles using a pretrained YOLO model and track them within each camera using ByteTrack. We will extract visual features from the reference photo and several frames per track, then rank candidate tracks by similarity. We plan to compare features from pretrained models such as DINOv2 and CLIP with a vehicle-specific re-ID model.

Our focus is re-identification when license plates are unavailable. We will compare matching with a single frame per track against matching with features aggregated across multiple frames, then test whether synchronized timestamps improve cross-camera matching. We will evaluate re-ID using ground-truth tracks and separately evaluate the full pipeline using detected tracks, so we can identify errors from detection, tracking, and matching.

The demo will show ranked candidate sightings with camera IDs, timestamps, and supporting frames for user review, or indicate when no candidate exceeds the matching threshold. We will set this threshold using validation data and evaluate the system on a separate held-out scenario. We will evaluate how well the system ranks candidate vehicles using Rank-1 accuracy, Recall@5, and mean average precision (mAP), and assess correct and incorrect sightings reported by the full pipeline. We plan to use PyTorch, OpenCV, Hugging Face, Ultralytics, and Gradio with NYU HPC if available.

### Datasets

We propose to use CityFlowV2, a publicly available, real-world dataset. It contains approximately 3.58 hours of video in total across 46 cameras at 16 intersections, with 880 distinct annotated vehicles and 313,931 bounding-box annotations. Videos have a resolution of at least 960p, and most are recorded at 10 frames per second. The dataset includes three training scenarios, two validation scenarios, and one test scenario.

The dataset comes with ground-truth annotations that provide vehicle locations and identities across frames and camera views. Although video start times differ, the dataset provides time offsets to synchronize recordings across cameras. These features make CityFlowV2 suitable for this project’s image-based vehicle search, tracking, and cross-camera re-identification when license plates are unreadable.

CityFlowV2 can be downloaded without an access application with agreement to the license terms.

Dataset source: [https\://www\.aicitychallenge.org/2022-data-and-evaluation/](https://www.aicitychallenge.org/2022-data-and-evaluation/)

### Preliminary Timeline

We plan to develop the project around a working demo. In the first half of the semester, we will build the core pipeline and an MVP demo that searches the footage end to end. In the second half, we will improve matching quality, extend the demo with a cross-camera timeline, and quantitatively evaluate the final system.

| Period | Key Tasks |
| :---- | :---- |
| Oct 2-15 | Prepare datasets and build the vehicle detection and single-camera tracking pipeline. |
| Oct 16-31 | Implement a baseline vehicle Re-ID system using visual embeddings and appearance-based matching; Basic Gradio UI |
| Nov 1-20 | Improve Re-ID with tracklet-level feature aggregation and cross-camera association using temporal constraints. |
| Nov 21-Dec 3 | Conduct quantitative evaluation and analyze failures. |
| Dec 4-18 | Finalize the demo, presentation, codebase, and final report. |

### Expected Outcomes

Our minimum goal is a working demo in which a user uploads a photo of a vehicle and the system searches CityFlowV2 footage for that vehicle. The demo will return a list of candidate sightings, each with a camera ID, a timestamp, and supporting frames that show the matched vehicle. If no candidate exceeds the matching threshold, it will report that the vehicle was not found.

Building on this, we aim to present the results as a cross-camera timeline. Sightings will be ordered by synchronized time, so the user can follow the vehicle's path across intersections at a glance. Each sighting will show the matched track with bounding boxes and a similarity score, so the user can quickly verify or reject a match. To keep queries responsive, we will precompute detections, tracks, and track-level features for the footage in advance, so a search only needs to compare the reference photo against the stored features.

We will compare the feature extractors and matching strategies described in our methodology and use the best-performing configuration in the final demo. We will report Rank-1 accuracy, Recall@5, mAP, and the number of correct and incorrect sightings on a held-out scenario, so users know how reliable the system's results are. We will also document typical failure cases, such as vehicles of the same model and color or heavily occluded views, to make the system's limitations clear. The final deliverables will be the Gradio demo, the codebase, and a report summarizing the system design and its performance.
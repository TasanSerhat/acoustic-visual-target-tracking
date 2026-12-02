# Closest Prior Art (Technical Design v1.4.3 & TÜBİTAK 2209-A)

This short summary identifies the closest reviewed work and the project's
contribution boundary. Multi-sensor audio-visual drone detection is established
in the literature; no "first-ever" claim is made.

## Ding et al. (2023)

S. Ding, X. Guo, T. Peng, X. Huang, and X. Hong, "Drone detection and tracking
system based on fused acoustical and optical approaches," *Advanced Intelligent
Systems*, 5(10), 2300251, 2023. [DOI: 10.1002/aisy.202300251](https://doi.org/10.1002/aisy.202300251)

Combines a microphone array with optical sensors (camera and lidar) for drone
detection and tracking. Demonstrates feasibility of acoustic-optical fusion on
a multi-sensor platform, but does not isolate the active-search acquisition gain
of a low-channel 4-mic cue against an identical vision-only baseline.

## Tegler et al. (2025)

E. Tegler, M. Modig, P. Skarin, K. Åström, M. Oskarsson, and G. Flood,
"Detection and localization of drones and UAVs using sound and vision,"
*IEEE/CVF CVPRW*, 6716–6724, 2025. [DOI: 10.1109/CVPRW67362.2025.00662](https://doi.org/10.1109/CVPRW67362.2025.00662)

Investigates acoustic localization on a multi-microphone and camera platform in
real drone flights, leaving integrated active acoustic-visual search for future work.

## Kyritsis et al. (2022)

A. Kyritsis, R. Makri, and N. Uzunoglu, "Small UAS online audio DOA estimation
and real-time identification using machine learning," *Sensors*, 22(22), 8659,
2022. [DOI: 10.3390/s22228659](https://doi.org/10.3390/s22228659)

Demonstrates online drone sound identification and DOA estimation with a
four-microphone array in real flights, without visual perception or active
pan-tilt camera cueing.

## Supporting Signal Processing, Dataset & Detection References

- **GCC-PHAT:** C. H. Knapp and G. C. Carter, *IEEE TASSP*, 24(4), 320–327, 1976.
- **Audio starting dataset:** S. Al-Emadi et al., *Sensors*, 21(15), 4953, 2021
  (academic attribution; augmented with our own ReSpeaker drone and hard-negative recordings).
- **Visual drone dataset:** F. Svanström et al., *Data in Brief*, 39, 107521, 2021.
- **YOLO11 & Feature-Level Knowledge Distillation:** J. Redmon et al., *CVPR* 2016;
  R. Khanam and M. Hussain, *arXiv:2410.17725*, 2024; Z. Yang et al., *CVPR* 2022.

## Project Contribution Boundary

This project combines a four-channel local acoustic front end (Log-Mel 2D CNN +
validity-gated 6-pair GCC-PHAT) with full-frame YOLO11 detection and angle-space
single-target tracking on a single laptop, evaluates feature-level distillation
(`YOLO11m -> YOLO11n`) against standard fine-tuning on identical session splits,
and quantitatively measures Mode B vs Mode A acquisition time, pan travel, and
15 s hit rate in matched controlled A/B trials.

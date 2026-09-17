# Closest Prior Art

This is a concise synthesis of the completed literature reviews. It identifies
the closest ideas and the boundary of this project's research question; it is
not an exhaustive survey.

## Zhang et al. (2023)

T. Zhang et al., “Vision-audio fusion SLAM in dynamic environments,” *CAAI
Transactions on Intelligence Technology*, 2023.
[DOI: 10.1049/cit2.12206](https://doi.org/10.1049/cit2.12206)

The method projects acoustic DOA information into the image and changes the
width of a visual confidence region according to the estimated acoustic source
distribution. This is close to uncertainty-dependent visual-region sizing, but
the region is used within image processing for SLAM. It does not drive an active
physical camera scan.

## Awad-Alla et al. (2020)

M. Awad-Alla et al., “A two-stage approach for passive sound source localization
based on the SRP-PHAT algorithm,” *APSIPA Transactions on Signal and Information
Processing*, 2020.
[DOI: 10.1017/ATSIP.2020.6](https://doi.org/10.1017/ATSIP.2020.6)

The method uses DOA uncertainty to change the extent of a second-stage search
region. The adaptive search remains in the acoustic localization process; it
does not determine a physical camera's visual search extent.

## Ding et al. / MUTES (2023)

S. Ding et al., “Drone Detection and Tracking System Based on Fused Acoustical
and Optical Approaches,” *Advanced Intelligent Systems*, 2023.
[DOI: 10.1002/aisy.202300251](https://doi.org/10.1002/aisy.202300251)

MUTES uses an acoustic UAV cue to direct a physical gimbal-mounted optical
system for confirmation and tracking. This demonstrates acoustic-to-active-
camera integration. Its scan extent, however, is not controlled by calibrated,
observation-specific acoustic DOA uncertainty.

## Position of This Project

Together, these works cover three neighboring ideas: acoustic distributions can
change an image-region width, DOA uncertainty can change an acoustic search
extent, and acoustic UAV cues can drive a physical gimbal. The present research
tests their intersection: whether per-observation calibrated acoustic DOA
uncertainty should determine the physical active-camera visual search extent.

This is a focused research gap identified from the reviewed work, not a claim
that the project is the first system to combine acoustics, vision, and an active
camera.

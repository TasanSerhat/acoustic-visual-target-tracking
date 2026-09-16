# Project Instructions

This repository contains a Computer Engineering capstone project.

## Project

Acoustic Direction Estimation Assisted Visual Target Detection and Tracking System.

The current approved technical design is:

[Technical design v1.2](docs/akustik_gorsel_takip_teknik_tasarim_v1_2.docx)

Follow the approved architecture in that document and use it as the source of truth for architecture-level decisions.

## Development Approach

Keep the project simple and appropriate for a university capstone.

Do not introduce unnecessary enterprise architecture, abstractions, infrastructure, or processes.

In particular, do not add:

- Docker or containerization
- Kubernetes
- microservices
- cloud services
- backend services
- databases
- message brokers
- CI/CD infrastructure
- complex design patterns
- additional hardware platforms

unless explicitly requested.

Prefer readable Python, small modules, and straightforward solutions.

Do not redesign the approved system architecture without discussing it first.

Do not invent hardware measurements, experiment results, or performance values.

## Approved Architecture

- Python 3.12
- x86 laptop as main compute platform
- Ubuntu 24.04 as the reference physical integration environment
- miniDSP UMA-8 v2 for acoustic input
- GCC-PHAT based acoustic direction estimation
- Arducam B0495 / AR0234 USB 3 global shutter camera
- Waveshare 2-Axis Pan-Tilt module with ESP32 and ST3215 servos
- OpenCV + Ultralytics for visual processing
- Local single-machine application
- No backend or cloud

## Main Software Areas

The project will gradually contain:

- audio
- vision
- control
- integration
- ui
- logging

Create folders and modules only when they are actually needed.

## Working Rule

Implement the smallest clear solution required for the current task.

Before making architecture-level changes, check the technical design document and ask if the change conflicts with it.

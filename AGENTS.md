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
- complex CI/CD or deployment infrastructure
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

Before changing the approved system or hardware architecture, check the technical
design document and discuss the proposed change with the user.

## Agent Autonomy

Within the current milestone, act as the primary software engineer.

Inspect the existing implementation and make reasonable implementation-level
decisions autonomously. You may create or refactor modules, tests, configuration,
interfaces, and small supporting utilities when they improve the milestone.

Do not ask for approval for routine decisions such as file organization,
function/class structure, internal APIs, test structure, or small refactors.

Validate your implementation, investigate failures, and fix problems before
reporting completion.

Discuss before making changes that:

- alter the approved system or hardware architecture
- introduce a major framework, service, platform, or significant dependency
- change the research questions or experiment methodology
- require physical measurements or calibration results that are not available

If a decision would rely on an invented measurement, discuss what needs to be
measured instead. Never present assumptions as physical measurements or results.

Prefer completing a coherent engineering milestone over making isolated
micro-edits.

## Git and CI

Do not perform Git commits, pushes, merges, rebases, or other history-changing
operations unless explicitly requested by the user.

Keep main in a working state.

A single lightweight CI workflow for hardware-independent automated checks is
allowed. Use Ubuntu, Python 3.12, CPU-only PyTorch, and only the dependencies
needed by those checks.

CI must not depend on:

- NVIDIA GPU availability
- physical cameras, microphones, serial devices, or pan-tilt hardware
- model-weight downloads
- external services
- prepared model/media fixtures or generated experiment outputs

Keep real-inference and hardware checks explicitly opt-in; normal CI must skip
them. Self-contained tests may create small temporary fixtures during execution.

Do not add matrices, deployment steps, coverage services, or complex CI/CD
infrastructure unless explicitly requested.

## Research Design Authority

For system and hardware architecture, follow:
`docs/akustik_gorsel_takip_teknik_tasarim_v1_2.docx`

For research questions, experimental strategies, calibration/evaluation
separation, metrics and research claims, follow:
`docs/research-design.md`

When an older research-specific detail in technical design v1.2 conflicts with
`docs/research-design.md`, the research-design document takes precedence.

The research-design document does not override system or hardware architecture
decisions in technical design v1.2.

# ME556-Final-Project
Vision-Guided Robotic Pick-and-Place System
# ME556 Final Project – Vision-Guided Robotic Pick-and-Place System

## Project Overview

The objective of this project was to develop a robotic system capable of automatically detecting, retrieving, and placing 3D-printed components from a Bambu Lab P1S printer using a Hiwonder LeArm robotic arm.

The system was developed in Python and integrates computer vision, kinematics, collision detection, trajectory planning, and physical robot control.

## Hardware

- Hiwonder LeArm robotic arm
- Bambu Lab P1S 3D printer
- iPhone overhead camera
- MacBook
- Three colored 3D-printed components

## System Functionality

- Intrinsic and extrinsic camera calibration
- Color segmentation and model-based object detection
- Object position and orientation estimation
- Forward and inverse kinematics
- Grasp and trajectory planning
- Collision detection for the robotic arm and carried object
- Serial communication and servo control
- Automatic pick-and-place execution

## Implementation

The system identifies the colored components using an overhead camera and transforms their positions from image coordinates into robot coordinates. Inverse kinematics is used to determine the grasp configuration, while collision detection is used to evaluate the planned movements.

The final implementation combines analytical motion planning with experimentally verified extraction movements to navigate the confined workspace of the printer.

## Repository Contents

This repository contains the Python scripts, camera calibration files, experimental data, saved trajectories, and supporting files developed throughout the project.

## Execution

The main program was developed and executed locally using Python and Visual Studio Code. Physical execution requires the robotic arm, calibrated camera, and corresponding hardware configuration.

The main script supports trajectory planning, supervised execution, and automatic operation.

## Results and Limitations

The system successfully demonstrated automatic detection, retrieval, and placement of three colored components. The primary limitations include physical servo positioning accuracy, restricted workspace, and the absence of gripper force feedback.

## Video Demonstration

https://www.youtube.com/watch?v=qqpK1FUVzwA

## Course

ME556 – Robotics Final Project, Fall 2026

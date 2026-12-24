# scara-chess

# 3-DOF RRP SCARA Chess Robot

A compact desktop 3-DOF RRP SCARA robot designed to play online chess on a physical board. Currently in progress. This repository contains the Python kinematics, trajectory generation, and dynamic actuator sizing simulation.

![SCARA Capture Simulation](e4xd5.gif)

## What It Does
- Closed-form analytical inverse kinematics and Modified DH forward kinematics
- Full workspace sweep across all 64 board squares and the 2x8 graveyard
- 5th-order minimum-jerk trajectories for both standard moves and captures
- Dynamic torque and Z-axis force sizing for actuator selection
- 3D animation with live joint angle, velocity, and torque plots

## How to Run
Install dependencies:
pip install -r requirements.txt

Run the simulation:
python rrp_scara_chess_sim.py

Edit the configuration block at the top of the script to change MODE, MOVE_FROM, MOVE_TO, or SAVE_GIF.

## Hardware Direction
- XY joints: NEMA 17 steppers with GT2 belts
- Z-axis: T8 leadscrew quill
- Gripper: MG90S servo

## Status
- Done: Workspace verification, IK/FK, trajectory generation, and torque sizing simulation
- Next: CAD, 3D printing, electronics, and firmware

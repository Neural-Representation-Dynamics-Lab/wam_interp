# Arm B scene check, 11-29 16:00 KST

Question: can the unperturbed libero_10 scene take the source rollouts' simulator states as they are, so that the
arm B future can be rendered from the same source states as arm A without the shift?

Variants: the 25 of the 49 with a visual shift, Background Textures 10, Light Conditions 10, Sensor Noise 5.
Script check_scenes.py, results scene_check.json, frames in frames/<variant>.png (rows: end of warm-up, middle,
last source state; columns: variant agentview and wrist, original agentview and wrist).

How the variants are built (LIBERO-Plus): Background Textures and Light Conditions use the original BDDL with only
the problem name changed, which selects a different scene XML (table and background textures, or lights). Sensor
Noise variants open the original BDDL with the default camera and robot and add the noise to the agentview image
in the wrapper's step and reset. All 25 use the original task's initial-state file.

Results, all 25 variants:
- Physics: bodies, joints, collision geoms, DOF damping, armature and friction loss, actuator gears and options are
  identical between the variant and the original scene.
- Every source state set in both scenes gives identical end-effector, gripper and object positions (difference 0).
- Replaying the source actions from the same initial state reproduces the recorded states bitwise in both scenes,
  so the two replays are also identical. (A first version reset the scene twice before replaying and diverged
  from the recording at step 86 in both scenes alike; with one reset, as in the runner, there is no difference.)
- Frames, looked at for 10, 1652, 2318 and 2456: the original scene shows the same arm and object configuration
  with the original table, background and lighting. For 1652 (Sensor Noise) the variant scene rendered without
  noise looks the same as the original.

So for these 25 variants arm B can use the arm A sources and matching unchanged, rendering the future in the
original scene without sensor noise. Language Instructions (2 variants) have no visual shift. Camera Viewpoints,
Objects Layout and Robot Initial States (22 variants) get scripted motion.

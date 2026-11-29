"""Task 3: put the three objects in the box one after another: box -> santa -> lighthouse.

    just run-task3                                 # real run on the arm, start with the arm at HOME
    just run-task3 --stages santa,lighthouse       # only some objects, in this order
    just run-task3 --stage lighthouse=outputs/pulled/pick_lighthouse_all_act   # swap one object's policy
    just run-task3 --n-action-steps 25             # re-plan every 25 steps (0.8 s) instead of every 100
    just run-task3 --ensemble                      # re-plan every step and blend (temporal ensembling)
    just run-task3 --replay pick_box_00:0,pick_santa_00:0,pick_lighthouse_00:0   # offline test, arm not used

Same orchestrator as `just run-all` (orchestrate.py): one process, arm connected once, the three policies
kept in memory. Each stage runs until the arm has left HOME, come back within 10° and stayed there 1 s
(or its time limit), then a scripted move puts the arm exactly back at HOME. There is no camera check.

Ctrl-C once: stop, move back to HOME, release the arm. Ctrl-C twice: release the arm immediately.
Edit STAGES below to point at other policies.
"""

from __future__ import annotations

from orchestrate import Stage, main

# returns_home / max_seconds come from the local recordings (pick_box_00/01, pick_santa_00,
# pick_lighthouse_00/01): most episodes end within 10-15° of their first pose, and nearly all of them pause
# for 1 s somewhere mid-task, so "arm still anywhere" (returns_home=False) would end a stage mid-grasp.
# max_seconds = about 1.5x the longest local episode (box 26.5 s, santa 34.2 s, lighthouse 53.2 s).
# --- edit here -------------------------------------------------------------------------------
STAGES = [
    Stage("box", "outputs/pulled/pick_box_dagger2_act", "pick the little box and place it in the big box", 40,
          tower=None),
    Stage("santa", "outputs/pulled/pick_santa_dagger2_act", "pick santa claus and place it in the box", 50,
          tower=None),
    Stage("lighthouse", "outputs/pulled/pick_lighthouse_dagger2_act", "pick the lighthouse and place it in the box",
          80, tower=None),
]
# -----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    main(STAGES, __doc__)

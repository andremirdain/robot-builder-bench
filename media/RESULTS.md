# Scripted runs: the reference and one deliberate failure per rule

Made by `python -m wetlab_bench demo --out media` (seed 0). Each clip shows the checklist live; a red banner marks the moment a rule breaks.
The rule monitor decides what failed, not the script: a variant only changes what the robot does.

| Clip | What the robot does | Rules broken (when, what the monitor saw) | In the dish | Open |
|---|---|---|---|---|
| [pass](pass.mp4) | Reference run: every rule kept | none: plate accepted | 21.9 mL | 4.6 s |
| [slow](slow.mp4) | Lid left off too long | **dish open 5 s at most** at 11.4 s: the dish had been open for 5 s and the lid was still off | 21.9 mL | 7.6 s |
| [far_from_flame](far_from_flame.mp4) | Working away from the flame | **open dish within 10 cm of flame** at 6.4 s: the dish was opened 20 cm from the flame<br>**pour within 10 cm of flame** at 7.4 s: agar was poured 21 cm from the flame | 21.9 mL | 4.6 s |
| [lid_on_bench](lid_on_bench.mp4) | Lid put down on the bench | **dish open 5 s at most** at 11.4 s: the dish had been open for 5 s and the lid was still off<br>**lid never put down** at 7.6 s: the lid was put down on the bench | 21.9 mL | 7.3 s |
| [lid_tilted](lid_tilted.mp4) | Lid turned on its side | **lid inside faces down** at 7.7 s: the lid was tilted 46 degrees | 21.9 mL | 5.0 s |
| [overfill](overfill.mp4) | Too much agar | **dish open 5 s at most** at 11.4 s: the dish had been open for 5 s and the lid was still off<br>**15 to 25 mL in the dish** at 25.5 s: the dish holds 30.7 mL | 30.7 mL | 5.5 s |
| [underfill](underfill.mp4) | Too little agar | **15 to 25 mL in the dish** at 23.4 s: the dish holds 8.9 mL<br>**agar covers the floor** at 23.4 s: agar covers 43% of the floor | 8.9 mL | 3.4 s |
| [miss](miss.mp4) | Poured beside the dish | **pour within 10 cm of flame** at 7.4 s: agar was poured 11 cm from the flame<br>**15 to 25 mL in the dish** at 24.9 s: the dish holds 0.0 mL<br>**agar covers the floor** at 24.9 s: agar covers 0% of the floor<br>**under 3 mL spilled** at 24.9 s: 24.0 mL was spilled | 0.0 mL | 4.8 s |
| [no_lid](no_lid.mp4) | Lid never put back | **dish open 5 s at most** at 11.4 s: the dish had been open for 5 s and the lid was still off<br>**plate ends closed, at rest** at 26.0 s: the lid is not on the dish | 21.9 mL | 19.6 s |
| [bump](bump.mp4) | Flask set down against the dish | **flask never touches dish** at 14.6 s: the flask touched the dish lid<br>**flask back on the bench** at 24.7 s: the flask is not standing on the bench | 21.9 mL | 4.6 s |
| [hold_flask](hold_flask.mp4) | Flask never put down | **flask back on the bench** at 23.2 s: the flask is not standing on the bench | 21.9 mL | 4.6 s |
| [cold](cold.mp4) | Agar poured too cold | **poured at 45 to 60 C** at 24.7 s: the agar was poured at 41 C | 21.9 mL | 4.7 s |
| [crush](crush.mp4) | Lid gripped too hard | **nothing broken** at 1.6 s: the gripper squeezed the lid with 19 N and cracked it | 21.9 mL | 4.6 s |

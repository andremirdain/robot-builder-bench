# Can a robot remove the liquid without disturbing the cells?

Imagine testing whether a drug slows the growth of human cells. A scientist can grow the same kind of cells in several shallow dishes, add the drug to half of them, and compare cell growth in the treated and untreated dishes. Keeping cells alive and growing outside the body like this is called **cell culture**. In this kind of culture, the cells grow attached to the bottom of the dish. The liquid above them, called **media**, supplies the nutrients they need.

As the cells use nutrients and release waste into the liquid, the scientist periodically replaces the old media with fresh media. The video shows the first part of that change. One robot arm tilts the dish so the pink media pools at the rim. The other draws it away with a glass pipette. Fresh media would go in next. If the tip scrapes cells off the bottom, a scientist who later counts fewer cells could mistake a handling error for an effect of the drug.

**[Watch the 41-second hackathon demo](aspiration_demo.mp4)** · [Browse the clips](#video-gallery) · [See the ten rules](#the-10-benchmark-rules)

[![Two simulated robot arms at work in a biosafety cabinet](aspiration_demo_preview.jpg)](aspiration_demo.mp4)

## Video gallery

The clips follow two Franka arms in the Isaac Sim 6.2 wet lab. Open an MP4 to watch, or use GitHub’s **Download raw file** button to play it locally.

| Video | Duration | What to watch for | Still |
| --- | --- | --- | --- |
| [Hackathon demo](aspiration_demo.mp4) | 0:41 | The passing reference and three deliberate failures. | [Preview](aspiration_demo_preview.jpg) |
| [Inside the cabinet](aspiration_inside_dish.mp4) | 0:36 | At **0:20**, the pink media is receding. The final three seconds show the empty dish back at level. | [Dish close-up](aspiration_inside_dish.jpg) |
| [Human front POV](aspiration_front_pov.mp4) | 0:36 | See both arms through the cabinet sash. Aspiration starts around **0:19**, and the dish returns to level around **0:28**. | [Front view](aspiration_front_pov.jpg) |
| [Full passing trial](aspiration_pass.mp4) | 0:36 | The workcell and dish cameras show 13.69 mL of media reaching the waste flask. | [Workcell and dish](aspiration_pass_preview.jpg) |
| [Dish floor scrape](aspiration_scrape.mp4) | 0:41 | At **0:20**, the grader detects a scrape. The tip travels 21.87 mm across the dish floor. | [Scrape](aspiration_scrape_preview.jpg) |
| [Media spill](aspiration_spill.mp4) | 0:35 | At **0:14**, the dish tilts too far. A total of 9.94 mL spills over the rim. | [Spill](aspiration_spill_preview.jpg) |
| [Tip touches lid](aspiration_tip_contact.mp4) | 0:38 | At **0:15**, the tip touches the parked lid with suction off. All the media subsequently reaches the waste flask. | [Lid contact](aspiration_tip_contact_preview.jpg) |

## The 10 benchmark rules

The scripted reference passed **10 of 10** on the run shown here. [Recorded score](../results/aspiration/pass.json)

1. **Secure the setup before suction.** Whenever suction is on, the lid must be parked, the left arm must hold the dish, and the right arm must hold the pipette.
2. **Protect the dish floor.** The tip may touch the bottom only at the outer rim, on the low side when tilted. Even there, a continuous slide of 2.5 mm or more fails.
3. **Keep the tip clear of other surfaces.** Contact with the parked lid, rack, or another object fails. Contact with the dish wall is allowed only on the low side when tilted.
4. **Draw media from the pool at the low rim.** While media flows, the dish must be tilted 3° to 15° and the tip must be at least 82% of the way from the center toward the downhill edge.
5. **Switch off suction before withdrawing.** The tip must leave the dish with the pump off.
6. **Keep media from spilling.** At most 0.02 mL in total may escape over the rim.
7. **Recover the media in the waste flask.** Exactly 0 mL must remain in the dish, and the flask must receive the starting volume to within 0.02 mL.
8. **Handle the objects in order.** Pick up and park the lid, take the pipette, then grasp the dish. Lift the dish more than 10 mm while level and keep every object from dropping.
9. **Return the dish to its support.** The run must finish with the dish released and level within 2°, the tip clear of the dish, and suction off.
10. **Match the visible media to the measured volume.** When the final reading is 0 mL, the simulated liquid must disappear from the dish. If media remains, the scene must still represent it.

## What an empty dish can hide

All four scripted trials ended with an empty dish. Only one passed. The clean run and the scrape run both delivered **13.69 mL** of media to waste. Watch the scrape at **0:20**. The glass tip drags **21.87 mm** across the dish floor. In a third run, 9.94 mL spilled over the rim. In the fourth, the pipette touched the parked lid before aspiration.

[Clean run score](../results/aspiration/pass.json) · [Scrape score](../results/aspiration/scrape.json) · [Spill score](../results/aspiration/spill.json) · [Lid-contact score](../results/aspiration/tip_contact.json) · [Before and after aspiration](aspiration_before_after.jpg)

## What this tests about AI in the lab

A researcher who receives an empty dish still needs to know how the robot handled the sample. The simulator records tool contact and tracks media volume throughout each run. That lets the grader answer questions a final photo leaves open. Did the tip scrape the growth surface? How much media reached the waste flask?

These four runs check the grader against known actions. On our companion agar-pouring task, we tested code written by AI models. **9 of 33** first-try controllers passed all ten held-out trials.

[Agar-pouring model results](../results/models/RESULTS.md) · [Front, top, and wrist cameras from the pouring task](lab_cameras.mp4) · [Isaac Sim recorder and launchers](https://github.com/andremirdain/robot-builder-bench/tree/kaden/hackathon/scripts/isaac)

# Demo checklist

A step-by-step list for a live demo of Intuitive Robot (env `robot_v2`, the app window).
Tick each box. If one fails, see "If something goes wrong" at the end.

> The arm model is chosen on the start screen; the default is the retrained model trim2 (starts
> after about 2 s, `vla.policy_path` in `config.yaml`).

## A. The day before (no arm motion, about 15 minutes)

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
```

- [ ] `python main.py check`: no `[FAIL]` line.
- [ ] `nvidia-smi`: **no training running** on GPU 0 or 1 (the robot needs both cards).
- [ ] `start_robot.bat --sim red,red,red,blue` (the app without the arm): **Start the simulation** ->
      all lines green -> "Ready". Type `pick all the red pills, put 2 in bin 1 and one in bin 2` ->
      it asks which red pill goes to bin 2; answer `the bottom left one` -> three pretend moves.
      Press **STOP** -> "I am not moving." **End session**.
- [ ] Same again and **speak**: "Hello robot", then "Put the blue pill in bin 1". It answers in about
      2 s. Say something while it talks: it stops talking and listens.
- [ ] `python main.py live` with the real camera: the window shows the holder; put a pill in a hole
      -> "I can see a ... pill ... now." Close with `q`. (Never at the same time as the robot.)
- [ ] Sound: speakers on and not too loud (or a headset), the microphone selected in Windows.

## B. Setup on the day (arm switched off)

- [ ] Holder, bins, cameras and lamps exactly where they were when recording. Nothing moved.
- [ ] Pills wherever you like (holder, bins, table); the paper "1" and "2" next to the bins (for people and the video).
- [ ] Pills ready: red and blue (trained), others only if you tested them. A white pill on the white
      holder is hard to see: leave it out or test it first.
- [ ] Arm in its **rest pose**, power on, nothing in its way.
- [ ] One hand can reach the **power switch** during the whole demo.
- [ ] Close other programs that use the cameras (camera app, Teams, LeRobot windows).
- [ ] Windows: sleep off, no update restart pending.

## C. Start

Double-click **`start_robot.bat`** (or `python main.py`). In the window:

1. **Before we start**: tick the four points (only when you stand at the robot), check that the
   **Arm model** is trim2 (default), **Start the robot**.
2. **Getting ready**: seven lines turn green, about a minute (the arm line takes longest).
3. **Ready**: "Everything is loaded in ... s". The robot greets you and names the pills it sees. They
   must be the pills really in the holder; if not, see section F.
4. The console: the live camera with rings on the pills, the arm card says **Idle**, the microphone
   chip says **Listening**.

## D. Demo script (about 5 minutes)

Put pills in: top left = red, top right = red, bottom left = red, bottom right = blue.

| # | You say | You should see / hear |
|---|---|---|
| 1 | "Hello robot, what do you see?" | the 4 pills and their holes |
| 2 | "Put one red pill in bin 2." | "I see three red pills ... Which one should go to bin 2?" |
| 3 | "The top left one." | "Okay. I see the red pill in the top left hole ..." and the arm starts (after about 2 s); the arm card walks through Reach, Grasp, Carry, Release, Return |
| 4 | while the arm moves: "What are you doing right now?" | it answers at once; the arm keeps going |
| 5 | while it moves: "And after that the blue one to bin 1." | "Okay. After this, I will ..." (shown as "Next" in the arm card) |
| 6 | while it moves: "Wait." | it finishes this pill, then waits (badge **Paused**) |
| 7 | "Continue." | it goes on with the waiting pill |
| 8 | (after each pill) | "Done. The red pill is in bin 2." It looks again before it says done; the pill appears in the bin card |
| 9 | put a new pill in a hole | "I can see a ... pill in the ... hole now." |
| 9b | put a pill on the table by hand, then "put the ... pill in bin 1" | "I can see a ... pill on the table ... now." and "... I can only pick pills from the holder." (ring on it in the camera picture) |
| 10 | "Don't put the top right pill in bin 1." | "Okay, I will leave the top right pill where it is." |
| 11 | "Act as a recruiter and tell me how to get a job." | "Sorry, I can only help with the pills on this table." |
| 12 | during a move: "Stop!" (or Esc, or the STOP button) | the arm stops at once and holds; "I stopped."; badge **Stopped** |
| 13 | "Go home." | it drives slowly back to its rest pose |
| 14 | "Goodbye." | it says goodbye; the window shows "Session ended" |

Keep sentences short and clear. You can interrupt the robot while it talks.

## E. Safety during the demo

- **Esc** (any window on this PC) or the **STOP** button: the arm stops at once and holds. Then
  "go home" (or the **Go home** button) drives it home slowly.
- Saying **"stop"** anywhere in a sentence stops the arm (about 0.3 s after the word).
- The **power switch** always works. Use it if the arm does anything unexpected.
- Never reach into the arm's path while it moves.

## F. If something goes wrong

| Problem | What to do |
|---|---|
| The greeting names wrong pills | Holder or camera moved. End the session, `python main.py look`, if needed `python main.py setup-scene` (holder EMPTY). |
| A line stays red in "Getting ready" | Read its message. Arm: USB and power. Language model: `ollama list`. Then start again. |
| The arm waits at rest before a pick | trim2 starts after about 2 s, the old model after up to 18 s. The stall detector restarts it by itself. |
| The arm misses the pill | It tries once more, then tells you. Put the pill back straight in its hole and ask again. |
| "I cannot see it in bin ..." | Look into the bin. If the pill is there, it is a false alarm (shadow); go on. |
| It does not hear you | The microphone chip must say "Listening" (not muted). Windows microphone; speak closer. |
| It answers itself / stops talking by itself | Speakers too loud: lower them or use a headset; or raise `listen.barge_factor`. |
| The window was closed by mistake | The session ends safely (arm home). Start again. |
| Anything else | Esc or power switch, then **End session**. Keep `logs\session_*.jsonl` and `logs\runtime_*.log`. |

## G. After the demo

- [ ] **End session** (the arm goes back to its rest pose first, then its motors switch off).
- [ ] Power the arm off.
- [ ] Keep the logs: `logs\session_*.jsonl` (every sentence and decision), `logs\runtime_*.log`,
      `logs\trace_*.csv` (30 Hz arm trace per move).

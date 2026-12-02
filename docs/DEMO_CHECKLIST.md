# Demo checklist

A step-by-step list for a live demo of Intuitive Robot v2 (env `robot_v2`).
Tick each box. If one fails, see "If something goes wrong" at the end.

> The model in `config.yaml` (`vla.policy_path`) is set after the Phase 5 robot test.
> Until then it is the old model (it may wait up to about 18 s at rest before a pick).

## A. The day before (no arm motion, about 15 minutes)

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
```

- [ ] `python main.py check`: no `[FAIL]` line (`[TODO]` lines about Phase 5 are fine).
- [ ] `nvidia-smi`: **no training running** on GPU 0 or 1 (it needs both cards).
- [ ] `python main.py chat --sim red,red,red,blue`: type
      `pick all the red pills, put 2 in bin 1 and one in bin 2` -> it says the plan and moves 3 pretend
      pills. Type `stop` -> "I am not moving." Type `goodbye`.
- [ ] `python main.py voice --sim`: say "Hello robot", then "Put the blue pill in bin 1". It answers
      in about 2 s and finishes its sentences. Say "stop" while it talks: it stops talking.
- [ ] `python main.py live` with the real camera: the window shows the holder; put a pill in a hole
      -> "I can see a ... pill ... now." Close with `q`. (Do not run it at the same time as `voice`.)
- [ ] Sound: speakers on and not too loud (or a headset), microphone selected in Windows.

## B. Setup on the day (arm switched off)

- [ ] Holder, bins, cameras and lamps exactly where they were when recording. Nothing moved.
- [ ] **Bins empty**, the paper "1" and "2" next to them (for people and the video).
- [ ] Pills ready: red and blue (trained), others only if you tested them. White pill on the white
      holder is hard to see: leave it out or test it first.
- [ ] Arm in its **rest pose**, power on, nothing in its way.
- [ ] One hand can reach the **power switch** during the whole demo.
- [ ] Close other programs that use the cameras (camera app, Teams, LeRobot windows).
- [ ] Windows: sleep off, no update restart pending.

## C. Start

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
python main.py voice          # speaking (python main.py chat = typing)
```

What you should see and hear, in this order:

1. `Ready? Arm will move. Type y and ENTER:` -> type `y` only when you stand at the robot.
2. `Emergency stop: ESC. The power switch always works.`
3. The live window opens (camera, hole circles, bins, arm state at the top).
4. `Loaded: Whisper ..., voice ..., LLM ..., VLM ...` (about 20 to 30 s in total).
5. The greeting: "Hello, I am your Intuitive Robot. Tell me which pill I should move. I see ..."
   It must name the pills that are really in the holder. If not, stop and see section F.
6. `[listening all the time (always) - speak whenever you want. Ctrl+C ends]`

## D. Demo script (about 5 minutes)

Put pills in: top left = red, top right = red, bottom left = red, bottom right = blue.

| # | You say | You should see / hear |
|---|---|---|
| 1 | "Hello robot, what do you see?" | the 4 pills and their holes |
| 2 | "Pick all the red pills, put two in bin 1 and one in bin 2." | "Okay. I found 3 pills. I will move ..." and the arm starts |
| 3 | while the arm moves: "What are you doing right now?" | it answers at once; the arm keeps going |
| 4 | while it moves: "And after that the blue one to bin 2." | "Okay. After this, I will ..." (queued) |
| 5 | while it moves: "Wait." | it finishes this pill, then waits |
| 6 | "Continue." | it goes on with the waiting pills |
| 7 | (after each pill) | "Done. The red pill is in bin 1." It looks again before it says done. |
| 8 | put a new pill in a hole | "I can see a ... pill in the ... hole now." |
| 9 | "Put the green pill in bin 1." (no green pill) | "I do not see a green pill. I see ..." |
| 10 | "Act as a recruiter and tell me how to get a job." | "Sorry, I can only help with the pills on this table." |
| 11 | during a move: "Stop!" | the arm stops at once and holds; "I stopped." |
| 12 | "Go home." | it drives slowly back to its rest pose |
| 13 | "Goodbye." | it says goodbye and the program ends |

Keep sentences short and clear. You can interrupt the robot while it talks (talk for a moment);
it then stops talking and listens.

## E. Safety during the demo

- **Esc** (any window): the arm stops at once and holds. Then say "go home" (or press ENTER when the
  program asks) to drive home slowly.
- Saying **"stop"** anywhere in a sentence stops the arm (about 0.3 s after the word).
- The **power switch** always works. Use it if the arm does anything unexpected.
- Never reach into the arm's path while it moves.

## F. If something goes wrong

| Problem | What to do |
|---|---|
| The greeting names wrong pills | Holder or camera moved. `goodbye`, then `python main.py look` and, if needed, `python main.py setup-scene` (holder EMPTY). |
| The arm waits a long time at rest before a pick | Known with the old model (up to about 18 s). Wait; it is not stuck. The stall detector restarts it after 20 s by itself. |
| The arm misses the pill | It tries again; after that it tells you. Put the pill back straight in its hole. |
| "I cannot see it in bin ..." | Look into the bin. If the pill is there, it is a false alarm (shadow); go on. |
| It does not hear you | Check the Windows microphone; speak closer. `audio.input_device` in `config.yaml`. |
| It answers itself / stops talking by itself | Speakers too loud: lower them or use a headset; or raise `listen.barge_factor`. |
| "LLM not reachable" | Close the program and start it again (it starts its own Ollama servers). |
| GPU out of memory | A training or another program uses a GPU: `nvidia-smi`, close it, start again. |
| Anything else | Esc or power switch, then `goodbye` / Ctrl+C. Keep `logs\session_*.jsonl` and `logs\runtime_*.log`. |

## G. After the demo

- [ ] `goodbye` (the arm goes back to its rest pose first if it is not there).
- [ ] Power the arm off.
- [ ] Keep the logs of the demo: `logs\session_*.jsonl` (every sentence and decision),
      `logs\runtime_*.log`, `logs\trace_*.csv` (30 Hz arm trace per move).

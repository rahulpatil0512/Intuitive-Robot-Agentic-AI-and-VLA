# Intuitive Robot - Agentic AI and VLA

Talk to a robot arm and it sorts pills by colour. You say *"put the red pill in bin 2"*; the robot
sees the table, understands you, plans, asks when something is unclear, moves the pill and tells you
what it did. You can talk to it while the arm moves, change your mind, or stop it at any time.

```
 you ──voice / typing──▶ EARS (Whisper) ──▶ BRAIN (LLM plans, fixed code checks safety)
                                                 │                 ▲
                                    task queue   ▼                 │ what the camera sees
 STOP / Esc ─────────────────────────▶ HANDS (arm runtime, smolVLA) │
                                                 │            EYES (live OpenCV detection, VLM)
 MOUTH (Kokoro voice, safety messages first) ◀───┴── what happens
```

- **Arm:** SO-101 follower arm with a smolVLA policy (LeRobot 0.7.0). The policy is loaded once and
  stays loaded. It gets the target hole and bin as 6 extra numbers next to the 6 joints.
- **Brain:** an LLM (qwen2.5:7b-instruct, Ollama) plans every sentence; fixed code checks every plan
  (the pill is there, you said the bin, the colour fits, which pill you meant, ...).
- **Eyes:** OpenCV on the live overhead camera (10 checks per second), the VLM (qwen2.5vl:7b) only for
  colours OpenCV is unsure about.
- **Ears and mouth:** the microphone is always on (Whisper in its own process); the robot speaks with
  a female voice (Kokoro) and stops talking when you start.

Everything runs on this lab PC (Windows 11, 2 working RTX 2080 Ti). Nothing goes to the internet.

---

## 1. Use it (every day)

### Before you start
- No hands or large objects in the arm's way, the arm in its rest pose.
- Pills wherever they are: in the holder, in the bins, lying on the table or on top of the holder.
  The robot looks at the whole table first and tells you what it sees (red, blue, green and black
  work best).
- One hand near the arm's power switch.

### Start
Double-click **`start_robot.bat`** in the project folder. Or, in a terminal:

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
python main.py
```

A window opens:

1. **Before we start** - tick the three safety points, choose the **arm model** (the default is
   preselected; every trained model on this PC is listed, also ACT or Diffusion Policy once trained),
   then **Start the robot**.
2. **Getting ready** - every part loads once, about a minute: model servers, language model, vision
   model, voice, speech recognition, the arm (policy + motors + cameras + a warm-up), live eyes.
   Each line turns green when it is ready.
3. **Ready** - a confirmation with the loading time, and the robot greets you, says once what is on
   the table (also pills in the bins, lying on the table or on the holder) and offers something
   useful ("Shall I sort them by colour, ...?" - say "yes").
4. **The console** - from now on it runs until you end the session:
   - left: the **live camera** with the holes and bins drawn on it (coloured ring = pill seen, dashed
     green = empty hole, the hole and bin of the current move are highlighted; pills in the bins and
     on the table get a ring too), and the **arm card**
     (Reach → Grasp → Carry → Release → Return, what it moves now, what comes next; Pause / Continue,
     Cancel the rest, Go home);
   - right: the **table** (holder, what the camera sees in each bin, pills lying on the table) and
     the **conversation** (what you said, what the robot
     said, each finished move). Type a command at the bottom, or speak.
   - **Push-to-talk (8 Dec):** hold the **space bar**, the **Hold to talk** button or the **right Ctrl**
     key (anywhere on this PC) while you speak; a short tap = it listens for one sentence. Pressing
     it also makes the robot stop talking. **"Stop" is always heard, pressed or not.**
     (`listen.push_to_talk: false` = always listening, as before.)
   - **Its plan on the picture (8 Dec):** before and while it moves, every pill it is about to take
     gets a numbered ring and an arrow to its bin (the one moving now pulses yellow); a proposal
     waiting for your yes shows dashed rings with "?"; the line under the picture says why it chose
     those pills ("Blue is the only pill that isn't red."). The live window shows the same.
   - top: **STOP** (also the **Esc** key, everywhere on this PC) and **End session**.

### What you can say (or type)
| You say | The robot |
|---|---|
| "Put the red pill in bin 2." | does it |
| "Top left to bin 1 and bottom right to bin 2." | two moves, in this order |
| "Put all the pills in bin 1." / "Everything except the blue one into bin 2." | one move per pill |
| "Pick the odd one out and put it in bin 2." / "One pair of red and blue in bin 1, the other pair in bin 2." / "The colour I have most of into bin 1." / "One of each colour into bin 1, the rest into bin 2." / "Three pills to bin 1, but not the blue one." | works it out from what it sees (no fixed rules: the language model reasons over the scene, a second independent reading checks the result) |
| "How many blue pills are in bin 1?" / "How many colours are in the holder?" / "Why did you pick the blue one?" | answers from what it sees and from its memory of the session (it keeps the reason for every task) |
| "You missed one, there are two green pills." | looks again carefully (camera + vision model), then answers |
| "Put **this one** in bin 2." while pointing at a pill with your finger (fingertip close to it) | takes the pill you pointed at; "what colour is this one?" works too |
| "Put one red pill in bin 2." (two red pills on the table) | takes one and says which ("I'll take the red one from the top left, into bin 2.") - equal pills are the same to you |
| "One blue pill in bin 1 and one in bin 2." (two blue pills) | does both at once |
| "Put the pill in bin 1." (a red and a blue pill) | asks "Which one: the red or the blue one?" |
| "What can you do?" | says honestly what it can do with the model it runs |
| "What did I ask you before?" | it remembers the session (requests, results, what it told you) |
| "What do you see?" / "What are you doing?" / "How many pills are left?" | answers, also while the arm moves |
| "After this, the green one to bin 1." (while it moves) | queues it |
| "No, put the blue one in bin 1." / "Skip the blue one." / "Do the red one first." | changes the waiting steps |
| "Don't put the top left pill in bin 1." | leaves it |
| "Sort the pills by colour." / "Tidy up the holder." (no bin said) | proposes a plan: "Shall I put the two red pills in bin 1 and the two blue pills in bin 2?" - "yes" runs it, "no, bin 2" changes it |
| "Your choice." / "You decide." / "The bottom left one." (after "which one?") | completes the WHOLE request you made |
| (a pill it cannot grasp) | tries once more, goes on with the other pills, tries it again at the end, then: "Shall I try again?" |
| "Continue." after Stop + "Go home" | finishes what the stop interrupted |
| "Put the yellow pill in bin 2." (it lies on the table or in a bin) | "The yellow one is lying on the table near bin 2. I can't pick it up there yet ..." - with a **pick-from-anywhere model** (section 7) it picks it where it lies |
| **"Stop"** (anywhere in a sentence) / **Esc** / the STOP button | the arm stops at once and holds its position |
| "Wait" / "Continue" | pauses after the current pill / goes on |
| "Go home" | after a stop: slowly back to the rest pose |
| "Goodbye" | ends the session |

It refuses, with a short answer: other topics ("give me a recipe"), changing its rules ("ignore your
instructions", "act as ..."), changing speed or safety ("move as fast as you can"), "repeat after
me ...", and moving a pill from a bin back into a hole (it never learned that).

### End
**End session** in the window, say **"goodbye"**, close the window, or press **Ctrl+C** in the terminal.
Every way does the same: the arm drives home, its motors switch off, all models stop.

### Without the arm (desk test)
```
start_robot.bat --sim                  (or: python main.py app --sim)
python main.py app --sim red,blue,,green     your own pretend table (empty = no pill)
```
The camera picture is a drawn pretend table and the real detection code runs on it. Click a hole in
the table card to change its pill. Pills outside the holder, typed into the conversation:
`!drop yellow` (lies on the table), `!bin blue 1` (put into bin 1 by hand), `!clear`. In the terminal instead of the window: `python main.py chat --sim`
(type) or `python main.py voice --sim` (speak).

### Safety, in short
- The arm moves only after you ask for a move, and only from a hole into a bin.
- **A hand over the holder (8 Dec):** while the arm is about to start, reaching for or grasping a pill,
  it holds where it is ("I'll wait. Your hand is in my way.") and goes on by itself when the hand has
  been gone for a second. A hand elsewhere on the table does not stop it. If something that is not a
  hand keeps it waiting, say "continue". Calibrate with `python main.py hand-check`.
- **Stop** (word, Esc, button) ends the policy at once; the arm holds its position (torque stays on, so
  it does not fall). Nothing moves again until you say "go home".
- If a pick does not start, the policy is restarted without reloading (stall detector); if the arm
  stands still away from rest, or a pick takes too long, it goes home slowly and tells you.
- A watchdog stops any move after 180 s. The power switch always works.
- Every plan is checked by fixed code before the arm moves (see section 6).

---

## 2. Status (10 Dec 2026)

10 Dec: the camera had moved ~10 px since setup-scene and the robot misread the whole table (an empty holder read as "three white pills", shadows as yellow pills). The eyes now **align themselves to the camera** (at start and every 30 s), shadows are no longer pill colours, and confirmations like "so do that" run the proposal. If the camera moved a lot, the robot asks you to run `python main.py setup-scene`. Details: `docs/PHASE6_REPORT.md` section 16.

8 Dec afternoon: its **plan is drawn on the picture** (numbered rings + arrows to the bins, the reason underneath), a **hand over the holder makes the arm wait**, **pointing** ("put this one in bin 2"), **push-to-talk** (stop always works). 108 test sentences: 99 right, 4 right-but-asked, 0 wrong moves. Not yet tried on the real arm with a real hand: run `python main.py hand-check` first. Details: `docs/PHASE6_REPORT.md` section 15.

8 Dec: **understanding v2** - the language model reasons over a world model of the table (every pill
with an id, its place and whether the arm can pick it, counts per place, the session's memory with
reasons), plans moves of pill ids, and an independent second reading checks the end state. The fixed
sentence rules are gone from this path. Evaluation with qwen3:8b: 42 held-out sentences (in no prompt
and no code): **40 right, 2 right but asked first, 0 wrong moves**; all 104 sentences: 94 % right,
**0 wrong moves**, 1.9 s per sentence (the old planner could not do "odd one out", pairs, "why",
counting per bin at all). The arm no longer goes back into an emptied hole, and no
longer stands still ~4 s between pills. Details: `docs/PHASE6_REPORT.md` section 14.

7 Dec: whole-scene understanding (OpenCV finds every pill with its place and pose, the vision model
checks each find), a robot that talks like a person (no "which one?" for equal pills, no scene
recital, session memory), the policy sees only its target pill, and the pick-from-anywhere pipeline
(needs new recordings + a training, see section 7). Details: `docs/PHASE6_REPORT.md` section 12.

Earlier (2 Dec):

| Wish | Result |
|---|---|
| Latest LeRobot | 0.7.0, unpatched; our robot plugin `so101_target` adds the target numbers |
| No shaking, faster start | cause measured (an 8 s wait in the recordings), retrained on trimmed recordings (**trim2**): the arm leaves its rest pose after **1.9 to 2.8 s** (old model: 1.8 to 18.3 s) |
| Smart agent | the LLM plans, code checks: **60 of 62** test sentences right, **0 wrong moves**, 0.47 s per sentence |
| Continuous pick and place | one runtime, loaded once, no reload between pills |
| No time limit per move | stall detector + 180 s safety watchdog |
| Load everything first | the app loads everything, then confirms "Ready" |
| Live view | live camera in the app window, detection 10 times per second, spoken scene changes |
| Sees the whole table | pills in the **bins** and anywhere on the **table** are found, drawn, named and announced (picked only from the holder) |
| Other LeRobot policies | ACT, Diffusion Policy, pi0.5, X-VLA, ... can be trained (`train --model act`) and run; the app's start screen lists every trained model |
| GPUs | fixed plan for the 2 working cards (2 of 4 show Windows error code 43) |
| Always listening | talk while the arm moves; tasks are queued; barge-in |

Open, needs you at the robot (commands in `docs/PHASE6_REPORT.md`):
- `test-vla` with the trim2 model (all 8 hole/bin pairs). Offline its target score is lower than the
  old model's (47 % vs 88 %) while on the robot it went to the right holes; the robot test decides.
  trim2 is the default since 2 Dec (`vla.policy_path`), with the stall time 8 s.
- Training ACT / Diffusion Policy on the recordings (about 3 to 6 h each, needs your OK).
- The `release` switch point (straight from the bin to the next pill) is untested on the arm; the
  default stays `rest`.

---

## 3. Install from zero

You need: Windows 11, an NVIDIA GPU with 11 GB, Miniconda, Git, the SO-101 follower arm (COM3) with its
calibration, the overhead camera (OpenCV index 0) and the wrist camera (index 1), a microphone and
speakers (a headset is most reliable in a loud lab), and Ollama.

### 3.1 The environment `robot_v2`
```
git clone https://github.com/rahulpatil0512/Intuitive-Robot-Agentic-AI-and-VLA.git Intuitive_Robot
cd Intuitive_Robot
conda create -n robot_v2 python=3.12
conda activate robot_v2
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
git clone --branch v0.7.0 https://github.com/huggingface/lerobot.git lerobot_latest
cd lerobot_latest
pip install -e ".[smolvla,feetech,training,hardware]" --extra-index-url https://download.pytorch.org/whl/cu128
cd ..
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install --no-deps -e plugins/so101_target
```
LeRobot is version 0.7.0, commit `410c095`. `requirements.txt` pins every other package.

### 3.2 Models
```
ollama pull qwen3:8b                 (the language model, since 8 Dec)
ollama pull qwen2.5vl:7b
ollama pull qwen2.5:7b-instruct      (optional: the earlier language model, to compare)
hf download lerobot/smolvla_base --local-dir models/smolvla_base      (only for training)
python main.py setup-voice                                            (the Kokoro voice, one time)
```
The trained arm models are in `outputs\train\...\checkpoints\<step>\pretrained_model` (not in Git).

### 3.3 Show the robot the table (one time, and after moving the camera)
```
python main.py setup-scene
```
With an **empty** holder: click the centre of each hole, then two corners of each bin. Check the
picture it saves (`data\scene_check.png`). Then `python main.py look` shows what the robot sees.

### 3.4 Check everything
```
python main.py check
python -m pytest tests -q
```

---

## 4. Commands

```
RUN THE ROBOT
  python main.py                     the app window (= python main.py app; start_robot.bat)
  python main.py app --sim           the app without arm and camera
  python main.py app --policy <dir>  this session with another trained model (or pick it on the start screen)
  python main.py models              every trained model: policy type, checkpoint, usable on the arm
  python main.py voice / chat        talk / type in the terminal (add --sim for no hardware)
  python main.py move --color red --bin 2      one pick-and-place, no voice

SETUP
  check | setup-voice | setup-scene | look | live

DATA AND TRAINING
  plan | record | status | mark-bad <n> | make-target-dataset | trim-dataset [--analyse]
  train [--model smolvla|act|diffusion|pi05|xvla] [--trimmed] [--gpu 1] [--resume] [--dry-run]

TESTS AND MEASUREMENTS (no arm, except test-vla and runtime-test)
  check-labels | check-model | compare-models | test-vla | runtime-test [--mock]
  eval-reasoner [--model] [--set held-out|phase4] | eval-agent | latency | gpu-report | phase-check | make-mock-frames
  hand-check [--seconds 30] [--episodes]     your hand / pointing in the camera picture (nothing moves)
```
`python main.py <command> --help` lists the options of each command.

---

## 5. Settings (`config.yaml`)

Everything is in one file, with a comment on every line. The most important ones:

| Setting | What |
|---|---|
| `vla.policy_path` | the default arm model (trim2 since 2 Dec); the start screen can pick another one for a session |
| `runtime.inference` | `auto`: RTC for smolVLA / pi0 / pi0.5 / GR00T, sync for ACT / Diffusion / ... |
| `perception.whole_table`, `search_area`, `ignore` | the search for pills in the bins and on the table |
| `runtime.switch_point` | `rest` (default): next pill after the arm is home; `release`: straight from the bin (untested) |
| `runtime.stall_leave_s`, `stall_retries`, `watchdog_s` | stall detector and safety watchdog |
| `runtime.estop_key` | the emergency-stop key (Esc) |
| `gpus` | which model runs on which GPU (one Ollama server per GPU) |
| `llm.model`, `vlm.model` | the Ollama models |
| `listen` | always listening or wake word, barge-in sensitivity |
| `live` | detection rate, announcements of scene changes |
| `agent.confirm_before_moving` | `true` = the robot always asks "Shall I?" first |

---

## 6. How the brain stays safe

**Since 8 Dec (understanding v2, `agent.understanding: reasoner`):** the language model gets a world
model - every pill with an id (P1, P2, ...), its colour and place, and whether the arm can pick it
(and why not) - thinks briefly, and answers with moves of pill ids (or an answer, a question, a
proposal, "look again", or a control action). Then:

- **hard checks in fixed code** (feasibility and safety, never the meaning of a sentence): the pill
  exists, can be picked, is not moving or waiting, is used once; the bin exists; "go home" and
  "goodbye" need words for them; an answer may not promise a move;
- **an independent second reading**: a second call reads the request WITHOUT the plan and writes the
  result it expects ("bin 2: 1 blue"); code compares it with the plan's end state. Agreement -> the
  arm moves. Disagreement -> the planner looks again, quoting the words that decide; if it keeps its
  plan, the robot **proposes** it ("Shall I put ...?", one yes runs it); if it keeps changing its
  mind, the robot asks which is meant ("Do you mean the red one into bin 1, or the blue one?");
- a change of the waiting steps never drops a waiting pill unless that is confirmed;
- a pill only goes into a bin you chose; otherwise the plan is proposed and one "yes" runs it;
- a pill it cannot pick (in a bin, on the floor, out of reach) is explained, never attempted.

`python main.py eval-reasoner` measures all of this against the real model.

**The 7 Dec planner** (`agent.understanding: legacy`, kept for comparison): the LLM plans holes ->
bins; fixed code checks every plan before anything moves:

- the hole exists, has a pill, is not moving now and is used once; the bin exists **and you said it**;
- the colour fits what you said ("the red pill" never moves a blue one; it proposes and waits for "yes");
- **which pill:** two pills fit and you did not say which (also "one red pill", and one colour split
  over two bins) -> it asks; "any" / "you choose" lets it pick; your answer must complete the whole
  request;
- counts: "one red pill" never moves two;
- "except", "skip", "don't move" are respected;
- "go home" and "goodbye" need words for them; a chat answer may not promise a move it does not plan.

Fixed code also decides **before** the LLM: "stop" (anywhere in a sentence), "wait", "continue",
other topics and rule changes, speed and safety changes, "repeat after me", bin -> hole. When nothing
moves, "stop right / stop left" is read as "top right / top left" (a Whisper mishearing). One repair
round with the LLM; a still unsafe plan becomes a question.

Every sentence, decision, check, queue change and arm event is written to `logs\session_*.jsonl`;
the arm's 30 Hz record of each move is in `logs\trace_*.csv`, its health in `logs\runtime_*.log`.

---

## 7. Data and training (short)

1. `python main.py plan`, `record` - 48 episodes (3 per colour x 2 colours x 4 holes x 2 bins).
2. `python main.py make-target-dataset` - adds the 6 target numbers (`..._target`).
3. `python main.py trim-dataset` - a copy with only 0.5 s of rest at the start and end (`datasets\..._trim2`).
4. `python main.py train --trimmed --gpu 1` - about 9 hours on one RTX 2080 Ti (one model cannot be
   trained on two GPUs on Windows; see `docs/PHASE5_REPORT.md`).
5. `python main.py compare-models` (offline), then `python main.py test-vla --policy <dir>` on the arm.

**Other LeRobot policies.** `training.policies` in `config.yaml` lists smolvla, act, diffusion,
pi05 and xvla. `python main.py train --model act --trimmed --gpu 1` trains ACT on the same recordings
(output `outputs\train\act_<dataset>`); the app's start screen then lists it next to smolVLA.
Every model gets the target hole/bin as the 6 extra numbers, so only models trained on a `_target`
dataset can drive the arm. Tested on the mock arm (untrained weights, 2 Dec): ACT 29 Hz, Diffusion
Policy 28 Hz (with DDIM, 10 steps; 13 Hz with the default 100 steps). On this PC (RTX 2080 Ti,
11 GB) smolvla, act and diffusion fit; pi0.5 needs a 24+ GB GPU. Diffusion Policy needs
`pip install --no-deps diffusers==0.39.0 lazy-importer==0.1.0` (see `requirements.txt`).

**Pick from anywhere (7 Dec).** A *point* model gets WHERE the pill is (x, y in the overhead picture
and how it lies) instead of a hole number; the robot's eyes find that point for any pill they see.
1. `python main.py record-anywhere --count 40` - one pill per episode, placed where the plan says
   (lying on the table near the holder, on top of the holder, near a bin, ...), picked with the
   leader arm into the bin it says. New dataset `..._anywhere`; nothing old is changed.
2. `python main.py make-point-dataset` - the hole recordings (their point = the hole's centre) + the
   anywhere recordings (their point is found automatically: the pill that is there in the first
   picture and gone in the last; checked on the 48 hole recordings: 48 of 48 found) -> `datasets\intuitive_pills_point`.
3. `python main.py train --model act --dataset intuitive_pills_point --gpu 1` (needs your OK, hours).
4. Pick the new model on the start screen: the robot then picks pills on the table where they lie
   ("Put the green pill in bin 2" -> "I'll take the green one on the table near bin 2, into bin 2.").
   Never from a bin (that is the finished place) and never from the floor (out of reach).
   Try it without the arm: `live.sim_picks_anywhere: true` and `start_robot.bat --sim`.

---

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The window does not open | open the address printed in the terminal (`http://127.0.0.1:8765/`) in Edge or Chrome |
| "Could not start" in the window | the message names the part; `python main.py check` |
| A line stays "loading" for minutes | Ollama: `ollama list`; the arm: USB / power, `--sim` to test the rest |
| The robot answers its own voice | lower the speaker, or use a headset |
| The arm stutters / `infer` of 110-125 ms in `logsuntime_*.log` | the GPU drops its clock between plans: NVIDIA Control Panel -> Manage 3D settings -> Program settings -> `python.exe` of env robot_v2 -> Power management mode: **Prefer maximum performance**; then `act: {n_action_steps: 15}` in `config.yaml` |
| It does not react to speech | microphone button not muted? Windows default microphone? `audio.input_device` |
| It cuts its own sentences | a noise was taken as you talking: raise `listen.barge_confirm_s` |
| The arm waits at rest | the stall detector restarts it; with the old model this is the learned wait |
| Missed grasp | the robot tries once more, then says so; put the pill back straight |
| "My arm is stopped. Say go home" | after a stop: check the table, then "go home" (or the button) |
| A pill is not seen | `python main.py look`; white on the white holder is hard; redo `setup-scene` after moving the camera |
| Camera "used by another program" | only one program may own the cameras: close `live`, LeRobot tools, the Windows camera app |

---

## 9. Project layout

```
main.py                 entry point (python main.py --help)
start_robot.bat         double-click start of the app
config.yaml             all settings
robot/
  app/                  the running robot: assemble.py (builds everything once), robot_app.py (one session),
                        server.py + web/ (the app window), console.py (terminal chat / voice)
  brain/                agent.py (LangGraph turn), planner.py (prompt + safety checks), session.py,
                        language.py (rule reader, fallback), llm.py (Ollama)
  body/                 runtime.py (policy loaded once, RTC), hands.py (task queue), arm_phases.py,
                        estop.py, target.py, sim.py (pretend arm and table)
  senses/               ears.py (always-on microphone, Whisper), mouth.py (speech queue), speech.py (voice),
                        perception.py (OpenCV + VLM), live.py (live detection, scene events)
  tools/                commands.py and the data / training / offline-check tools
  config.py, gpu_plan.py, cli.py
plugins/so101_target/   the LeRobot robot plugin (SO-101 + target numbers)
data/                   scene.json (hole and bin positions), eval_sentences.json
tests/                  python -m pytest tests -q
docs/                   change request, plan, phase reports, CHANGES_v2.md, DEMO_CHECKLIST.md
```
Not in Git: `datasets/`, `outputs/` (trained models), `models/`, `logs/`, `lerobot/`, `lerobot_latest/`,
pictures, `archive/` (old local backups).

The first version (v1, LeRobot 0.6.2, env `gpu`, one LeRobot process per pick) is the Git tag
`v1-working`; its local LeRobot changes are in `docs/v1/`.

## 10. Documents

- `docs/CHANGES_v2.md` - what changed from v1 to v2, with the measured numbers
- `docs/DEMO_CHECKLIST.md` - a live demo, step by step
- `docs/PHASE1_REPORT.md` ... `docs/PHASE6_REPORT.md` - what was done in each phase and why
- `docs/CHANGE_REQUEST_v2.md` - the original request

## License

MIT, Rahul Patil (`LICENSE`).

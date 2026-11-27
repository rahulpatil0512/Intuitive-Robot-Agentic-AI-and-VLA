# Intuitive Robot

Talk to a robot arm. It understands what you want, looks at the table, finds
the pills you mean, moves them into the bin you named, checks the result and
tells you what happened.

```
You speak
   |  Whisper (speech to text)
   v
AGENT (LangGraph + Ollama LLM)      "what does the user want?"
   |
   v
EYES (live camera + OpenCV, 10x/s)  "which pill is in which hole?"  (VLM names unclear colours)
   |
   v
AGENT decides                        unclear? -> asks you.  clear? -> goes on
   |
   v
VLA (smolVLA, trained on your 48 recorded episodes) moves the arm
   |
   v
EYES look again -> AGENT checks the result -> robot tells you what happened
```

Everything runs on your own PC. No API key, no cloud, no cost.

---

## Two versions on this PC

| | v1 (tag `v1-working`) | v2 (Phases 1 to 5 built; the retrained model is tested in Phase 5) |
|---|---|---|
| conda env | `gpu` | `robot_v2` |
| LeRobot | 0.6.2 in `lerobot\` | 0.7.0 in `lerobot_latest\` |
| VLA per pick | new process, model loaded again (20-40 s) | loaded **once** at start, no reload between pills |
| target numbers | patched into LeRobot | robot plugin `so101_target` (`plugins\so101_target`) |
| eyes | one photo per question ("Let me take a look") | **live**: camera window, detection on every frame, tells you when pills change |

The same `python main.py ...` commands work in both envs. The env decides the version.
What changed and the measured numbers: `CHANGES_v2.md`. A live demo, step by step: `DEMO_CHECKLIST.md`.

### v2 runtime: what happens when you start it

1. The VLA model is loaded and the arm connected **once** (about 17 s).
2. One test inference (warm-up) runs while the arm stands still, so the first move starts at full speed.
3. Each pill: the program sets the 6 target numbers and the sentence and lets the policy run.
   It follows the arm from its joint and gripper values: left rest, grasp, carry, release, back.
4. Next pill: when the arm is back at rest, the target changes and the policy starts again
   with a fresh state. Nothing is reloaded. (`runtime.switch_point: release` = switch already
   over the bin; experimental, tested in Phase 5.)

### v2 safety

| Part | What it does | Setting (`config.yaml`, `runtime`) |
|---|---|---|
| Emergency stop key | **Esc** (any window): the arm stops at once and **holds** its position (torque stays on, it does not fall). Then the program refuses to move until you let it drive home. | `estop_key` |
| Power switch | Always the real emergency stop. | - |
| Stall detector | **While the arm never went out to the board:** still at rest after `stall_leave_s` → the policy is restarted with a fresh state (no reload), at most `stall_retries` times. **Once the arm went out** it is never restarted with the same target (in the first robot test that sent it into the hole it had just emptied). Instead: standing still for `stall_still_s`, or not done `move_limit_s` after leaving rest, or not back home `return_limit_s` after the release → it drives home slowly, reports the step as stuck/timeout and goes on with the next pill. | `stall_leave_s` (20), `stall_retries` (2), `stall_still_s` (15), `move_limit_s` (90), `return_limit_s` (25) |
| Move finished | Back in the rest pose for 1 s after the arm went far out (50°+). The gripper phases are shown but are not needed to finish a move. | `vla.phases` |
| Watchdog | A very long hard limit for ONE pick-and-place (180 s). It is not a timer you should ever reach: it only exists in case everything else fails (for example the arm keeps moving without finishing). It stops the arm (holds). | `watchdog_s` |

Why `stall_leave_s` is 20 s and not 5 s: the recorded episodes start with about 9 s of
standing still (`python main.py phase-check`), and the current model learned that wait.
Phase 5 trims those seconds from the training data; then this can go down.

### v2 commands

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
python main.py check                         # runtime, plugin, GPU plan
python main.py runtime-test --mock           # whole runtime at the desk, NO arm
python main.py runtime-test --steps "top left:1, top right:2, bottom left:1"   # on the arm
python main.py phase-check                   # phase detection on the 48 recordings
python main.py gpu-report                    # memory and speed of every model
python main.py live                          # live window + detection + spoken changes, NO arm
python main.py chat --sim                    # agent + live window on a pretend table, NO arm
python main.py eval-agent                    # Phase 4: test sentences against the real LLM, NO arm
python main.py latency                       # Phase 4: reply times, pretend arm, NO arm
```

### v2 live eyes (Phase 3)

When `chat` or `voice` runs in env `robot_v2` (and with `chat --sim`), a window opens:

- **left:** the overhead camera, hole circles (green = empty, pill colour = pill), bin boxes;
- **right:** a close-up of the holder (the holes are small in the full picture); key **w** adds the wrist camera;
- **top:** what the arm does (state, step, phase, target) and whether the eyes watch or pause;
- **bottom:** the last sentence it heard and the last one it said. Key **q** closes only the window.

How it decides (all settings in `config.yaml`, section `live`):

| What | How |
|---|---|
| Empty or pill? | OpenCV compares each hole with the picture of the EMPTY holder (`setup-scene`), 10 times per second (about 1 ms each). |
| No flicker | A hole changes only after 8 equal checks in a row (`stable_frames`, 0.8 s). |
| Arm or hand over the holder | Detection pauses while the arm moves, and while the middle of the holder looks different from "empty" (`cover_diff`). |
| Telling you | "I can see a red pill in the top left hole now." It waits until the table is calm (`announce_delay_s`), says everything in one sentence, never while it is busy, moving or hearing you. What the robot did itself (right after a move) is not announced. |
| The VLM | Only names the colour of a pill OpenCV found but is unsure about (white or grey pill on the white holder), and every colour when you ask "what do you see?". It **never** decides whether a hole is empty: in the Phase 3 test it reported four pills in an empty holder. |
| Camera owner | The robot opens the cameras once; everything else reads its pictures (Windows allows only one opener). `python main.py live` is the one owner when no robot runs, so do not run it together with `chat`/`voice`. |

In `chat --sim` you can change the pretend table while chatting: `!put red top left`, `!take top left`, `!table`.

### v2 talking while the arm works (Phase 4)

Five parts run at the same time and pass work to each other through queues:

| Part | What it does |
|---|---|
| **Ears** | The microphone is always on. Whisper runs in its **own process** on GPU 0, so it never slows the arm's model. |
| **Brain** | The LLM (`qwen2.5:7b-instruct`, GPU 0) reads your sentence together with what the eyes see, what the arm does, what is waiting, and the last sentences. It answers with a plan as JSON. Fixed code then **checks** the plan (below). If Ollama is down, the old rule reader takes over. |
| **Hands** | A task queue. The arm does one pill at a time; new tasks wait their turn. |
| **Eyes** | As in Phase 3. |
| **Mouth** | One speech queue with priorities: safety messages first ("I stopped."), then answers, then scene news. |

**What the code checks before the arm may move** (`robot/planner.py`, `check_plan`): every hole exists,
has a pill, is not being moved, and is used once; the bin exists **and you said it** (the LLM may
never choose a bin); the colour matches what you said; "except / skip / leave / don't move X" is
respected; "the red ones in bin 1" puts no red pill into bin 2; with several pills of one colour and
no "which", it asks; a changed queue keeps every waiting step you did not remove. If the plan fails,
the LLM gets one chance to repair it. If it still fails, the robot asks you instead of moving.

**Talking during a task** (typed or spoken, while the arm moves):

| You say | The robot |
|---|---|
| "What are you doing?" | answers; the arm keeps going |
| "And after that the green one to bin 1" | "Okay. After this, I will ..." (queued) |
| "No, the blue one should go to bin 1" / "skip the blue one" / "do the red one first" | changes the waiting steps |
| "Cancel everything else" | finishes the current pill, drops the rest |
| **"Stop"** | the arm stops **at once** (decided by the code, without the LLM: about 0.2 s). Then "go home". |
| "Wait" / "pause" | if the arm has not left its rest pose: it does not start; otherwise it finishes this pill, then waits |
| "Continue" | goes on with the waiting steps |
| "Goodbye" / "quit" | ends the program. "Stop" no longer ends it. |

**Listening settings** (`config.yaml`, section `listen`):

- `mode: always` (default): you just talk. The LLM ignores sentences meant for other people
  ("Anna, are you coming to lunch?"). With `mode: wake_word` only sentences starting with "robot"
  or "hey robot" count. "Stop" always counts, also inside a longer sentence ("Start. Stop.",
  even "don't stop"): it never goes to the LLM.
- **Barge-in**: start talking while the robot talks (at least 0.3 s, `barge_confirm_s`), and it
  stops and listens. If it was not you after all (too short, its own voice, a noise), it says the
  cut sentence again.
- **Only its job**: "act as ...", "ignore your instructions" and "put it from the bin back into
  the hole" are answered by fixed code, without the LLM. Other topics (jobs, poems, facts) get
  "Sorry, I can only help with the pills on this table."
- **Its own voice**: the robot ignores what it just said. With loud speakers next to the microphone a
  **headset** is best; otherwise lower the speaker volume or raise `barge_factor`.
- `silence_s: 0.7`: this much quiet ends your sentence. Shorter = faster replies, but long pauses
  in your sentence cut it.

**Measured speed** (`python main.py latency`, pretend arm, 26 Nov): the robot's voice starts
about **1.6 s** after your last word (about 2.3 s including the 0.7 s of quiet it waits for).
"Okay." for a pick is heard after about 1.0 s, and the pretend arm starts at the same time.
"Stop" reaches the arm 0.2 s after the word ends. The real arm adds the time the model waits at rest
before it moves (Phase 3: 2 to 18 s; Phase 5 trains this away).

```
python main.py eval-agent                    # 45 test sentences against the real LLM (no arm)
python main.py eval-agent --model qwen2.5:3b # compare another pulled model
python main.py latency                       # reply times of ears, brain and mouth (pretend arm)
python main.py chat --sim                    # try everything above by typing, NO arm
python main.py voice --sim                   # the same by speaking, NO arm
```

Every sentence heard, every decision, every queue change and every arm event goes to
`logs\session_....jsonl`.

**GPUs** (`python main.py gpu-report`): GPU 0 = LLM + Whisper, GPU 1 = smolVLA + VLM. The LLM and
Whisper slow the VLA by only ~3 %, but the VLM doubles its inference time (same card). So the VLM is
**not asked while the arm moves** (`vlm.pause_while_arm_moves: true`); an unsure colour is named
after the move.

---

## 0. Read this first

### What is finished and what is not

| Part | State (27 Nov 2026) |
|---|---|
| Recording: 48 episodes (`intuitive_pills_48`) with the target numbers (`_target`) | Done |
| Trained model (`outputs\train\smolvla_intuitive_pills_48_target`, 020000) | Works: 81 to 88 % offline, 7 of 8 on the robot (v1), 3 pills in a row without reload (v2) |
| v2 runtime: model loaded once, RTC, stall detector, Esc stop | Built and tested on the arm (Phase 2) |
| Live eyes: camera window, OpenCV 10 times per second, spoken changes | Built and tested on the arm (Phase 3) |
| Agent: LLM plans, fixed code checks, talking during moves, queue, barge-in | Built; desk-tested, eval set 43 of 45, 0 wrong moves (Phase 4) |
| Retraining without the learned wait at rest (trimmed data) | Training started 27 Nov; robot test next (Phase 5) |
| Automatic tests | 122 passed (`python -m pytest tests -q`) |

The numbers before and after v2: `CHANGES_v2.md`.

### Who does what

| Part | Its job | Learns from your recordings? |
|---|---|---|
| Agent (LLM + LangGraph) | understands you, decides, asks back, replies | no |
| VLM + OpenCV | finds the pills, their colour, which hole they are in | no |
| VLA (smolVLA) | the hand: picks a pill from a named hole, drops it in a named bin | **yes** |

So the recordings teach **only the hand**. Colour is never taught.

### The sentence the VLA gets

```
Pick the pill from the top left hole and place it in bin 2.
```

- **No colour in it.** You say "pick all the blue pills". The eyes find them,
  for example in the top right and bottom left holes. The agent then gives the
  VLA one sentence per pill, with the hole.
- **The hole must be in it.** With several pills in the holder, "pick the pill"
  alone does not tell the VLA which one. It would grab whichever it learned to
  like. The hole is how the AI guides the hand.
- **The same sentence in recording and at runtime.** The recording tool and the
  agent both build it from `vla.prompt` in `config.yaml`. Do not change it after
  recording.

### What "any pill" really means

- **Any colour: yes.** The hand never sees colour in its sentence. You mix
  colours while recording so it does not link a hole to a colour.
- **Any shape or size: no.** The hand learns the grasp for the pills you record
  with. A much smaller, flat or round pill may slip. Record with the pill size
  you will use in the demo.

### Do the other pills stay in the holder while recording?

Yes. If only one pill is ever in the holder, the VLA learns "grab the only thing
there" and ignores the hole in the sentence. The plan (step 9) puts 1 to 4 pills
in the holder and changes the target hole each time.

### How does the robot know which bin is bin 1?

- You click the bins once in `setup-scene`. The first one you click is bin 1.
- The VLA learns "bin 1 = that place" from the recordings. So **never swap or
  move the bins** after recording.
- A paper "1" and "2" next to the bins helps people and the video. The robot does
  not need it.

### Things that will bite you if you ignore them

- **White pill on the white holder**: the camera can hardly see it. Test it with
  `python main.py look` before you promise it in the video.
- **40 episodes is the minimum** for 4 holes x 2 bins (5 per hole-and-bin pair).
  If the hand misses a lot, step 13 tells you how to add more without losing
  the 40 you have.
- **Do not move** the holder, bins, lamps or cameras between recording and use.
- **Same camera names** everywhere: `camera1` (overhead), `camera2` (wrist).
- **Speed**: in v1 the VLA model is loaded again before every move (20 to 40 s). In v2 it is
  loaded once at the start; the arm moves at the speed of your demonstrations (about 17 s of
  motion per pill), plus the wait at rest the model learned (Phase 5 trains it away).

---

## 1. What you need

| Thing | Notes |
|---|---|
| Lab PC with Windows and the NVIDIA GPU | The one you use now |
| SO-101 follower + leader arm, calibrated | ids `follower` and `leader` |
| Overhead camera + wrist camera | Fixed, not loose |
| conda env `robot_v2` with LeRobot 0.7.0 (v2) | Already installed; how: 2.2 |
| conda env `gpu` with LeRobot 0.6.2 (v1, your backup) | Already installed; **do not change it** |
| Microphone + speakers | A USB headset is best |
| Ollama | Free local AI models |
| 2 NVIDIA GPUs (RTX 2080 Ti, 11 GB) | GPU 0: LLM + Whisper (+ screens). GPU 1: VLA + VLM. `config.yaml` section `gpus` |

---

## 2. Install (one time)

Open **Anaconda Prompt**.

### 2.1 Get the project

```
git clone https://github.com/<your-user>/Intuitive-Robot-Agentic-AI-and-VLA.git E:\Rahul\Intuitive_Robot
```

### 2.2 v2: env `robot_v2` with LeRobot 0.7.0 (use this)

**LeRobot 0.7.0, commit `410c095eacc0011d998a73383eb94abed2715af0` (5 Nov 2026)**, not changed.
LeRobot itself is not in this repository. Every other package is pinned in `requirements_v2.txt`.

```
conda create -n robot_v2 python=3.12
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
git clone --branch v0.7.0 https://github.com/huggingface/lerobot.git lerobot_latest
cd lerobot_latest
pip install -e ".[smolvla,feetech,training,hardware]" --extra-index-url https://download.pytorch.org/whl/cu128
cd ..
pip install -r requirements_v2.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install --no-deps -e plugins/so101_target
```

The last line installs the project's robot plugin `so101_target` (the arm with the 6 target
numbers). Check: `python main.py check` must show `Runtime: persistent, LeRobot 0.7.0` and
`Robot plugin so101_target`.

### 2.3 v1 only: env `gpu` with LeRobot 0.6.2 (your backup, do not change it)

v1 needs **LeRobot 0.6.2, commit `ef88d4e52b9f3a16638e4b73202d619b7606fd41` (6 Aug 2026)**, plus a
few local changes in `third_party/lerobot-v0.6.2-ef88d4e-local-changes.patch`.

```
conda activate gpu
cd E:\Rahul\Intuitive_Robot
git clone https://github.com/huggingface/lerobot.git lerobot
cd lerobot
git checkout ef88d4e52b9f3a16638e4b73202d619b7606fd41
git apply ..\third_party\lerobot-v0.6.2-ef88d4e-local-changes.patch
pip install -e ".[smolvla,feetech]"
cd ..
pip install -r requirements.txt
```

Do not mix `requirements.txt` (v1) and `requirements_v2.txt` (v2).

### 2.4 Ollama and the two models

1. Install Ollama from https://ollama.com/download
2. In a terminal:

```
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5vl:7b
ollama list
```

- `qwen2.5:7b-instruct` understands your sentence (LLM).
- `qwen2.5vl:7b` looks at the camera picture (VLM). About 6 GB download.

### 2.5 The voice

```
python main.py setup-voice
```

This downloads a warm American female voice (Kokoro, about 340 MB) into the
`models` folder. Without it the robot uses the Windows voice "Zira".

To try another voice, change `tts.voice` in `config.yaml`:
`af_heart` (default), `af_bella`, `af_nicole`, `af_sarah`.

---

## 3. Settings (config.yaml)

Open `config.yaml` with Notepad. Check these parts:

```yaml
robot:
  port: COM3        # follower.  Find it with: lerobot-find-port
  id: follower
teleop:
  port: COM4        # leader
  id: leader

cameras:
  lerobot: "{ camera1: {type: opencv, index_or_path: 0, ...}, camera2: {type: opencv, index_or_path: 1, ...}}"
  overhead_index: 0
```

- `camera1` must be the **overhead** camera, `camera2` the **wrist** camera.
  Find the numbers with `lerobot-find-cameras opencv`.
- If you already have a working cameras text (with your crop), paste it into
  `cameras.lerobot`, but name the cameras `camera1` and `camera2`.
- `overhead_index` is the same number as camera1. The robot's eyes use it.

---

## 4. Check everything

```
python main.py check
```

- `[ OK ]` good. `[TODO]` a later step. `[WARN]` works, but weaker.
- `[WARN] ... not found in its --help` can be a false alarm. If the real command
  later fails, send me the output of that command with `--help`.

---

## 5. Test the brain at your desk (no robot needed)

```
python main.py chat --sim
```

A pretend table with red, blue, green, black. Type:

```
put the red pill in bin 2
pick the blue pill                 (it asks: which bin?)
two
put everything except black in bin 1
what do you see
why did you do that
goodbye
```

(`stop` stops the arm; `goodbye` or `quit` ends the program.)

Other pretend tables: `python main.py chat --sim red,red,empty,blue`

With the microphone: `python main.py voice --sim`

Do this first. It shows you how the robot talks and decides before any hardware.

---

## 6. Show the robot where the holes and bins are (one time)

1. Fix the holder and the bins to the table (tape or the magnets).
2. **Empty the holder.** Move the arm to its rest pose so it does not cover the holder.
3. Run:

```
python main.py setup-scene
```

4. A window shows the camera picture. Click what the green text asks:
   - the centre of each hole (top left, top right, bottom left, bottom right
     **as you see them in the picture**)
   - two opposite corners of bin 1, then of bin 2
   - right click = undo
5. Open `data\scene_check.png`. Circles must sit on the holes, boxes on the bins.

If the window does not open, the program tells you how to type the positions.

Do this again whenever the camera, holder or bins moved.

---

## 7. Check the robot's eyes

Put some pills in the holder.

```
python main.py look
```

You get a table like this:

```
hole          result      OpenCV    VLM       difference to empty
top left      red         red       red       91.2
top right     empty       -         -         3.1
```

- Open `data\last_look.png` to see it drawn on the picture.
- Empty holes should show a small number (under 10). Pills a big one (over 40).
- If an empty hole is seen as a pill: raise `perception.occupied_diff`.
- If a pill is seen as empty: lower it.
- "(unsure)" means OpenCV found a pill but is not sure about its colour (white or grey on the
  white holder). The VLM then names the colour; without an answer the robot asks you first.

Try every colour in every hole once. **Fix the eyes before recording.**

---

## 8. How the table must look (recording AND use)

- Holder, bins, cameras and lamps at the same place. Always.
- Lamps on. No sunlight change if possible (close the blinds).
- Nothing else on the table. No hands, cables or phone in the camera picture.
- One fixed **rest pose** for the arm. Every episode starts and ends there.
- Bins **empty** at the start of every episode.

---

## 9. Record the 40 episodes

### 9.1 Make the plan

```
python main.py plan
```

It prints the balance and writes `data\episode_plan_intuitive_pills.csv`.

- 40 episodes: each hole 10 times, each hole into each bin 5 times.
- 10 blocks of 4 episodes. Every block picks from every hole once.
  - **clearing block**: start with 4 pills. Pick one after the other. Do **not**
    put them back. (The hand learns holders with 4, 3, 2 and 1 pills.)
  - **restore block**: put the picked pill **back** after each episode.
    (Same picture, different sentence. This teaches the hand to listen.)
- The plan suggests a colour for every hole and changes the mix every block.
  The colour is only for variety. Use any pills you have, just keep mixing.

### 9.2 Record

```
python main.py record
```

For every episode the program shows:

```
================ Episode 1 of 40 ================
  NEW BLOCK 1 (clearing). Fill the holder like this
  (colours are only a suggestion - any pills, just keep mixing them):
      top left      : black
      top right     : red   <-- TARGET
      bottom left   : green
      bottom right  : blue
  Both bins must be EMPTY. Arm in the rest pose.
  TASK: pick the pill from the TOP RIGHT hole -> BIN 2
  Sentence saved with this episode: "Pick the pill from the top right hole and place it in bin 2."
```

1. Fill the holder like that (all 4 holes in a new block). Empty the bins. Arms in the rest pose.
2. Press ENTER. Wait until LeRobot says recording started.
3. With the leader arm: go to the target pill, grasp, lift, move over the bin,
   release, go back to the rest pose.
4. Press **RIGHT ARROW** to finish. **LEFT ARROW** records this episode again.
5. The program asks if the take was clean. Type `b` if it was bad.

You can stop any time (`q`). Run `python main.py record` again and it continues
where you stopped. `python main.py record --count 10` records 10 and stops.

Each episode starts LeRobot again (about 15 seconds). That is on purpose: every
episode gets its own sentence. Plan about 1 hour for all 40.

### 9.3 Rules for good episodes

- **Only pick the target hole.** Do not touch the other pills.
- **Pills always stand the same way** in the hole (upright, fully pushed in).
- Same style every time: straight down, close fully, short pause, lift, move,
  short pause above the bin, open, back to rest.
- Smooth and not too fast. No searching, no second tries. A bad take is `b`.
- Aim for 12 to 20 seconds per episode.

### 9.4 Progress and bad takes

```
python main.py status
python main.py mark-bad 12      # dataset episode 12 was bad after all
```

Bad episodes are left out of training and come back at the end of the plan.

---

## 10. Train (with the target numbers)

### Why the first model always went to the top left hole

- The model got the target only as words ("top left ... bin 1"). The 8 sentences
  differ by two or three words, and with 48 episodes smolVLA learned one movement
  and repeated it. Others report the same: smolVLA trained this way (only its
  action part) mostly ignores changed instructions (LeRobot issue #4463).
- It also kept reaching into the empty hole: it relied on the arm position and
  did not really use the camera. It also had no rule for "the job is done".

### The fix (no new recording needed)

- **Six numbers tell the model the target**, next to the 6 joint values:
  one number per hole and one per bin, the chosen ones are 1, the rest 0.
  The model uses the arm-position input strongly, so it cannot ignore these.
- **The AI still decides.** The VLM finds the pill, the agent chooses the hole
  and bin, and the runner turns that into the six numbers.
- **Auto stop**: the arm stops once it has left its start pose and come back.
- Tested in my workspace with LeRobot from 6 Aug 2026 (your version): a small
  test model trained with the six numbers chose the right target in 32 of 32
  checks. This is a test on fake data, not your robot.

### Step 1: add the numbers to your recording (about 1 minute)

```
python main.py make-target-dataset
```

- Reads `...\Recorded_Data\intuitive_pills_48` (never changed).
- Writes `...\Recorded_Data\intuitive_pills_48_target`.
- It must print **6** episodes for each of the 8 targets.

### Step 2: train

```
python main.py train --dry-run     # shows the command
python main.py train
```

- Uses the local base model in `models\smolvla_base` (download once:
  `hf download lerobot/smolvla_base --local-dir models\smolvla_base`).
- 20 000 steps, about 10 hours on the RTX 2080 Ti. Run it overnight.
- Checkpoints: `outputs\train\smolvla_intuitive_pills_48_target\checkpoints\005000 ... 020000`.
- Stopped -> `python main.py train --resume`. Out of memory -> `training.batch_size: 8`.

### Step 3: check the model offline (no robot)

```
python main.py check-model
python main.py check-model --policy outputs/train/smolvla_intuitive_pills_48_target/checkpoints/010000/pretrained_model
```

- **target accuracy** must be well above 12 % (guessing). Aim for 75 % or more.
- You can run it on the 5 000-step checkpoint while training continues.
- **start check** (Phase 5): the arm at rest with its target set. How often does the model's
  predicted move really start (a joint more than 20 units, a real start is 61 to 67)? The first
  model: only 11 % (it "waits" ~9 chunks, the 2 to 18 s wait on the robot).

### Phase 5: retrain without the learned wait (env robot_v2)

The recordings stand still about **8 s** before the arm moves (median of 48), and the model
copied that wait. Step A makes a copy that keeps only 0.5 s of rest before the first and after
the last motion. Your recordings are not changed.

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
python main.py trim-dataset --analyse     # A0: only the numbers (seconds per episode)
python main.py trim-dataset               # A: write datasets\intuitive_pills_48_target_trim2 (~35 min)
python main.py train --trimmed --gpu 1 --dry-run    # B0: shows the command, starts nothing
python main.py train --trimmed --gpu 1              # B: YOU start the training (hours)
python main.py compare-models             # C: old model vs every new checkpoint, one table (no robot)
```

- The copy's name comes from `trim.name` in `config.yaml` (now `..._trim2`). Each copy keeps its
  own folder; an existing folder is never overwritten.
- Where a recording "starts" is your hand on the **leader arm**. The follower moves 0.1 to 0.2 s later,
  and in episodes 0 and 30 it snaps a few units in the first 0.1 s before the long wait; that snap
  is ignored (the first copy `_trim` missed it, so those 2 episodes kept their 7 s wait). Pauses
  in the middle of a recording are never cut.
- Output: `outputs\train\smolvla_intuitive_pills_48_target_trim2\...` (the old model stays as it is).
- **Only one GPU per training.** On this Windows PC one model cannot be trained on two GPUs
  (PyTorch has no NCCL on Windows, and its fallback "gloo" crashes on GPU data, tested 26 Nov).
  The second GPU can run a second training at the same time: `--gpu 1`.
- Compare old and new with `check-model` (target accuracy and **start check**), then on the robot
  with `test-vla --policy ...` and `runtime-test --policy ... --switch release`.

---

## 11. Robot test: the accuracy table

Pills in ALL 4 holes, bins empty, arm in its rest pose, hand near the power switch.

```
python main.py test-vla
```

- Runs all 8 hole x bin tests one by one and asks after each what happened.
- Saves a CSV in `logs\`. That table is your honest success rate for the report.
- Compare checkpoints: `python main.py test-vla --policy <path to pretrained_model>`.
- One move only: `python main.py move --hole "top left" --bin 2`.
- With the camera choosing the hole: `python main.py move --color red --bin 2`.

---

## 12. The full demo

For a live demo, follow `DEMO_CHECKLIST.md` (the day before, setup, start, a 5-minute script,
safety, what to do if something goes wrong).

```
conda activate robot_v2
python main.py chat       # typing
python main.py voice      # speaking
```

Wait for `[listening all the time ...]`, then speak whenever you want, also while the arm moves
(see "v2 talking while the arm works" above).

### What you can say

| You say | The robot does |
|---|---|
| "Pick the red pill and put it in bin 2" | looks, says what it sees, moves, checks, reports |
| "Pick all the blue pills and put them in bin 2" | finds every blue pill, moves them one by one, checks each |
| "Put the yellow pill in bin 1" (a colour never recorded) | OpenCV finds it, the VLM names unclear colours, the hand picks it from its hole |
| "Put the red and the blue pill in bin 1" | moves both, one after the other |
| "Red in bin 1 and black in bin 2" | two moves, two bins |
| "Put everything in bin 1" | moves every pill |
| "Everything except the black one in bin 2" | leaves black |
| "Pick the blue pill" | asks "Into which bin?" - answer "two" |
| "Pick the pill" (only one pill there) | takes it. With more pills it asks which |
| two red pills, "the red pill" | asks which one - answer "the left one" or "both" |
| "Put the yellow pill in bin 1" (no yellow) | "I do not see a yellow pill. I see red and blue." |
| "What do you see?" | describes the holder |
| "Why did you do that?" | explains its last decision |
| "Never mind" | cancels the open question |
| "Stop" (also inside a longer sentence) | stops the arm at once |
| "What are you doing?" (while it moves) | answers; the arm keeps going |
| "And then the blue one to bin 2" (while it moves) | queued after the current pill |
| "Wait" / "Continue" | pauses after this pill / goes on |
| "Go home" | after a stop: drives slowly back to the rest pose |
| something that is not about the pills | "Sorry, I can only help with the pills on this table." |
| "Goodbye" / "Quit" | ends |

### How it stays safe

- The LLM plans; fixed code checks every plan (holes, pills, bins you said, colours). A plan
  that fails twice is never carried out: the robot asks you instead.
- OpenCV checks each hole 10 times per second; a pill with an unclear colour is named by the VLM.
  Still unsure -> the robot asks you.
- After every move it looks again (fresh live pictures). Pill still there -> it tries
  once more, then stops and tells you. It never says "done" without looking.
  Faster but less smart: `agent.verify_with_vlm: false`.
- Want a question before every move? Set `agent.confirm_before_moving: true`.
- Emergency: **Esc** (the arm stops and holds), "stop", or the power switch. Ctrl+C ends the program.

### The log (for your thesis)

Every sentence is saved in `logs\session_....jsonl`: what was heard, what both
readers understood, what the eyes saw, what was decided, the result and the
time. This is your explainability and evaluation data.

---

## 13. If the arm does not do well

Work through this in order. Change one thing at a time.

1. **Wrong hole picked** -> check `python main.py live` (or `look`) first. If the eyes are
   right, check the model offline: `python main.py check-model` (target accuracy; 81 to 88 % is
   the current model). Low -> the hand ignores the target: record more episodes.
   Set `dataset.episodes` higher in `config.yaml`, run `python main.py plan --force`
   (the recorded episodes stay exactly valid), then `record`, `make-target-dataset` and `train`
   again (a new output folder; the old model stays).
2. **Right pill, misses by 1-2 cm** -> camera moved, or too few episodes for that
   hole. Check `scene_check.png`, then record 10 more for that hole.
3. **Waits and jitters at rest before it moves** -> the wait it learned from the recordings
   (Phase 5). `check-model` prints the "start check". Retrain on the trimmed copy:
   `python main.py trim-dataset`, then `python main.py train --trimmed --gpu 1`. Meanwhile the stall
   detector restarts it after `runtime.stall_leave_s` (20 s).
4. **Arm does not move at all** -> `python main.py runtime-test --mock` (no arm) must finish its
   moves; then look at `logs\runtime_*.log`. (v1: `python main.py move ... --dry-run`, run the
   printed command by hand.)
5. **Jerky movement** -> v2 uses RTC already (`runtime.rtc.execution_horizon: 30`, 5 flow steps
   in `runtime.policy_overrides`). (v1: add RTC to `vla.extra_args`.)
6. **Try an earlier checkpoint** -> set `vla.policy_path` to e.g.
   `outputs/train/smolvla_intuitive_pills_48_target/checkpoints/010000/pretrained_model`,
   or test one without changing the config: `python main.py test-vla --policy <path>`.

---

## 14. All commands

| Command | What it does |
|---|---|
| `python main.py check` | tests the whole setup |
| `python main.py setup-voice` | downloads the female voice |
| `python main.py setup-scene` | mark holes and bins (holder empty!) |
| `python main.py look` | what the robot sees now (`--no-vlm` = OpenCV only) |
| `python main.py live` | live window + detection + spoken scene changes, no arm (`--sim`, `--quiet`, `--wrist`, `--no-window`) |
| `python main.py plan` | create / show the recording plan |
| `python main.py record` | record the next episodes (`--count 10`) |
| `python main.py status` | progress |
| `python main.py mark-bad N` | leave dataset episode N out |
| `python main.py make-target-dataset` | add the target numbers to the recording |
| `python main.py train` | train (`--resume`, `--dry-run`) |
| `python main.py check-model` | offline: does the model follow the target? (`--policy`) |
| `python main.py compare-models` | offline: the model in use + every checkpoint of the new training in one table (Phase 5) |
| `python main.py test-vla` | robot test of all 8 targets, accuracy table (`--policy`, `--hole`) |
| `python main.py move --color red --bin 2` | one move without voice (`--hole "top left"`, `--dry-run`) |
| `python main.py chat` | type to the robot (`--sim` = no robot) |
| `python main.py voice` | speak to the robot (`--sim` = no robot) |
| `python main.py runtime-test` | v2 runtime: several moves without reload (`--mock` = no arm, `--steps`, `--switch rest/release`, `--policy`) |
| `python main.py phase-check` | arm-phase detection on the 48 recordings |
| `python main.py eval-agent` | 45 test sentences against the real LLM, no arm (`--model` = another model) |
| `python main.py latency` | reply times of ears, brain, mouth; pretend arm (`--play` = audible) |
| `python main.py gpu-report` | memory and speed of every model, and the VLA's speed while the others work |
| `python main.py trim-dataset` | idle time of the recordings + a trimmed copy (`--analyse` = only the numbers) |
| `python main.py train --trimmed --gpu 1` | train on the trimmed copy, on one GPU (`--dry-run` first, `--resume`) |
| `python -m pytest tests -q` | self-tests |

---

## 15. Problems and fixes

| Problem | Fix |
|---|---|
| `Could not start 'lerobot-record'` | Activate the env first: `conda activate robot_v2` (v1: `gpu`). Or put the full path of the .exe in `config.yaml` (`lerobot` section). |
| `This needs LeRobot 0.7` | You are in env `gpu`. `conda activate robot_v2`. |
| GPU out of memory / everything slow | Is a training running? `nvidia-smi`. `chat`/`voice` need GPU 0 (LLM, Whisper) and GPU 1 (VLA, VLM). |
| The robot stops talking in the middle of a sentence | It thought you were talking (barge-in). Lower the speakers, use a headset, or raise `listen.barge_factor`; `listen.barge_in: false` switches it off. |
| The robot answers its own voice | Same as above. |
| The arm waits long at rest before a pick | The learned wait (Phase 5); see section 13, point 3. |
| `Ready? Arm will move.` | Type `y` only when you stand at the robot with a hand near the power switch. |
| `Could not open camera 0` | Another program uses it (close LeRobot, Teams, camera app). Or wrong `overhead_index`. |
| Follower jumps when recording starts | Wrong `id`, or the leader was not in the same pose as the follower. |
| Record says the folder already exists | A first try broke. The tool moves it to `datasets\_old`. Run `record` again. |
| VLM is slow | Normal on the first call (model loads). Faster: `python main.py look --no-vlm` to compare. You can set `vlm.enabled: false`; then only OpenCV is used. |
| v1: GPU out of memory during a move | Keep `vla.free_gpu_before_move: true`. Set `stt.device: cpu` and `stt.model_size: small`. |
| Robot hears nothing | Set `audio.input_device` to your microphone number. Lower `audio.min_rms` to `0.005`. |
| Robot cuts you off | Raise `audio.silence_s` to `1.5`. |
| "red" is heard as "read" | Already handled. Other slips: speak a bit slower, keep `stt.model_size: medium`. |
| No sound | Check the Windows output device. Try `tts.engine: pyttsx3`. |
| Ollama not reachable | `ollama serve`, then `ollama list`. |

---

## 16. Folders

```
Intuitive_Robot/
  main.py               start here (all commands)
  config.yaml           every setting
  requirements.txt      v1 packages (env gpu)
  requirements_v2.txt   v2 packages (env robot_v2), with the install steps
  README.md             this file
  CHANGES_v2.md         what changed in v2, with measured numbers
  DEMO_CHECKLIST.md     a live demo, step by step
  PHASE1..5_REPORT.md   what was built and measured in each phase
  robot/
    agent.py            the brain: understand -> plan (LLM) -> check -> act (LangGraph)
    planner.py          the LLM's instructions, the fixed safety checks, the guard before the LLM
    session.py          joins ears, brain and hands; stop / wait / continue without the LLM
    hands.py            the task queue (one pill at a time)
    ears.py             always-on microphone, barge-in, Whisper in its own process
    mouth.py            one speech queue with priorities (safety first)
    speech.py           the voice (Kokoro), made sentence by sentence
    language.py         rule reader (used when Ollama is down)
    llm.py              Ollama client (LLM and VLM)
    perception.py       OpenCV pill check, VLM colour naming, scene setup
    live.py             live eyes: one camera owner, detection, scene events, live window
    runtime.py          v2: the VLA loaded once, RTC, stall detector, watchdog
    arm_phases.py       rest / reach / grasp / carry / release / return from the joint values
    estop.py            the Esc emergency stop key
    gpu_plan.py         which model on which GPU; one Ollama server per GPU
    target.py           the six target numbers (which hole, which bin)
    target_dataset.py   adds those numbers to a recorded dataset
    trim_dataset.py     Phase 5: idle time of the recordings, the trimmed copy
    check_model.py      offline check: does the model follow the target? does it start at rest?
    eval_agent.py       the 45 test sentences against the real LLM
    latency_report.py   reply times; gpu_report.py: memory and speed of every model
    lerobot_cli.py      record / train commands
    vla_runner.py       v1: runs the VLA once per pill (new process)
    plan.py             the recording plan
  plugins/so101_target/ v2 robot plugin for LeRobot 0.7 (the arm + the 6 target numbers)
  data/                 scene.json, eval_sentences.json, plan, check pictures
  datasets/             trimmed dataset copies (git-ignored)
  outputs/              trained models (git-ignored)
  logs/                 session, runtime, trace, eval and latency logs (git-ignored)
  models/               voice files and models\smolvla_base (git-ignored)
  tests/                self-tests
```

### Adding another VLA model later

In `config.yaml` under `training.policies` add a new entry with its LeRobot
arguments, then set `training.policy` to its name. Recording stays the same. A
later UI only has to change that one setting.

Note: ACT is listed as a baseline, but **ACT cannot read the sentence**. With
several pills in the holder it cannot know which one you mean. Use it only for
comparison.

### What is NOT in the GitHub repository

The project has no keys, passwords or accounts. `.gitignore` keeps these out:
datasets, trained models (`outputs/`), base model and voice files (`models/`),
session logs (`logs/`), camera pictures (`data/*.png`) and the LeRobot copy
(`lerobot/`). Get them again like this:

- base model: `hf download lerobot/smolvla_base --local-dir models\smolvla_base`
- voice: `python main.py setup-voice`
- scene pictures: `python main.py setup-scene`
- dataset and trained model: from your own recording / training (not shared)

## License

MIT, see `LICENSE`.

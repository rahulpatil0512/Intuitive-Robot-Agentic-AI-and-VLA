# Phase 5 report (part 1): shaking / speed + retraining preparation (26 Nov 2026)

You asked me to finish Phase 4 and to start Phase 5, so that you can review both together.
Phase 5 needs a training (only you start it) and robot tests (only with you at the robot).
So this is **part 1**: everything that can be done without training and without moving the arm.
Nothing was trained, the arm did not move, your recordings were only read.

## Part 2 (2 Dec): the retrained model, offline and on the robot

The training on the trimmed copy finished (trim2, 20 000 steps on GPU 1, resumed after the
checkpoint fix). `python main.py compare-models` (5 flow steps, 16 recordings x 8 draws, offline):

| model | target accuracy | starts at rest | expected wait | wiggle at rest |
|---|---|---|---|---|
| old 020000 (26 Nov) | 88 % | 11 % (14 of 128) | 9.1 chunks | 4.1 units |
| trim2 005000 | 41 % | 99 % (127 of 128) | 1.0 | 54.0 |
| trim2 010000 | 41 % | 100 % (128 of 128) | 1.0 | 61.5 |
| trim2 015000 | 41 % | 99 % (127 of 128) | 1.0 | 59.2 |
| **trim2 020000** | **47 %** | **98 % (125 of 128)** | **1.0** | 57.4 |

- **The learned wait is gone:** at rest the new model starts a real move in 98 % of its chunks
  (old: 11 %). This was the goal of the trimming.
- **The offline target score dropped** (88 % -> 47 %). On the robot (below) it still went to the
  right holes. A guess, not measured: the score looks at the first chunk, and the new model's first
  chunk is the fast lift away from rest, which looks alike for every target. `test-vla` decides.

**Robot test, 2 Dec (voice, trim2 020000, `config_trim2.yaml`):**

| move | left rest after | result |
|---|---|---|
| top right -> bin 1 | 2.5 s | done in 19.3 s, the pill seen in bin 1 |
| bottom left -> bin 2 | 1.9 s | done in 18.2 s, the pill seen in bin 2 |
| top left -> bin 2 | 2.8 s | grasped; stopped by you during the carry ("Stop. Continue. Go home.") |
| bottom right -> bin 2 | about 2 s | **missed**: the gripper opened only half (about 10 instead of 23), closed on nothing, the arm went straight home after 11.5 s |
| the same, retry | - | did not leave its rest pose: 3 x 20 s (stall restarts), then "missed" |

The old model waited 1.8 to 18.3 s at rest; trim2 waits 1.9 to 2.8 s, and one pick now takes 18 to
19 s instead of about 30 s. The missed grasp is the model (gripper opened too little); the 60 s wait
of the retry is the stall setting, which was sized for the old model (20 s) - see
`docs/PHASE6_REPORT.md`.

**Switch point:** `release` (straight from the bin to the next pill) was not tested on the arm. The
default stays `rest` (the arm goes home between pills, still without any reload).

**Model in `config.yaml`:** not changed yet. Use `--policy` (app, voice, chat, move, test-vla) until you
decide; the one-line change is in `docs/PHASE6_REPORT.md`.

## Update 27 Nov: fixes after your desk test

You ran `chat --sim` and `voice --sim` and sent the session logs. Found and fixed:

| Problem (your test / log) | Cause | Fix |
|---|---|---|
| Sentences stopped in the middle (with `barge_in: false` they finished) | 0.1 s of loud sound at the mic counted as you talking. If it was then too short to be a sentence, it was thrown away **without a log line**. | Barge-in needs 0.3 s of steady sound (`listen.barge_confirm_s`). Every barge-in is logged (`barge_in`, `barge_in_false`). If it was not you (too short / own voice / noise), the robot says the cut sentence again. `barge_in` is `true` again. |
| "Start. Stop." did **not** stop; the LLM planned to move the black pill (blocked only because the top right hole was empty) | "stop" counted only as the whole short sentence | "stop", "halt", "freeze" **anywhere** in a sentence = stop at once, without the LLM (also "don't stop": a misheard "Don't! Stop!" must stop) |
| "Act as a senior recruiter ..." was answered as a recruiter (prompt injection) | no topic rule | Fixed code answers "act as", "ignore your instructions", "you are now", "system prompt" ... **without asking the LLM**. A SCOPE rule in the prompt answers other topics with "Sorry, I can only help with the pills on this table." |
| "Put the blue pill from bin 2 back into the top right hole" became the opposite move (blocked only by luck) | the arm only learned hole -> bin | Fixed code answers "I can only move pills from the holes into the bins, not back. Please put that pill back by hand." |
| Long Whisper traceback on Ctrl+C | Ctrl+C reached the Whisper process too | that process ignores Ctrl+C; the program ends it itself |
| Trim: episodes 0 and 30 were not trimmed (kept ~7 s of rest) | the follower snaps 4 to 9 units in the first 0.1 s; that looked like "motion" | the start is now your hand on the **leader arm**; the snap is ignored. New copy `_trim2` (the first copy stays) |

Plans were safe the whole time: every plan still goes through the fixed safety checks (Phase 4).
The holes in the old design were what the robot **said**, and that "stop" in a longer sentence
went to the LLM.

**Eval set** (`python main.py eval-agent`, real LLM qwen2.5:7b, now 45 sentences, 7 new: injection,
other topics, bin -> hole): **43 of 45 correct, 0 wrong moves**. The 2 others asked back instead of
acting (safe). Both did that on 26 Nov already (27 always; 34 changes between runs).
**Tests:** robot_v2 122 passed, 1 skipped; env gpu (only run) 120 passed, 3 skipped.

**Is crucial motion cut by the trim? No.** Each episode is cut on its own, only where the arm is
completely still, only at the start and the end. Pauses in the middle are never cut. Measured on
all 48 episodes:
- Your earliest real start is at 6.3 s (episode 38). No episode starts at about 2 s.
- At least 0.5 s of rest is kept before your hand first moves the leader arm.
- At least 0.43 s of rest is kept after the last motion.
- trim2: 40 428 -> 28 204 frames (30 % less).

No new recording is needed. The copy is made from the same 48 recordings.

**Baseline for next week** (`python main.py compare-models outputs/train/smolvla_intuitive_pills_48_target`,
the OLD training's 4 checkpoints, 5 flow steps, run on GPU 0 while your training ran on GPU 1):

| old model | target accuracy | target effect | starts at rest | expected wait | wiggle at rest |
|---|---|---|---|---|---|
| 005000 | 38 % (32) | 0.068 | 13 % (17 of 128) | 7.5 chunks | 9.3 units |
| 010000 | 75 % (32) | 0.069 | 9 % (11 of 128) | 11.6 chunks | 4.7 units |
| 015000 | 88 % (32) | 0.076 | 14 % (18 of 128) | 7.1 chunks | 5.7 units |
| 020000 (in use) | 88 % (32) | 0.078 | 11 % (14 of 128) | 9.1 chunks | 4.1 units |

- Target accuracy grows with training (38 -> 88 %) and is flat from 015000 on.
- The start share stays at 9 to 14 % at **every** step: more training alone did not remove the
  wait. So if the new checkpoints start much more often, that comes from the trimmed data.
- The 020000 row equals the separate `check-model` runs (88 %, 11 %), so the tool measures the same.

## Training stopped at step 5000 (27 Nov) and the fix (1 Dec)

The training saved checkpoint 005000 (2 h 13 min, loss 0.105) and then stopped with
`WinError 1314: A required privilege is not held by the client`. LeRobot 0.7 makes
`checkpoints\last` a **symlink**, which Windows only allows with admin rights or Developer Mode.
v1 had a local patch inside LeRobot 0.6.2 for this; v2 keeps LeRobot unchanged.

Fix: `python main.py train` now starts the same lerobot-train through `robot/train_launcher.py`,
which replaces only that one function: a symlink if allowed, otherwise a **directory junction**
(no rights needed; tested on this PC: made, read, replaced; the checkpoint files untouched; a real
folder named `last` is never replaced). Checkpoint 005000 is complete (model + optimizer, scheduler,
random state, step 5000), so the training **continues from step 5000**:
`python main.py train --trimmed --gpu 1 --resume` (about 6 h 40 min left, 1.59 s per step).

## Phase 6 started (27 Nov, while the training runs)

Built without the new model:
- `CHANGES_v2.md`: what changed, why, measured numbers (the Phase 5 rows marked "next week").
- `DEMO_CHECKLIST.md`: day before, setup, start, a 13-step demo script, safety, problems.
- README: v2 install from zero, status, demo, troubleshooting, commands, folders brought up to date.
- `python main.py compare-models` (above) for part 2.
- Messages that said `conda activate gpu` now name `robot_v2`.

Left for after your robot test: the new model's numbers in `CHANGES_v2.md` and the README,
`vla.policy_path` (only with your OK), the switch-point decision, final tests and push.

## What I did (26 Nov)

### 1. The idle time in the recordings (section 3.3, cause 2)

`python main.py trim-dataset --analyse` measures every episode of `intuitive_pills_48_target`.
"Moving" = any of the 6 joints (gripper included) more than 1.0 unit away from its value in the
first frame (start) / the last frame (end). At rest the recorded joints are completely still
(single encoder steps only), so 1.0 and 2.0 give the same seconds within 0.15 s.

| 48 episodes | median | from | to |
|---|---|---|---|
| episode length | 26.5 s | 22.7 s | 37.7 s |
| **standing still before the first motion** | **8.0 s** | 0.1 s | 11.6 s |
| standing still after the last motion | 1.4 s | 0.4 s | 3.4 s |
| **really moving (your demonstration speed)** | **17.3 s** | 13.7 s | 29.2 s |

So 30 % of all frames (12 054 of 40 428) show the arm standing still, mostly at the start.
Honest answer to 3.3 point 4: **your demonstrations take about 17 s of real motion per pill.** The
model can be at best about as fast; faster needs faster demonstrations or retiming, not training.

### 2. Why the robot waits 2 to 18 s, measured offline (new: the "start check")

smolVLA has no clock, and at rest its camera picture hardly changes. So every chunk it predicts at
rest is a new random draw ("go" or "wait"); the arm starts when one draw says "go". That explains
the **random** wait on the robot (1.8 to 18.3 s in Phase 3).
New in `python main.py check-model`: the first frame of 16 recordings (arm at rest, target set),
8 draws each, 5 flow steps like the runtime:

| current model (020000) | |
|---|---|
| biggest joint change inside a chunk at rest | median **4.1 units** (the wiggle you see) |
| a real start in your recordings | 61 to 67 units in the first 1.7 s |
| draws that really start (> 20 units) | **14 of 128 = 11 %** |
| expected wait | ~9 chunks |

After retraining on the trimmed copy this share should be much higher. `check-model` now prints it,
so you can compare old and new **before** a robot test.

### 3. The trimmed copy (section 3.3: "make a TRIMMED copy ... never change the original")

`python main.py trim-dataset` writes `datasets\intuitive_pills_48_target_trim` (inside the project,
git-ignored). It keeps 0.5 s of rest before the first and after the last motion
(`config.yaml` section `trim`). The original is only read. The copy is a normal LeRobot 0.7 dataset
written by LeRobot's own writer (videos decoded and encoded again).

**Done (26 Nov, 31.9 minutes):** 48 episodes, **28 374 frames instead of 40 428** (30 % less), 565 MB.
Check of the copy against the original (opened with LeRobot, 4 episodes x 3 frames): state, action
and task **identical**; pictures differ by at most **1.9 of 255** (the video was encoded again).
The original was not changed (no file in it has a date after 18 Nov).
Every episode keeps its number and order, so the bad takes 17, 26, 39 stay the same numbers.
Log: `logs\trim_20261126_162146.json` (all 48 episodes with their seconds).

Safety of the tool: it never deletes anything. If the target folder or an unfinished `_tmp` folder
exists, it stops and asks you to move it yourself.

### 4. Inference speed options (section 3.3, cause 3), offline on GPU 1

The current model, one inference (sync, one recorded frame), median of 10, with the same random
noise for every option so the actions can be compared:

| Option | Time | Change of the actions (normalised; range 3.8) |
|---|---|---|
| as loaded (bf16 weights, 10 flow steps) | 522 ms | - |
| fp16 (autocast) | 571 ms (**slower**) | mean 0.004 |
| bf16 (autocast) | 541 ms | mean 0.006 |
| **5 flow steps** | **325 ms (-38 %)** | mean 0.012 |

- **fp16 brings nothing** on this Turing card (my Phase 1 guess was wrong). Not used.
- Fewer flow steps is the real lever. The runtime already uses 5 (Phase 2), and offline the target
  accuracy did not drop (10 steps 81 %, 5 steps 88 %, Phase 2).
- Smaller pictures or `torch.compile`: not tried; they would need a retraining (pictures) or are
  known to be unreliable on Windows (compile). The inference is no longer the bottleneck: with RTC the
  next chunk is computed while the arm moves (Phase 2), and the wait at rest is the learned wait (above).

### 5. Multi-GPU training: not possible on this Windows PC (tested)

The plan was "a multi-GPU training command" (LeRobot 0.7 trains with Accelerate: DDP or FSDP).
I tested it step by step with a tiny dummy network on GPUs 0 and 1 (no robot data, a few seconds):

| Test | Result |
|---|---|
| `accelerate launch --multi_gpu` / `torchrun` (both rendezvous types) | fails: this PyTorch (2.11, Windows) has no libuv, and the launcher's store ignores `USE_LIBUV=0` |
| 2 processes started by hand (env://) | they find each other |
| backend NCCL (Accelerate's default for GPUs) | not available on Windows |
| backend gloo, CPU tensors | **works** |
| backend gloo, **GPU tensors** (what DDP needs) | **crashes** (access violation 0xC0000005) in both processes |

So **one model cannot be trained on two GPUs here.** What works:
- **one training per GPU**, two at the same time: `python main.py train --trimmed --gpu 0` and,
  in a second window, another training with `--gpu 1` (e.g. a second model to compare);
- real multi-GPU only under Linux (WSL2 with NCCL). That is a new environment: your decision; I did
  not set anything up.

### 6. Train command (you start it)

New options: `python main.py train --trimmed` (the trimmed copy; output in its own folder, the old
model stays) and `--gpu N` (one GPU). It checks that the copy has the same 48 episodes in the same
order, so `training.exclude_episodes: [17, 26, 39]` still means the same bad takes.

`python main.py train --trimmed --gpu 0 --dry-run` prints (checked: every option is known to
LeRobot 0.7's `lerobot-train`):

```
lerobot-train --policy.path=E:/Rahul/Intuitive_Robot/models/smolvla_base --policy.scheduler_decay_steps=20000
  --dataset.repo_id=rahul0512/intuitive_pills_48_target_trim
  --dataset.root=E:\Rahul\Intuitive_Robot\datasets\intuitive_pills_48_target_trim
  --output_dir=E:\Rahul\Intuitive_Robot\outputs\train\smolvla_intuitive_pills_48_target_trim
  --job_name=smolvla_intuitive_pills_48_target_trim --policy.device=cuda --policy.push_to_hub=false
  --batch_size=16 --steps=20000 --save_freq=5000 "--dataset.episodes=[0, ..., 47 without 17, 26, 39]"
  --dataset.image_transforms.enable=true --seed=1000 --wandb.enable=false
```

Same settings as the current model (20 000 steps, batch 16), only the data is trimmed, so the
comparison is fair. 30 % fewer frames means each frame is seen more often (about 12 passes over the
data instead of 8). Time: the same number of steps, so probably about as long as the first training
(about 10 hours on one RTX 2080 Ti; a guess: that one ran in env gpu with the older LeRobot).
This is the first training in env robot_v2 (LeRobot 0.7).

## Files

New: `robot/trim_dataset.py` (idle analysis, trimmed copy, check of the copy), `tests/test_phase5.py`.
Changed: `robot/check_model.py` (start check), `main.py` (`trim-dataset`; `train --trimmed --gpu`),
`config.yaml` (section `trim`), `README.md` (section 10, Phase 5).

## Tests

`python -m pytest tests -q`: env robot_v2 **111 passed, 1 skipped**; env gpu (only run) **109 passed,
3 skipped**. New: idle measurement on synthetic episodes (wait found, single encoder steps ignored),
`train --trimmed` refuses a copy with other episode numbers, the tool never deletes.

## What you do now (part 2 of Phase 5)

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
```

1. **Look at the numbers** (nothing is written): `python main.py trim-dataset --analyse`
   (the copy `_trim2` is already made; running `trim-dataset` again would stop because it exists).
2. **Training** (only you start it; about 10 hours) on **GPU 1**, so GPU 0 stays free for the LLM
   and Whisper (desk tests while it trains):
   `python main.py train --trimmed --gpu 1 --dry-run` shows the command (it must say `_trim2`),
   then the same without `--dry-run`. Before you leave: Windows sleep off, no update restart.
   If it stops anyway: `python main.py train --trimmed --gpu 1 --resume` goes on from the last
   checkpoint (every 5000 steps).
   Checkpoints: `outputs\train\smolvla_intuitive_pills_48_target_trim2\checkpoints\005000 ... 020000`.
3. **Offline comparison** (no robot), after the training (it needs GPU 1):
   ```
   python main.py compare-models
   ```
   One table: the model in use now + every checkpoint of the new training (005000 ... 020000),
   5 flow steps like the runtime, a few minutes per model. Saved as `logs\compare_models_*.md`.
   (One model only: `python main.py check-model --num-steps 5 --policy <path>`.)
   Want: target accuracy as high as before (81 to 88 %) **and** a much higher start share than 11 %.
4. **On the robot** (the program asks "Ready? Arm will move."), only if step 3 looks good:
   - `python main.py test-vla --policy <new model>`: the 8 targets, accuracy table; watch how long it
     waits at rest before each move.
   - `python main.py runtime-test --policy <new model> --steps "top left:1, top right:2, bottom left:1"`
     (switch point `rest`, as before), then the same with `--switch release` (straight from the bin
     to the next pill; never shown in the recordings, so watch for odd motions; Esc stops).

**Please send me:** the outputs of steps 3 and 4 and the newest `logs\runtime_*.log`. Then I finish
Phase 5 (comparison table old vs new, the switch-point decision) and set the new model in
`config.yaml` (`vla.policy_path`) if you agree.

## Open problems and risks

1. Trimming removes the learned wait, but the model may then start **too eagerly** (e.g. before the
   target is set). The runtime sets the target before it starts the policy, so this should not matter;
   the robot test shows it.
2. 0.5 s of rest kept: a guess from the spec. If the new model still waits, try `--keep 0.2`; if it
   jerks at the start, `--keep 1.0` (a new copy needs a new folder name: `trim.name` in config.yaml).
3. Grasp quality (the pill falling during the transfer, your Phase 3 answer) is not fixed by trimming.
   Fewer idle frames give the model relatively more grasp frames, which may help. If not, more
   recordings of the grasp are the real fix (I write the plan, you record).
4. Multi-GPU training of one model needs Linux (WSL2). Your decision.
5. The `release` switch point is untested on the arm.

## Next

Part 2 of Phase 5 after your training and robot test; then Phase 6 (final: README, CHANGES_v2.md,
demo checklist, final push).

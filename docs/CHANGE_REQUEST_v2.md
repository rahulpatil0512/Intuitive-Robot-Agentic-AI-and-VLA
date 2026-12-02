# Intuitive Robot v2: change request for Claude Code

Read this whole file before doing anything. Then read the whole project code.
Then do **Phase 0** (put the project on GitHub, section 5) and after that **start working on Phase 1**.

---

## 0. Who I am and how to work with me

- I am Rahul, the M.Sc. student who owns this project. I am at the lab PC, next to the robot.
- Explain things in simple English, short sentences. Tell me plainly when something is a risk or a guess.
- Work in the phases of section 5. After each phase: run the tests, give me the exact commands to
  test it on the robot, and WAIT for my result before starting the next phase.
- **Ask me first** before you:
  - move the robot arm (I must be standing at the robot; ask "Ready? Arm will move." and wait),
  - start any training (it takes hours; I start it myself with the command you give me),
  - delete or overwrite anything, or change motor or safety settings of the arm,
  - push to GitHub in any other way than described in Phase 0, or upload anything to Hugging Face.
- Never put keys, tokens or passwords in any file.

---

## 1. What exists today (it works; protect it)

**Backup:** I made a full copy of the whole `Intuitive_Robot` folder as it is today (working version, used to
film the demo video). That copy uses the conda env `gpu` and the LeRobot in `E:\Rahul\Intuitive_Robot\lerobot`.
So **never change, upgrade or delete anything in the env `gpu`** and never modify `E:\Rahul\Intuitive_Robot\lerobot`,
or the backup stops working.

### Hardware
- Robot: SO-101 follower arm, `--robot.type=so101_follower --robot.port=COM3 --robot.id=follower`.
  Leader arm (teleoperation for recording): `--teleop.type=so101_leader --teleop.port=COM4 --teleop.id=leader`.
- Calibration files live in `C:\Users\<lab-user>\.cache\huggingface\lerobot\calibration\`. Do not touch.
- Cameras, OpenCV indices: **0 = overhead** (dataset name `camera1`), **1 = wrist** (`camera2`), 640x480, 30 fps.
  On Windows (DSHOW) a camera cannot be opened by two programs or two objects at the same time.
- GPUs: **4 NVIDIA GPUs** in this PC. Training so far used one RTX 2080 Ti (11 GB, Turing sm_75:
  **no bfloat16**, no flash-attention 2). First run `nvidia-smi` and report all 4: model, memory, compute
  capability, bfloat16 yes/no, driver and CUDA version. Do not assume they are all the same.
- Windows 11, PowerShell, Miniconda at `C:\Users\<lab-user>\miniconda3`.

### Paths
- Project: `E:\Rahul\Intuitive_Robot` (main.py, config.yaml, robot\, tests\, models\, outputs\, data\, logs\)
- Current LeRobot (v0.6.2, commit ef88d4e, 6 Aug 2026, editable install, has a few local modifications):
  `E:\Rahul\Intuitive_Robot\lerobot`. Conda env: `gpu` (Python 3.12).
- Datasets: `E:\Rahul\Application_Project_Rahul\Recorded_Data\`
  - `intuitive_pills_48`: the original recording, 48 episodes. **Do not modify.** (42 of its episodes
    lost their task text during recording; that was repaired only in the copy below.)
  - `intuitive_pills_48_target`: the training copy (made by `python main.py make-target-dataset`).
    State has 12 numbers: 6 joints + 6 target numbers. All 8 task texts are correct.
- Base model: `models\smolvla_base` (local copy; on Windows `--policy.path=lerobot/smolvla_base` broke
  because the path was turned into `lerobot\smolvla_base`. Check whether the new LeRobot still has this bug.)
- Trained model that works: `outputs\train\smolvla_intuitive_pills_48_target\checkpoints\020000\pretrained_model`
- Episodes 17, 26, 39 are excluded from training (bad grasps), see `training.exclude_episodes` in config.yaml.
- Ollama models: `qwen2.5:7b-instruct` (LLM), `qwen2.5vl:7b` (VLM). Voice: Kokoro `af_heart` in `models\`.

### Scene
White square pill holder with 4 holes: `top left`, `top right`, `bottom left`, `bottom right`
(names as used in recording; they are NOT necessarily the corners as seen in the camera picture).
Two black bins: bin 1 and bin 2. Pills: red and blue in training; other colours later.
Hole and bin positions in the overhead image are in `data\scene.json` (made by `python main.py setup-scene`).

### The key design idea: target numbers (keep it)
The VLA does not choose the pill. The agent and the vision decide WHICH hole and WHICH bin, and the
VLA only executes the hand movement. The target is given to the VLA as **6 extra state numbers**
next to the 6 joint values: one per hole and one per bin, the chosen ones are 1, the rest 0.
Names: `target_top_left.pos ... target_bottom_right.pos, target_bin_1.pos, target_bin_2.pos`.
(They end in `.pos` because v0.6.2 only passes `.pos` observation values as robot state.)
The task text is also given: `Pick the pill from the {hole} hole and place it in bin {bin}.`
- `robot/target.py`: the numbers. `robot/target_dataset.py`: adds them to a dataset.
- `robot/vla_runner.py`: today it starts a NEW `lerobot-rollout` process for every single pick and
  monkeypatches the SO-101 class to add the numbers and an auto-stop. This is the main cause of delays.

### Measured results (keep these numbers for comparison)
- Old model without target numbers: always went to top left / bin 1 (task text was ignored).
- New model: `python main.py check-model` = 81 % target accuracy offline.
- `python main.py test-vla` on the robot: 7 of 8 successful, correct hole AND bin in all 8 (1 missed grasp).
- Full pipeline works end to end (voice -> agent (LangGraph) -> camera -> VLA -> check -> voice reply).

### Code map
- `main.py`: all commands (check, setup-voice, setup-scene, look, make-target-dataset, train,
  check-labels, check-model, test-vla, move, chat, voice).
- `robot/agent.py`: agent as a LangGraph graph: understand -> look -> decide -> act. Writes a JSONL log per session in `logs\`.
- `robot/language.py`: a rule-based sentence reader + LLM prompt + cross-check (to be replaced, see 3.3).
- `robot/llm.py`: Ollama client. `robot/perception.py`: camera snapshot, OpenCV colour check, VLM check, scene setup.
- `robot/lerobot_cli.py`: builds LeRobot commands. `robot/speech.py`: microphone + faster-whisper, Kokoro / pyttsx3 voice.
- `robot/check_model.py`, `robot/check_labels.py`, `robot/plan.py`, `tests/test_all.py` (37 tests).

### Known Windows / environment problems already seen
- The `gpu` env had compiled files built for Python 3.11 inside a Python 3.12 env (pydantic_core,
  uuid_utils). Watch for `*.cp311-*.pyd` in a 3.12 env.
- Hugging Face symlink warnings on Windows are harmless.
- LeRobot keeps the base model's feature list when fine-tuning smolVLA (it prints state shape 6 even
  when the data has 12); smolVLA pads the state to 32, so all 12 numbers are used. Verify this again in the new version.

---

## 2. What I want (my words, in short)

1. **Latest LeRobot.** My mentor wants the newest LeRobot (now v0.7.x) because it has more models
   (ACT, smolVLA, NVIDIA GR00T, pi0/pi0.5, X-VLA and more) that we must test and compare.
   All dependencies must work.
2. **No shaking, faster motion.** When the VLA starts, the arm shakes for 10-15 s before it moves,
   and it moves very slowly.
3. **A smart agent, not hard-coded rules.** Example: 3 red pills and 1 blue pill. "Pick all the red pills
   and put them in bin 2" or "pick all the red pills, put 2 in bin 1 and one in bin 2". The agent must
   understand what I mean, for any wording and any kind of task, and also when I only want to talk.
4. **Continuous pick and place.** Today: pick, place, back to rest, reload model, next pill.
   Wanted: pick, place, go straight to the next pill, and so on. No reloading between pills.
5. **No time limit per pick and place.** Sometimes the arm only shakes at rest and does not lift;
   after a reload it works. Fix the cause and recover without reloading.
6. **Everything loads once at the start.** After the robot's first greeting, everything must feel
   real time: fast replies (chat or task), no waiting.
7. **Live camera view and real-time detection.** I want to see the camera video while the program runs,
   with what the robot detects drawn on it. If the holder is empty, it should know it. If I put a red
   pill in, it should notice right away and tell me ("I can see a red pill now"). No photos every few seconds.
8. **Use all 4 GPUs.** Parallel processing: faster training, and at runtime the models should not fight for one GPU.
9. **The agent is always active and always listening**, also while the arm is moving. If I say something in the
   middle of a task, it answers me right then. If I give a new task during a task, it is queued. The agent must
   understand what is going on (what it is doing now, what is queued, what is on the table) and reply to that.

---

## 3. Technical direction (my mentor's assistant researched this; check it, then follow it)

### 3.1 Upgrade LeRobot in a NEW environment

- Do NOT break the working setup. First: `git init` the project if needed, commit everything, tag it `v1-working`.
- Keep conda env `gpu` and `E:\Rahul\Intuitive_Robot\lerobot` unchanged.
- Create a fresh env, e.g. `robot_v2`, Python 3.12. Clone the latest LeRobot into
  `E:\Rahul\Intuitive_Robot\lerobot_latest` and `pip install -e ".[smolvla,feetech]"` plus the extras the
  other models need. Write the exact versions that work into `requirements.txt` (pinned).
- Verify: `torch.cuda.is_available()`, the GPU name, a small fp16 matmul on the GPU, `lerobot-train --help`,
  `lerobot-rollout --help`.
- Check that the existing trained checkpoint (020000) loads and runs in the new version (`check-model`).
  If it does not, tell me why. We will retrain in the new version (Phase 5 does a retrain anyway).
- **Model feasibility table** before training anything big: for each model in the new LeRobot that
  could do our task (ACT, Diffusion, smolVLA, pi0, pi0.5, GR00T, X-VLA, others), give parameter count,
  estimated GPU memory for training and for inference, and whether it can run on an 11 GB card without bfloat16.
  Mark clearly which ones are realistic here and which need a bigger GPU. Do not spend hours on models that cannot fit.
  Take the 4 GPUs into account: which models become possible with multi-GPU training (data parallel, or FSDP
  sharding, which the new LeRobot supports via its `accelerator` settings) and which still do not fit for
  inference on ONE card.
- All my project tools must work in the new version: make-target-dataset, check-labels, check-model,
  test-vla, train, record. The dataset editing functions (`modify_features`, `recompute_stats`,
  `modify_tasks`) still exist in the new `lerobot/datasets/dataset_tools.py`, but check their arguments.

### 3.2 One persistent robot runtime (fixes items 4, 5 and 6)

The new LeRobot has exactly what we need: `RolloutController` (see `docs/source/inference.mdx`,
section "Programmatic control", and `src/lerobot/rollout/controller.py`). It keeps the policy loaded and the
robot connected, with thread-safe `start()`, `reset()` (stop, go home, stay warm), `stop()` and `set_task()`.

- Build the rollout context ONCE at program start (`build_rollout_context(cfg, LinkedEvent(parent))`),
  with `--inference.type=rtc` (real-time chunking, supported for smolVLA; the policy computes the next chunk in a
  background thread so the arm does not stop every chunk), `play_sounds=False`, no `duration`.
- Do a warm-up inference before the greeting, so the first real move starts immediately.
- **Target numbers without monkeypatching:** make a small robot plugin, e.g. robot type `so101_target`,
  that subclasses the SO-101 follower and adds the 6 target values to `observation_features` and
  `get_observation()`, plus a thread-safe `set_target(hole, bin)`. Strip the target keys before anything
  reaches the motors. LeRobot loads third-party plugins whose package name starts with `lerobot_robot_`
  (see `register_third_party_plugins` in `lerobot/utils/import_utils.py`); use whatever the new version's
  documented way is. Check how the new version builds the state vector (the `.pos` rule may have changed).
- **A move** = `set_target(hole, bin)` + `set_task(text)` + start, then follow the arm's phases from the
  joint and gripper values: leaving rest -> gripper closed at the hole (grasp) -> gripper opens near the
  bin (release) -> back to rest.
- **Continuous moves (item 4):** after the release of pill 1, switch the target to pill 2 right away,
  without `reset()` and without reloading. Make the switch point configurable (`release` or `rest`).
  Warning: the training episodes never show "from the bin straight to the next pill". The model may do
  odd motions at the switch. Measure it with me on the robot. If it is bad, use `rest` as the default
  (still no reload, only the short trip home) and plan a small recording of "chain" episodes (I record
  them; you write the plan and the commands).
- **No task time limit (item 5)**, but replace it with:
  - a **stall detector**: if the arm has not made progress (has not left rest, or no phase change) for
    N seconds, restart the policy state (reset the action queue / segment) WITHOUT reloading the model,
    retry up to K times, then tell me in speech what happened;
  - a **safety watchdog**, very long (e.g. 180 s, in config.yaml) that only exists for safety; explain it in the README;
  - an **emergency stop** at any time: me saying "stop" (also while the arm moves, so the microphone must keep
    listening) or a key press -> stop the arm immediately.
- Only one object may own the cameras: the robot inside the rollout context. Everything else (live view,
  OpenCV, VLM) must read the latest frames from there (or from a shared frame buffer filled by one camera
  reader), never open camera 0 a second time.

### 3.3 Shaking and slow motion (item 2): find the cause with numbers first

Measure before you fix. Likely causes, in this order:
1. **Stop-and-go:** in the log of a move, sync inference paused about 500 ms every chunk
   (`[SLOW] policy=500 ms`). RTC (3.2) should remove that. Measure policy latency and tune
   `--inference.rtc.execution_horizon` / `queue_threshold` as the RTC docs describe.
2. **Idle frames in the training data:** our episodes start and end with the arm standing still at rest
   for several seconds. A model trained on that learns "at rest: wait and wiggle". Measure the idle time
   at the start and end of every episode (joint speed below a threshold), make a TRIMMED copy of
   `intuitive_pills_48_target` (keep ~0.5 s of rest at the start and end), and give me the training
   command for it (Phase 5). Never change the original dataset.
3. **Slow inference on this GPU:** measure smolVLA latency. Options: fewer flow-matching steps
   (`num_steps`), fp16 if it works on Turing, smaller image size, torch.compile only if it works on Windows.
   Show me the measured effect of each option.
4. **Demonstration speed:** the arm cannot move faster than my recorded demonstrations without retiming.
   Tell me honestly how fast my demos are (seconds per episode without idle time).
5. Robot-side settings (`max_relative_target`, motor P gains): only report them, do not change them without my OK.

### 3.4 Real-time perception and live camera view (item 7)

- A live window (OpenCV `imshow`, ~15 fps, own thread) showing the overhead camera with: hole circles,
  bin boxes, detected pill colour per hole, the arm's current phase, the target being executed, and the
  last thing the robot heard and said. Option to also show the wrist camera.
- **Continuous OpenCV detection** on the live frames (the existing `classify_pixels` + empty-holder reference in
  `robot/perception.py` work well: `look` showed a clear difference of ~95 for a pill vs ~1.4 for empty holes).
  Add temporal smoothing: a hole changes state only after it is stable for N frames.
- **Scene events**: pill added / removed / colour changed / holder empty. The robot announces them in speech
  ("I can see a red pill in the top left hole now"), with a debounce, never while I am talking and not
  while it is executing a task (the arm covers the holder then: ignore detections while the arm is over the holder).
- The agent always uses the latest live scene. Remove the "Let me take a look" snapshot step.
- **The VLM is NOT run on every frame** (seconds per call on this GPU). Use it on demand: unknown colours,
  OpenCV uncertain (e.g. white pill on the white holder), and "what do you see?" questions, on the latest
  frame. Note: in one test the VLM said "no pill" where OpenCV clearly saw one; check the crop and prompt.

### 3.5 A smart agent: the LLM plans, code only checks safety (item 3)

- Every user sentence goes to the LLM together with: the live scene (each hole: colour or empty, unsure flags;
  what is in each bin), what the robot did last, and the recent conversation.
- The LLM returns ONE JSON object, for example:
  `{"say": "...", "action": "chat" | "plan" | "ask" | "stop" | "cancel",
    "steps": [{"hole": "top right", "bin": 1}, ...], "question": "..."}`
- The LLM resolves meaning itself: counts ("put 2 in bin 1 and one in bin 2"), "all / both / the rest /
  the other one / the same bin", order, colours it has never seen, small talk, questions about the scene.
  It asks a question only when the sentence is really ambiguous. Few-shot examples in the prompt are fine;
  regex or keyword rules for understanding are NOT what I want.
- A **deterministic validator** (safety only, not understanding): every step's hole exists and has a pill,
  bins exist, no hole twice, no more steps than pills. If invalid: give the error back to the LLM once to
  repair, otherwise ask me. Before executing, the robot says the plan in one short sentence.
- The rule reader in `robot/language.py` may stay only as a fallback when Ollama is not running.
- Keep LangGraph as the agent framework (it works now: `Agent engine: langgraph`) and keep the JSONL explainability log.
- **Evaluation:** a list of at least 30 varied test sentences with scenes and expected plans
  (including my two examples above, chat-only sentences, and impossible requests). Run them against the real
  Ollama model and report accuracy and average reply time per model you tried. Keep the fake-LLM unit tests.

### 3.6 Load everything first, then real time (item 6)

- At start: connect robot and cameras, load the VLA + warm-up, load Whisper, warm the Ollama model(s)
  (`keep_alive: -1`, one dummy prompt), load Kokoro and warm it, open the live view. Only then greet.
- Nothing may be unloaded or reloaded during the session (remove the "free GPU before move" unloading if the memory plan allows it).
- **GPU placement plan** (see 3.7): give each heavy model its own GPU so nothing has to wait or be unloaded.
  Measure memory and speed per model, do not guess. Only if a GPU is too small: Whisper on CPU (int8),
  a smaller LLM (`qwen2.5:3b` vs `7b`; measure answer time and plan accuracy on the evaluation set),
  a smaller VLM (`qwen2.5vl:3b`).
- **Fast replies:** stream the LLM answer and start speaking the first sentence while the rest is generated.
- Targets (measure and report a latency table): reply starts within ~1.5 s after I stop speaking (chat);
  the arm starts moving within ~2 s after the robot announces the plan; no reload between pills.

### 3.7 Use the 4 GPUs (item 8)

- **Runtime placement** (adjust to what `nvidia-smi` shows), for example:
  GPU 0 = VLA (policy + RTC thread), GPU 1 = LLM (Ollama), GPU 2 = VLM (Ollama), GPU 3 = Whisper speech-to-text.
  Select GPUs with `CUDA_VISIBLE_DEVICES` / device ids per component. Ollama: check how to pin models to GPUs
  (e.g. one Ollama server per GPU on different ports with `CUDA_VISIBLE_DEVICES`, or Ollama's own scheduling);
  put the ports/GPU ids in config.yaml. Show me `nvidia-smi` during a running session as proof.
- With separate GPUs, the LLM can answer me WHILE the arm moves, without slowing the VLA. Verify that the VLA's
  control loop timing (inference latency, actions per second) does not get worse when the LLM/VLM/Whisper are busy.
- **Training on several GPUs:** find the new LeRobot's documented multi-GPU way (`accelerate launch` / its
  `accelerator` settings), test it, and give me the command. Note: if the GPUs are different models, the slowest
  one sets the pace; tell me what is best. Expected effect: shorter training time; report steps/s on 1 vs 4 GPUs.
- Two trainings can also run in parallel on different GPUs (for the model comparison, e.g. ACT on one GPU and
  smolVLA on another). Give me the commands for that too.

### 3.8 Always active, always listening agent (item 9)

Build the runtime as independent parts that run at the same time and talk through queues and events:

- **Ears:** the microphone is always on. Voice activity detection cuts my speech into utterances, Whisper
  turns them into text (own GPU), and each utterance goes into an input queue. Also while the arm moves and
  while the robot talks.
- **Brain (agent / LangGraph):** handles one utterance or event at a time, always with the CURRENT state:
  what the arm is doing right now (task, step x of y, phase), the task queue, the live scene, the last things said.
  The LLM decides the kind of message and the answer, for example:
  - small talk or a question ("what are you doing?", "how many pills are left?") -> answer immediately; the arm keeps working;
  - a new task during a task -> add it to the queue and say so ("Okay, after this I will put the blue pill in bin 1");
  - a change ("not bin 2, use bin 1", "skip the blue one", "cancel the rest", "do the red one first") -> change the
    queue or the plan safely and confirm it;
  - "stop", "wait", "pause", "continue" -> act on the arm right away (see emergency stop in 3.2). "Stop" must work
    even if the LLM is slow or Ollama is down: detect it directly from the speech text, not only via the LLM.
- **Hands (task executor):** owns the task queue, executes one step after the other through the persistent robot
  runtime (3.2), reports events (started, grasped, released, done, failed, stalled) back to the brain.
- **Eyes:** the live perception of 3.4; its scene events also go to the brain.
- **Mouth:** a speech queue with priorities (safety messages first). If I start talking while the robot talks,
  it stops talking and listens (barge-in).
- **Do not listen to itself:** the microphone will hear the robot's own voice and the motor noise. Prevent the robot
  from answering its own speech (ignore input while it speaks unless it is clearly me interrupting, or use echo
  cancellation; tell me if a headset is the practical answer). Ignore motor noise with the VAD settings.
- **Not every sentence is for the robot:** in the lab other people talk too. Make it configurable:
  (a) always listening, and the LLM decides whether a sentence was meant for the robot (it may ignore it), or
  (b) a wake word ("robot ...") as an option. Default (a), but a sentence that would move the arm must be clearly
  meant for the robot.
- Nothing may block: a slow LLM answer must never pause the arm, and a running arm must never delay an answer.
- Log every utterance, decision, queue change and arm event in the JSONL log with timestamps.
- Tests with a simulated arm and fake LLM: talking during a task, queuing a second task, changing the queue,
  "stop" during motion, and the robot hearing its own voice.

---

## 4. Rules for the code

- Keep everything configurable in `config.yaml` (models, thresholds, switch point, watchdog, live view on/off).
- Keep `python main.py chat --sim` working without robot or camera (a simulated arm, simulated scene and a
  simulated live view), so I can test the agent at my desk.
- Keep the old commands working in the new env where they still make sense; update `python main.py check`.
- Update `README.md` (simple English, step by step, from zero) and the tests. All tests must pass.
- Write a short `CHANGES_v2.md`: what changed, why, measured before/after numbers.

---

## 5. Phases (do them in this order; stop after each one for my test)

0. **GitHub repository (do this first).**
   - Repository name: **`Intuitive-Robot-Agentic-AI-and-VLA`** (GitHub does not allow spaces; it would turn
     "Intuitive Robot - Agentic AI and VLA" into dashes anyway). Description:
     `Intuitive Robot - Agentic AI and VLA: voice-controlled pill sorting with an LLM agent, VLM perception and a smolVLA policy on an SO-101 arm`.
   - Visibility: **private**. I can make it public myself later.
   - Login: use the GitHub CLI (`gh`). If it is not installed or not logged in, tell me and let ME run
     `gh auth login` in the browser. Never write a token or password into any file or command history.
   - Before the first commit, write a `.gitignore` so that these are NEVER committed (not even in history):
     - secrets: `.env`, `*.env`, `*.key`, `*.pem`, `*token*`, `secrets*`, `.huggingface/`, any credentials file;
     - big or personal files: `datasets/`, `outputs/` (trained checkpoints), `models/` (smolvla_base, Kokoro voice files),
       `logs/` (contains what I said), `data/*.png` (lab camera pictures), `recordings/`, `*.safetensors`, `*.onnx`,
       `*.bin`, `*.pt`, `*.pth`, `*.parquet`, `*.mp4`, `*.wav`;
     - third-party LeRobot copies: `lerobot/`, `lerobot_latest/` (write the exact LeRobot version and commit in the README instead);
     - backups and caches: `*.bak_beforemove`, `config_old.yaml`, `__pycache__/`, `.pytest_cache/`, `*.pyc`.
     Keep empty folders with a `.gitkeep` file and keep `data/scene.json` only if it contains no personal data.
   - **Secret check before every push:** list every file that will be pushed with its size, and search all of them
     for `hf_`, `ghp_`, `github_pat_`, `sk-`, `AKIA`, `api_key`, `apikey`, `token`, `password`, `secret`, `BEGIN PRIVATE KEY`.
     If anything looks like a real key, STOP and show me. No file over 50 MB.
   - Also check that no path or file reveals personal data beyond my name (e.g. no email addresses).
   - Add a `LICENSE` (MIT, author "Rahul Patil") and make sure `README.md` explains the project and the setup.
   - First commit = the project exactly as it works today, tag `v1-working`, push (with the tag).
   - Show me: the repository URL, the list of pushed files and the result of the secret check.
   - From then on: one commit per finished step, and push at the end of each phase, always with the same secret check first.

1. **Safety net + new env + latest LeRobot.** Env `robot_v2`, LeRobot latest, pinned requirements, all project
   tools ported, existing checkpoint checked, `nvidia-smi` report, model feasibility table.
2. **Persistent runtime + GPU placement.** GPU plan, robot plugin with target numbers, RolloutController + RTC,
   warm-up, stall detector, watchdog, emergency stop, no reload between moves (switch point `rest` first).
   Test: single moves, then 3 pills in a row.
3. **Live view + real-time perception + scene events.** One camera owner, shared frames.
4. **Always-listening agent + LLM planner + latency.** Ears / brain / hands / eyes / mouth running at the same time,
   task queue, talking during tasks, barge-in, not hearing itself, evaluation set, streaming replies, latency table.
5. **Shaking/speed + retrain.** Idle-time analysis, trimmed dataset, multi-GPU training command for me (new LeRobot),
   then `check-model` and `test-vla` comparison old vs new, then test the `release` switch point for continuous moves.
6. **Final:** README, CHANGES_v2.md, all tests green, a full demo checklist for me, final push.

**Start now:** do Phase 0. Then write your plan for Phase 1 into `PLAN.md` (short: steps, files, risks),
show it to me, and start Phase 1 right away. The "ask me first" rules of section 0 still apply
(arm motion, training, deleting, motor settings).

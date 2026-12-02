# Phase 4 report: always-listening agent + LLM planner + latency (26 Nov 2026)

Built and tested **without moving the arm**: unit tests with a simulated arm and a fake LLM,
the 38 evaluation sentences against the real LLM, and a full spoken run (Whisper + LLM + voice)
with the pretend arm. The test on your arm is yours, see "Your robot test".
Env `gpu`, `lerobot\`, the datasets and the calibration files were not changed.

## What I did

**Five parts that run at the same time** (`chat` and `voice`, also with `--sim`), joined by queues:

| Part | File | What it does |
|---|---|---|
| Ears | `robot/ears.py` | Microphone always on (own thread). Sentence start/end by loudness, the room level is learned all the time (motor noise raises it). **Whisper in its own process** on GPU 0, warmed up before the greeting. |
| Brain | `robot/agent.py`, `robot/planner.py`, `robot/session.py` | One thread takes your sentences in order. LangGraph: look -> LLM plan -> check -> (one repair) -> act. The JSONL log is kept. |
| Hands | `robot/hands.py` | The task queue. One pill at a time; new tasks wait; skip / change bin / reorder / cancel the rest. |
| Eyes | Phase 3 | unchanged |
| Mouth | `robot/mouth.py` | One speech queue: safety ("I stopped.") before answers and progress before scene news. |

**The LLM plans, the code only checks safety** (section 3.5). The LLM gets the STATE (each hole, what
the arm does now, the waiting steps, what is in each bin, the last bin, the open question, the last
4 turns) and answers with one JSON object: `action` (plan, ask, chat, cancel, stop, pause, resume,
home, goodbye, ignore), `say`, `mode` (add / replace) and `steps`. `check_plan()` then refuses a plan if:
- a hole does not exist, is empty, is being moved now, or is used twice;
- a bin does not exist, or **you never said that bin** (the bug of 26 Nov: "put green bottom left" -> bin 1);
- you named a colour and the pill has another one;
- a colour after "except / skip / leave / forget / don't move" would be moved;
- "the red ones in bin 1": a red pill would go to another bin;
- one colour has several free pills, you did not say which, and the plan takes only some ("which one?");
- mode replace silently drops a waiting step you did not remove.

A refused plan goes back to the LLM once with the reasons. Still refused -> the robot asks you. It never
moves on a refused plan. The old rule reader is used only when Ollama is down.
The robot announces every plan in one sentence ("Okay. I see the red pill in the top left hole. I will
put it in bin 2.") and the arm starts **at the same time** (it does not wait for the sentence to end).

**Talking during tasks.** Questions are answered while the arm moves. A new task during a task is
queued ("Okay. After this, I will ..."). Queue changes: skip a pill, change its bin, reorder, cancel the rest.
**Stop / wait / continue** are decided by fixed code from the text, without the LLM, and act at once:
- "stop" (also "halt", "stop now", ...): the arm stops at once and holds; waiting steps are dropped;
  plans the brain was still writing are thrown away (stop "epoch"). Then "go home".
- "wait" / "pause": if the arm has not left its rest pose, the move ends before it starts and waits
  in the queue; otherwise this pill is finished first. "continue" goes on.
- "stop" no longer ends the program: "goodbye" / "quit" do.

**Barge-in and its own voice.** If you start talking while the robot talks, it stops talking and
listens (you must be clearly louder than its voice at the microphone: `listen.barge_factor`).
Sentences that match what the robot just said are dropped (its own echo), and so are Whisper's
typical noise words ("thank you", "you"). A headset is the safest setup.

**Wake word** (`listen.mode: wake_word`, words `robot`, `hey robot`): only sentences that start with
it count. Default `always`: the LLM answers `ignore` for sentences clearly meant for another person
("Anna, are you coming to lunch?"). "Stop" always counts.

**Load everything first** (section 3.6): LLM (with the planner's fixed instructions, so Ollama keeps
them cached), VLM, Whisper (own process + one warm-up transcription) and the voice (warm-up + the
fixed safety sentences made in advance) load in parallel before the greeting. Ollama keeps the models
(`keep_alive: -1`).

**Streaming replies.** For chat and questions, the first sentence is spoken while the LLM still
writes the rest. The voice makes a text piece by piece (sentences; a long sentence once more at its
first comma or "and"), so the first piece plays while the next ones are being made.

### Problems found and fixed on the way

1. **Ollama put the LLM on the VLA's GPU.** The Ollama on this PC also uses Vulkan, and Vulkan ignores
   `CUDA_VISIBLE_DEVICES`: the "GPU 0" server loaded the LLM on GPU 1. Fixed with `OLLAMA_VULKAN=0`
   (`robot/gpu_plan.py`). Measured after the fix: the LLM is on GPU 0, loads in 3.1 to 3.4 s instead of 8.1 s,
   97 tokens/s.
2. **Ollama servers left running.** `eval-agent` returned early (model not pulled) before the part that
   stops its servers; the two servers kept the models on both GPUs for about an hour. I stopped them
   (only those two; your own Ollama app was not touched). Fixed, plus a safety net: every program
   now stops its servers when it ends, also after an error.
3. **"I stopped." was heard only 1.3 s after "stop".** The voice first finished making the
   sentence it was busy with. Now the safety sentences are made at start-up and a stop never waits.
4. **Whisper's first sentence took 2.2 s** (cold). Now a warm-up in its process: 0.4 to 0.6 s.
5. The voice made a whole text before playing it (1.5 s for three sentences). Now piece by piece.
6. **The VLM doubled the VLA's inference time** (they share GPU 1, see the GPU section). Now the VLM
   is not asked while the arm moves.
7. In env `gpu` the agent ran without LangGraph (older version, node name clash). Fixed.

## Evaluation set: 38 sentences against the real LLM (no arm)

`data/eval_sentences.json`: chat, questions about the table and the task, all your examples (3 red +
1 blue, "put 2 in bin 1 and one in bin 2"), except, sorting, ordinals, answers to the robot's
questions, impossible requests (no such pill, bin 3, empty holder), talk to another person, stop /
wait / continue / cancel / go home / goodbye, and queue changes during a move.
Score: **wrong move** = it would move a pill it should not, or to the wrong bin (the bad case).
**Asked** = it asked although it could have acted (safe). **Incomplete** = right pills to the right bins,
but some forgotten (safe).

| Model | Correct | Wrong moves | Incomplete | Asked instead | Repairs | Time per sentence (avg / slowest) | First word |
|---|---|---|---|---|---|---|---|
| **qwen2.5:7b-instruct** (used) | **37 of 38 (97.4 %)** | **0** | 0 | 1 | 3 | 0.53 s / 0.99 s | 0.07 s |
| qwen2.5:3b | 35 of 38 (92.1 %) | **0** | 1 | 2 | 5 | 0.36 s / 0.89 s | 0.06 s |
| qwen2.5:3b, before the new checks | 34 of 38 (89.5 %) | 3 | - | 1 | 2 | 0.33 s / 0.69 s | 0.06 s |

- The 3b model's 3 wrong moves ("skip the blue one" kept blue; "the red ones in bin 1" put a red one into
  bin 2; "do the red one first" dropped a waiting step) led to three new checks. With them, the 3b model
  makes no wrong move either: the checks catch the mistakes and the LLM repairs them, or the robot asks.
- The one 7b miss: "put the lavender one in bin 2" (purple pill): it asked which pill. Safe.
- Decision: **7b stays** (more correct, fewer repairs; 0.2 s slower).
- Files: `logs\eval_agent_qwen2.5_7b-instruct_20261126_160035.json`, `logs\eval_agent_qwen2.5_3b_20261126_145811.json`.

## Latency (python main.py latency, pretend arm, 26 Nov 16:13, final code)

Real spoken sentences (a male Kokoro voice plays you) -> Whisper (own process, GPU 0) -> LLM ->
voice. "Reply" = your last word -> the robot's voice starts. "Felt" adds the 0.7 s of quiet the ears
wait for before they know you finished (`listen.silence_s`).

| You said | Whisper | Brain (LLM to first sentence) | Voice made | **Reply** | Felt |
|---|---|---|---|---|---|
| Hello robot, how are you today? | 0.61 | 0.28 | 1.02 | 1.91 | 2.61 |
| What do you see on the table? | 0.45 | 0.39 | 0.92 | 1.77 | 2.47 |
| How many pills are in the holder? | 0.50 | 0.31 | 0.70 | 1.52 | 2.22 |
| Can you make me a coffee? | 0.52 | 0.28 | 0.69 | 1.48 | 2.18 |
| Put the red pill in bin 2. | 0.45 | 0.44 | 0.00 ("Okay." ready) | **0.89** | 1.59 |
| Stop! (during the move) | 0.34 | - (no LLM) | 0.00 (ready) | **0.34** | - |

- Median reply to chat: **1.65 s** (target ~1.5 s). Before the fixes of this phase: 2.23 s.
- Pick: the pretend arm got its move **0.89 s** after your last word, together with "Okay.".
- **Stop: the arm got the stop 0.34 s after the word ended** (Whisper 0.34 s; the decision itself
  takes under 1 ms, no LLM). "I stopped." starts at the same moment. Over 3 runs: 0.17 to 0.34 s.
- The biggest part left is the voice (Kokoro on the CPU, 0.6 to 1.0 s for the first piece).
- **On the real arm** the move start adds: the VLA's first action chunk (~0.5 s, Phase 2) and the
  **learned wait at rest** (Phase 3: 1.8 to 18.3 s). The target "arm starts ~2 s after the
  announcement" is therefore reached by the software (about 0 s after the announcement starts),
  but not yet by the model: that is Phase 5 (trimmed data, retraining).

## GPU placement and the VLA's speed under load (python main.py gpu-report, 26 Nov 16:07)

| GPU | What | Memory (nvidia-smi) |
|---|---|---|
| 0 | LLM qwen2.5:7b-instruct (100 % on the GPU, 107 tokens/s, load 3.1 s) | 4.5 GB |
| 0 | Whisper medium, **own process** (load + warm-up 3.3 s; 2.9 s of speech -> 0.3 s) | 2.1 GB |
| 0 | Windows desktop | 1.4 GB |
| 1 | smolVLA (one inference: 488 ms, 10 flow steps, sync) | 1.2 GB (2.8 GB with RTC) |
| 1 | VLM qwen2.5vl:7b (100 % on the GPU, load 4.1 s) | 5.1 GB |

With everything loaded: GPU 0 8.2 / 11.3 GB, GPU 1 7.8 / 11.3 GB. The Vulkan fix holds: the LLM is on GPU 0.

**The VLA's inference time while the others work** (15 inferences each):

| VLA on GPU 1 ... | median | p90 |
|---|---|---|
| alone | 485 ms | 505 ms |
| while the LLM writes (GPU 0) | 501 ms (+3 %) | 510 ms |
| while Whisper transcribes (GPU 0, own process) | 498 ms (+3 %) | 505 ms |
| **while the VLM looks (GPU 1)** | **1023 ms (x2.1)** | 1045 ms |
| while all three work | 1042 ms | 1061 ms |

The LLM and Whisper do not slow the VLA. **The VLM does**: it shares GPU 1. It cannot move to GPU 0
(4.5 + 2.1 + 1.4 + 5.1 GB > 11 GB). Fix: **the VLM is never asked while the arm moves**
(`vlm.pause_while_arm_moves: true`, `robot/perception.py`). During a move the eyes use OpenCV only and
an unsure colour stays "unsure" until the arm is back. The eyes already pause while the arm moves
(Phase 3), so in practice this only affects "what do you see?" asked during a move. With that rule, the
worst case during a move is the "LLM + Whisper" case: about +3 %.

## Files

New: `robot/planner.py` (prompt, STATE, plan checks, streaming), `robot/session.py` (the brain thread),
`robot/hands.py` (task queue), `robot/mouth.py` (speech queue), `robot/ears.py` (microphone, Whisper
process, quick commands, own-voice filter), `robot/eval_agent.py`, `robot/latency_report.py`,
`data/eval_sentences.json`, `tests/test_phase4.py`.
Changed: `robot/agent.py` (new brain), `robot/llm.py` (streaming, keep_alive, history),
`robot/speech.py` (piece-by-piece voice, stop, fixed sentences), `robot/perception.py` (no VLM while
the arm moves), `robot/runtime.py` (soft stop before
the arm leaves rest), `robot/language.py` ("stop" no longer ends the session), `robot/gpu_plan.py`
(OLLAMA_VULKAN=0, servers always stopped), `robot/gpu_report.py` (Whisper in its own process, "all at
once" row), `main.py` (chat/voice with the five parts, `eval-agent`, `latency`, `check`), `config.yaml`
(`listen`, `agent.history_turns`, `agent.stream_replies`, `keep_alive`), `README.md`, tests.

## Tests

`python -m pytest tests -q`: env robot_v2 **107 passed, 1 skipped**; env gpu (only run, nothing
changed there) **105 passed, 3 skipped**. The run in env gpu found one bug: its older LangGraph (0.2.60)
refused a graph node called like a state key, so the agent silently ran without LangGraph there.
Fixed (nodes are called `do_<step>` now).

New tests (`tests/test_phase4.py`, 31 tests, simulated arm + fake LLM): the plan checks (holes, bins
you said, colours, except/skip, "which one", colour -> bin, dropped waiting steps), the STATE message,
streaming, your counts example, impossible requests, unsure colour -> confirm, LLM down -> rules,
talk to others -> ignore, talking during a task, a task during a task (queued), skip / change bin /
cancel the rest, **stop while the LLM is still thinking** (the late plan is thrown away), pause before
the arm leaves rest, continue, go home, goodbye, wake word, quick commands, own voice, barge-in and
motor noise in the sentence detector, speech priorities, the piece-by-piece voice (stop does not wait,
safety sentences ready), the evaluation scoring, the VLM pause.
`tests/test_runtime_v2.py` +2: a soft stop at rest cancels without moving; after leaving rest the pick
is finished.

## Your robot test

```
conda activate robot_v2
cd E:\Rahul\Intuitive_Robot
```

1. **Setup check** (no arm movement): `python main.py check`. New lines: `Listening: always ...`,
   `Whisper medium: own process, GPU 0`, `Planner: the LLM plans ...`, `Evaluation sentences: 38`.

2. **Desk test, typing** (NO arm): `python main.py chat --sim red,red,red,blue`
   - `pick all the red pills, put 2 in bin 1 and one in bin 2` -> it announces and the pretend arm
     starts. **While it moves**, type `what are you doing?` -> it answers at once.
   - While it moves: `and then the blue one to bin 2` -> "Okay. After this, I will ...".
   - `stop` -> "I stopped." at once, the waiting steps are dropped. Then `go home`.
   - `put the red pill in bin 1` with several red pills left -> it asks which one.
   - `put green bottom left` (after `!put green bottom left`) -> it asks which bin.
   - `goodbye` ends.

3. **Desk test, speaking** (NO arm, use a headset if you have one): `python main.py voice --sim`
   - Wait for `[listening all the time (always) ...]`. Speak normally, also while the robot talks:
     it should stop talking when you start (barge-in) and answer you.
   - Say `what do you see?`, then `put the blue pill in bin 2`, and while the pretend arm moves
     `what are you doing?`, then `stop`.
   - Talk to someone else in the room ("Anna, are you coming to lunch?"): it should stay silent.
   - Check that it does **not** answer itself (with loudspeakers). If it does, tell me, and try with
     a lower speaker volume or a headset.

4. **On the arm** (the program asks *"Ready? Arm will move."* first): pills in TOP LEFT (red),
   TOP RIGHT (red), BOTTOM LEFT (blue); bins empty; hand near the power switch.
   `python main.py chat` (and later the same with `python main.py voice`)
   - `put the red pill from the top left in bin 1`. While the arm moves: `what are you doing?`
     -> answer while it moves.
   - During that move: `then the blue one to bin 2` -> queued, done after the first pill.
   - Next task, and while the arm is on its way: `stop` -> the arm stops at once and holds.
     Then `go home` -> it drives home slowly.
   - `wait` right after a new task (before the arm leaves rest) -> it does not start; `continue` -> it starts.
   - **Esc** still stops the arm at any time. `goodbye` ends.

**Please send me:** the console output, the newest `logs\session_*.jsonl` (every sentence, decision,
queue change, arm event and the `latency` lines are in it), and anything odd: a wrong move, a reply that
felt slow, the robot answering itself, a "stop" that was not heard.

## Open problems and risks

1. **Not yet tested with your microphone and speakers.** Barge-in and the own-voice filter use
   thresholds from tests with recorded numbers. If the robot answers itself or does not hear you while it
   talks, tell me; first fix: a headset, or `listen.barge_factor`.
2. **The learned wait at rest** (1.8 to 18.3 s on the robot) still delays the arm: Phase 5.
3. Reply time ~1.6 s (plus the 0.7 s of quiet). Faster needs a faster voice (Kokoro runs on the CPU;
   the GPU build of onnxruntime is not installed, and I did not change the env) or a shorter `silence_s`.
4. "Pause" while the arm is already on its way finishes the current pill first (stopping mid-air would
   drop the pill). "Stop" stops at once.
5. A plan that fails the checks twice makes the robot ask instead of acting: safe, but sometimes
   it asks when it could have acted (1 of 38 in the evaluation).
6. Whisper medium sometimes mishears short words; "stop" is matched from a list of forms
   ("stop", "stop now", "halt", ...). The Esc key and the power switch always work.

## Next: Phase 5

Shaking / speed + retraining: idle-time analysis of the recordings, a TRIMMED copy of the dataset
(the original stays unchanged), the multi-GPU training command for you, then `check-model` and
`test-vla` old vs new, then the `release` switch point for continuous moves.

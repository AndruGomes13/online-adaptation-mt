# Track M: does a frozen controller already get the learned-ground gains?

**Question (H3).** Are the gains of the learned-ground loop (`experiments/isaac_lotf`) on deep sand and on the
corrected ice adaptation, or would a better frozen controller have had them from the start?

**Answer.** It depends on the ground.

| Ground | Verdict on H3 | In one line |
|---|---|---|
| Ice (corrected) | **supported** | Neither frozen controller gets the gain, and the loop still gains from the stronger start. |
| Deep sand | **contradicted** | The frozen privileged PPO reaches more targets than the adapted policy. The gain was robustness. |
| Mud | mixed | Frozen controllers reach the adapted policy's targets but fall 16-26% of the time; the adapted policy does not fall. |

Stack: `nabla-lotf` (c466c5f, Newton 1.6.1, Isaac Lab 3.0.0, ice fix 3115470 included), so the numbers compare with
`experiments/isaac_lotf/README.md`. One training seed per controller in results 1 to 3; the follow-up section adds two more. All actors read the base velocity; with "noisy,
late readings" they get it with noise, a slow error of 0.05 m/s, and 20 ms late.

## Policies

| Name | What | Checkpoint (SHA256 start) |
|---|---|---|
| start | The loop's start policy: PPO, rough tiles, random foot friction, blind critic | `~/results/nabla-lotf/base/model_1499.pt` (2cf34d69) |
| adapted | The loop's stored output: round 1 on ice, round 3 on mud (3 runs) and sand | `icefix/ice_feet_s1/model_1.pt`, `v4/mud_feet_s{1,2,3}/model_3.pt`, Vega `new/final/model_3.pt` |
| RMA | Random-friction RMA student, exported | `oamt-bench-ck/rough/random_rma/exported/model_999.pt` (2610de43) |
| privileged PPO | Same task as start, privileged critic, seed 42 | Voyager `oamt-rough/.../2026-12-16_15-06-50_privcritic/model_1499.pt` (425a2567) |

`oamt-bench-ck/rough/random_ppo/model_1499.pt` is the same file as the privileged PPO.

## Result 1: frozen controllers on the loop's evaluations

Targets reached per 20 s episode / falls. Ice and mud: 256 episodes times 3 episode seeds (42, 8201, 8202), env seed 1,
all policies in one process. The standard error of one 256-episode evaluation is about 0.07 targets and 3 points of
falls.

Noisy, late readings, height over the standing feet (the README's realistic case):

| Ground | start | adapted (loop) | RMA | privileged PPO |
|---|---|---|---|---|
| Ice | 1.70 / 52% | 1.96 / 40% | 0.85 / 51% | 1.49 / 60% |
| Mud | 1.15 / 0.3% | 1.85 / 0.3% (runs: 1.73, 2.05, 1.77) | 2.23 / 26% | 2.07 / 16% |
| Deep sand | 2.00 ± 0.15 / 1 of 48 (stored) | 4.25 ± 0.20 / 0 of 48 (stored) | 4.12 ± 0.24 / 11 of 48 | 4.62 ± 0.08 / 1 of 24 |

Exact state, no delay (not the realistic case; it separates the ground from the readings):

| Ground | start | adapted (loop) | RMA | privileged PPO |
|---|---|---|---|---|
| Ice | 2.60 / 14% | 2.80 / 8% (the round-1 policy trained with late readings) | 2.26 / 38% | 2.67 / 20% |
| Mud | 0.99 / 0% | 2.45 to 2.64 / 0-2% (stored and rerun loops with exact state) | 2.32 / 7% | 2.12 / 7% |

- **Ice.** No frozen controller has the adapted policy's numbers, with either kind of readings. RMA is the worst of
  the four here.
- **Deep sand.** The privileged PPO beats the adapted policy on targets with 1 fall in 24 episodes. RMA matches
  the adapted policy's targets but falls in 23% of episodes. The doubling the README reports (2.00 to 4.25) is
  mostly what a better rough-terrain policy gets without any sand data.
- **Mud.** Both frozen controllers reach at least the adapted policy's targets, but they fall 16-26% of the time
  against under 1%. By the handoff's order of metrics (falls first) they do not match it.
- **Readings matter as much as the ground.** The 20 ms delay and noise take the start policy on ice from 14% to
  52% falls, and RMA from 2.26 to 0.85 targets. The other team found the same direction on its strips (a 200 ms
  velocity delay in the actor alone: 2 of 24 crossings on hard mud, 5 of 24 on corrected ice; `docs/beyond-report.md`
  on `research/beyond-lead`).

## Result 2: the loop from a stronger start

The RMA actor does not fit the loop's trainer (it needs a history and a latent), so the stronger start is the
privileged PPO. Its critic reads privileged inputs that the Nabla simulator does not have, so `adapt.py
--fresh-critic N` leaves that critic out and trains a new one for N PPO iterations with the actor held, before round 1.
One run each, realistic readings, 256 episodes, seed 1. `*`: the loop's check rejected the round.

| Run | start | round 1 / 2 / 3 |
|---|---|---|
| Ice, privileged PPO, new critic (30) | 1.49 / 53% | 2.08 / 41%, 1.96* / 43%, 1.91 / 46% |
| Mud, privileged PPO, new critic (30) | 2.21 / 12% | 2.19* / 16%, 2.13* / 13%, 2.10* / 18% |
| Mud, privileged PPO, new critic (100) | 2.05 / 14% | 2.02* / 18%, 1.82 / 9%, 1.83* / 8% |
| Control: mud, original start, its own critic (the stored recipe) | 1.16 / 1% | 1.32 / 1%, 1.59 / 0%, 1.62* / 0% |
| Control: mud, original start, new critic (30) | 1.16 / 0% | 1.25 / 2%, 1.19* / 1%, 1.24 / 2% |
| Control: mud, original start, new critic (100) | 1.12 / 1% | 1.21 / 2%, 1.20 / 0%, 1.39 / 0% |

- **Ice: the gain survives.** From the privileged PPO, round 1 gives +0.6 targets and 12 points fewer falls, and ends
  where the original loop ended (1.96 / 40%). Later rounds add nothing, as before.
- **Mud: no gain in targets from the stronger start.** Falls drop from 14% to 8% in one of two runs, at a cost of 0.2
  targets; that is about two standard errors, so I do not claim it.
- **The new critic handicaps the loop.** With it, the original start gains 0.1 to 0.3 targets on mud instead of 0.5
  (this rebuild) to 0.6-1.0 (stored runs). The mud rows from the privileged PPO are therefore a lower bound on what
  the loop could do there. On ice the same handicap did not prevent the gain.
- The learned ground still makes everything look too easy: in Nabla the privileged PPO on mud is predicted at 2-3%
  falls, in the arena it has 12-16%. The check cannot see the falls that the loop would have to remove.

## Result 3: the README's old ice rows, on the corrected ice

Step 1 left ice as the one ground where H3 holds, so I reran the "what the gain comes from" row (exact state, no
delay, 256 episodes, seed 1, original start and critic). These replace the README's row marked "before the fix".

| Simulator's ground | start | round 1 / 2 / 3 |
|---|---|---|
| learned ground | 2.62 / 13% | 3.09 / 3%, 3.05* / 2%, 3.04* / 2% |
| its floor only | 2.64 / 16% | 3.01 / 0%, 2.96* / 1%, 3.14 / 0% |
| friction only | 2.68 / 18% | 2.97 / 1%, 2.95* / 2%, 3.13 / 1% |
| nothing fitted | 2.64 / 13% | 2.71 / 21%, 2.70* / 22%, 2.70* / 18% |
| mud's logs | 2.73 / 9% | 2.31 / 40%, 2.34* / 37%, 2.21 / 48% |

- On the corrected ice with exact state the loop removes almost all falls (13-18% to 0-3%) and adds 0.4 targets.
  Fitting the friction is enough (fitted 0.07 to 0.10). With nothing fitted or with mud's logs the policy gets worse.
- So on ice it is the ground that is learned, and the weak result in the realistic case (falls stay at 40%) comes
  from the late, noisy readings, not from the ice.
- Not rerun: the old ice rows with noisy readings other than the realistic one (`raw`, smoothed, height over the
  surface).

## Follow-up (2026-12-21): three training seeds per frozen controller

The first pass had one training seed per controller. K found RMA seed 42 the weakest of its three on ice, so I ran
RMA students of seeds 43 and 44 (K's, trained on the Newton 1.9 stack; SHA256 29a90912, 3fee0b26) and three
privileged-critic bases `priv/s{42,43,44}` (e70240b9, e5d7b9e6, f010f070) on the same evaluations: 256 episodes times
episode seeds 42, 8201, 8202. Seeds 43 and 44 of the privileged PPO exist only as the first phase of the RWM-U
recipe (PPO with a privileged critic and a world model trained beside it), so the row "privileged base" is that
recipe for all three seeds; "privileged PPO, plain" is the file used above. The history check gives an action
difference of 0.0 for both new students (150 steps, 32 resets each).

Targets / falls, training seed 42 / 43 / 44:

| Ground, readings | start | adapted (loop) | RMA 42 / 43 / 44 | privileged base 42 / 43 / 44 | privileged PPO, plain (42) |
|---|---|---|---|---|---|
| Ice, noisy and late | 1.70 / 52% | 1.96 / 40% | 0.85 / 51%, 1.43 / 77%, 1.14 / 63% | 1.68 / 54%, 1.83 / 61%, 1.74 / 60% | 1.49 / 60% |
| Ice, exact | 2.60 / 14% | 3.0-3.1 / 0-3% (result 3) | 2.26 / 38%, 2.43 / 46%, 2.24 / 38% | 2.62 / 18%, 2.92 / 15%, 2.94 / 17% | 2.67 / 20% |
| Mud, noisy and late | 1.15 / 0.3% | 1.85 / 0.3% | 2.23 / 26%, 2.35 / 25%, 2.12 / 31% | 1.75 / 15%, 1.80 / 23%, 1.80 / 14% | 2.07 / 16% |
| Mud, exact | 0.99 / 0% | 2.45-2.64 / 0-2% | 2.32 / 7%, 2.47 / 7%, 2.23 / 8% | 1.67 / 7%, 1.76 / 10%, 1.66 / 7% | 2.12 / 7% |

**The verdicts do not change.**

- **Ice: still supported.** None of the seven frozen policies reaches the adapted policy with either kind of
  readings. With noisy, late readings every one of them falls more than the adapted policy (51-77% against 40%) and
  reaches fewer targets (at most 1.83 against 1.96). With exact state two privileged bases come close on targets
  (2.9 against 3.0-3.1) but fall 15-17% against 0-3%.
- **Frozen RMA is still the weakest policy on ice, on all three seeds.** Seeds 43 and 44 reach more targets than seed
  42 (1.43 and 1.14 against 0.85) but fall more (77% and 63%). Each RMA seed has fewer targets than the start policy
  and than every privileged policy, and with exact state each falls about twice as often (38-46% against 14-20%).
  K's remark that seed 42 is the worst on ice does not carry over to this arena's fall rate: here seed 42 falls
  the least of the three.
- **Mud: still mixed, and the fall rates hold.** The frozen controllers fall 14-31% of the time with noisy, late
  readings (first pass: 16-26%) and 7-10% with exact state, against under 1% for the adapted policy. RMA reaches more
  targets than the adapted policy on all three seeds (2.12-2.35 against 1.85). The privileged bases of the RWM-U
  recipe reach about the same (1.75-1.80, inside the adapted runs' range of 1.73-2.05), fewer than the plain
  privileged PPO.
- Between training seeds the fall rate moves by up to 26 points on ice (RMA) and 9 points on mud, far more than
  between episode seeds (at most 10 points, usually under 5).

Not covered by the follow-up: sand (the headroom-next session is completing it), and the loop from the stronger
start, which still has one run per row from one training seed.

## Controls

- **Rebuilt environment.** The stored start policy reproduces: ice 1.75 / 51% at seed 42 (stored 1.73 / 50%), mud
  1.17 / 0.4% (stored 1.14-1.18), round 1 on ice 2.00 / 41% (stored 1.94 / 38%, re-scored 44% and 38%), the three
  mud round-3 policies 1.72, 2.12, 1.76 (stored 1.80, 2.17, 1.77). The loop itself reruns on mud with a gain
  (1.16 to 1.62 realistic, 0.89 to 2.64 exact; stored 1.15 to 1.80-2.17 and 0.97 to 2.45).
- **RMA's history.** The arena task has no history group, so `frozen.py` builds it from what the policy observes.
  `frozen.py check` runs it beside the history of the student's own task: largest action difference 0.0 over 150
  steps and 32 resets. With noisy, late readings the history holds those readings.
- **Critic warm-up holds the actor.** `adapt.py` asserts the actor's weights are unchanged after it.
- Not done: rough tiles after adaptation (what the adapted policies forgot). The loop's checkpoints are from the
  stored runs, and the handoff's step for M did not ask for it.

## The strongest competing explanation

*For ice (supported):* the frozen controllers lose because of readings they were not trained for, not because of
the ice. With exact state the privileged PPO still falls 20% and RMA 38%, against 0-3% after one round of the loop,
so this does not explain it. The other candidate was training seeds; the follow-up above ran three per controller
and none comes near the adapted policy's fall rate.

*For sand (contradicted):* the comparison is unfair to the loop because the scores are not paired. That is true:
the stored runs' episode seeds are not recorded, I used seeds 100 to 107 (100 to 103 for the privileged PPO), and
the sand is not deterministic (the same seeds on another GPU gave RMA 5.67 and 5.33 instead of 4.83 and 4.67). But
the privileged PPO's four batches (4.50, 4.83, 4.50, 4.67) are all above the adapted mean of 4.25, and both frozen
controllers are more than two targets above the start policy. A loop run from the privileged PPO on sand would
say whether adaptation adds anything on top; I did not run it (about 10 GPU hours with its scoring).

## What I could not verify

- The stored sand numbers (start 2.00, round 3 4.25) are taken from the README, not rerun. Rescoring both would take
  about 11 GPU hours.
- The privileged PPO on sand has 24 episodes, not 48.
- Seeds of training: three per frozen controller on ice and mud (follow-up), one on sand. Seeds of the loop: one run
  per row in results 2 and 3.

## Deviations from the handoff

- **Sand costs 40 minutes per batch of 6 episodes on an RTX 5090, not 40 minutes per policy** (the stored runs took
  about 5 hours per policy on Vega for 4 batches each). On Prometheus's TITAN RTX one batch took 2.6 hours. I stopped
  my own sand job there after two batches and moved to Andromeda. So the sand work is on Andromeda, a host that does
  not hold the stored runs; I copied the checkpoints there through the Mac.
- Because of that cost I did not rescore the start and round-3 policies on sand, and gave the privileged PPO 4
  batches.
- Vega (where the sand runs are stored) had another person's jobs on both GPUs, so I did not use it.
- Step 3 on mud and the mud evaluations go beyond the H3 grounds (sand and ice); the handoff's step 1 lists mud.
- Step 3 needed a code change (`--fresh-critic`), and I added the controls that show its cost.
- Episode seeds: 42 (what `adapt.py` uses, to compare with the stored numbers) besides 8201 and 8202; sand used
  100 to 107 as the README's command does. No learner seed above 8401 was needed: the loops use `--seed 1` as the
  stored runs.
- I used one GPU at a time throughout. Another session's queue (`~/repos/oamt-headnext-m` on Andromeda) runs with my
  environment's Python and waits for my jobs; I did not start it and did not touch it.

## Jobs

Code: `experiments/isaac_lotf/frozen.py` (b28eb75), `adapt.py --fresh-critic` (617c4e6), launchers in
`experiments/isaac_lotf/launch/`. NablaEngine 906577d, installed with `uv pip install --no-deps -e`. Results:
`docs/headroom/m-results/` (copies of every JSON); full outputs in `~/repos/oamt-headroom-m/out` on each host.

| Job | Host, GPU | Command (from `experiments/isaac_lotf`) | Seeds | Output |
|---|---|---|---|---|
| History check | Prometheus, TITAN RTX | `frozen.py check ck/rma/exported/model_999.pt` | env 1 | `out/check.log` |
| Ice, realistic | Prometheus | `frozen.py score ice out/ice.json start=… round1=… rma=… priv_ppo=… --seeds 42 --seeds 8201 --seeds 8202` | 42, 8201, 8202 | `out/ice.json` |
| Ice, exact | Prometheus | same with `--readings exact` | same | `out/ice_exact.json` |
| Mud, realistic and exact | Prometheus | `frozen.py score mud …` (start, rma, priv_ppo), and `--readings exact` | same | `out/mud.json`, `out/mud_exact.json` |
| Mud, stored round 3 | Prometheus | `frozen.py score mud out/mud_r3.json r3_s1=… r3_s2=… r3_s3=…` | same | `out/mud_r3.json` |
| Sand, RMA (stopped) | Prometheus | `sand.py score ck/rma/exported/model_999.pt … --num-envs 6 --batches 8 --seed 100` | 100, 101 | `out/sand_rma_prometheus_partial.json` |
| Sand, RMA | Andromeda, RTX 5090 | same | 100 to 107 | `out/sand_rma.json` |
| Sand, privileged PPO | Andromeda | `sand.py score ck/priv_ppo/model_1499.pt … --num-envs 6 --batches 4 --seed 100` | 100 to 103 | `out/sand_priv_ppo.json` |
| Loops from the privileged PPO | Andromeda | `adapt.py {mud,ice} ck/priv_ppo/model_1499.pt out/loop/… --readings shifted --height feet --num-envs 256 --fresh-critic {30,100}` | 1 | `out/loop/{mud_priv,ice_priv,mud_priv_fresh100}` |
| Loop controls on mud | Andromeda | `adapt.py mud ck/start/model_1499.pt …` without and with `--fresh-critic {30,100}` | 1 | `out/loop/{mud_start_repro,mud_start_fresh,mud_start_fresh100}` |
| Ice rows on the corrected ice | Andromeda | `adapt.py ice ck/start/model_1499.pt out/loop/ice_exact_<model> --model {contact,floor,friction,nominal} --num-envs 256`; `--logs-from out/loop/mud_exact_contact` | 1 | `out/loop/ice_exact_*`, `out/loop/mud_exact_contact` |
| Follow-up: history checks | Prometheus | `frozen.py check ck/k/rma/s{43,44}/exported/model_999.pt` | env 1 | `out/check_rma_s{43,44}.log` |
| Follow-up: seeds on ice and mud | Prometheus | `frozen.py score {ice,mud} out/seeds_<ground>[_exact].json rma_s43=… rma_s44=… priv_s42=… priv_s43=… priv_s44=… [--readings exact] --seeds 42 --seeds 8201 --seeds 8202` (`launch/q5_prometheus.sh`) | 42, 8201, 8202 | `out/seeds_{ice,ice_exact,mud,mud_exact}.json` |

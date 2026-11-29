# Activation-memory budgeting for FastVideo Wan training on Ascend 910B2C and NVIDIA H200

At the same 24+30 block layout, moving student backward ahead of critic training cut Ascend updates from **2.78 s to 1.25 s** and removed two allocation retries per update. On H200 the same change saved **7.00 GiB of peak reserved memory**. With the full device available, it increased mean step time by **4.14%** on that layout. With the CUDA caching allocator capped at **65 GiB**, it eliminated both retries and shortened the step by **17.04%**. In separate deterministic replays on each device, gradients, updated parameters and AdamW state matched element for element. [Ascend evidence](https://github.com/Gxj230958/FastVideo/tree/d723950099a34a58dcf8ba3baa96a93edf11a9bb/examples/train/activation_memory/role_schedule) · [H200 evidence](https://github.com/Gxj230958/FastVideo/tree/974761c228062cdc523fd54d1fb3bfd214c0536c/examples/train/activation_memory/role_schedule/h200)

![Paired changes in step time for two Ascend inputs and three H200 memory and layout conditions](figures/schedule_effect.svg)

**Figure 1. Early student backward under different memory conditions.** Each circle compares two fresh timing processes matched by physical card on Ascend or by round on one H200. The bar gives 100 × (mean early time / mean original time − 1). Each process timed five updates on Ascend or ten on H200 after five warmups. All layouts save 24 student and 30 critic blocks. “Transferred” uses the Ascend solver's exact block positions on H200. The local H200 solver chooses different positions. [Vector PDF](figures/schedule_effect.pdf) · [Ascend process means](role_schedule/processes.csv) · [H200 timing records](role_schedule/h200/raw/)

The same **53.142 GiB** peak allocation produced **2.80 s** and **1.29 s** mean updates in Wan2.1-1.3B DMD2 training on Ascend 910B2C. A model of activation lifetimes found layouts within budget. Timing a shortlist delivered a **2.16× speedup** against the additive solver, and a targeted synchronization experiment explained the gap. Draining queued device work before a slow critic interval took less than a millisecond. The following allocation still stalled, and independent allocator counters showed repeated cache flushes releasing about **10.6 GiB** at one forward boundary. On NVIDIA H200, device-local calibration met all three tested allocated-memory budgets.

In a prospective test on two clips, a two-block edit removed a known local retry while leaving the whole update at two retries. The late edit beat the early edit by 40–49 ms on average. The planner and shortlist are separate FastVideo contributions. The intervention study and measurements are available in this research branch. [Planner PR #2055](https://github.com/hao-ai-lab/FastVideo/pull/2055) · [Selector PR #2120](https://github.com/hao-ai-lab/FastVideo/pull/2120) · [Reproduction and raw measurements](stall_study/)

## What the planner measures

FastVideo chooses a policy for each transformer block before FSDP2 wraps the model. A block can retain activations, recompute them during backward, or offload them to host memory. The profiler measures fixed device storage and the additional storage each choice requires over the training step. At each event, the planner constrains their sum to the byte budget. A mixed-integer solver then minimizes the sum of the selected block costs. Modeling the sequence matters in DMD2, where trainable student and critic graphs overlap with scoring by a frozen teacher. The role profile covers 127 events through clipping and both optimizer updates. [Planner and profiling guide](https://github.com/Gxj230958/FastVideo/tree/125aae85a57a083979ac357e49fad3dd21705054/examples/train/activation_memory)

The experiments use batch size one per device, FP32 master parameters, BF16 computation and 256 × 448 video inputs. A measured update includes forward, backward, optimizer updates and device synchronization. The memory metric is the largest allocated-byte count during a timed update, expressed in GiB (2³⁰ bytes). With this definition, saving 25 of 30 blocks on Ascend allowed 17-frame single-role training to run in 471.82 ms at 23.498 GiB. Full recomputation took 554.91 ms and saving every block used 24.885 GiB. Earlier integration tests also exercised gradients, AdamW state restoration, two-rank execution and sampling from an updated checkpoint. [Native training results](https://github.com/Gxj230958/FastVideo/blob/125aae85a57a083979ac357e49fad3dd21705054/docs/training/activation_memory.md)

![Student and critic graph lifetimes across the five stages of the original and early-backward updates](figures/graph_lifetimes.svg)

**Figure 2. Which training activations are live together?** Each strip spans the stages in which a role needs saved activations. In (a), both graphs are live once the critic loss has been built. In (b), student backward frees its saved activations before critic training begins. The critic uses a fresh student sample generated with gradients disabled. Both optimizers still update after both gradients are ready. The columns indicate execution order and have no time scale. [Vector PDF](figures/graph_lifetimes.pdf) · [Implementation and numerical replay](role_schedule/)

## From an additive prediction to a measured shortlist

The fitted additive model predicted 1192.46 ms for a solver layout retaining 24 student and 30 critic blocks. Its measured update took 2757.26 ms. A paired trace against the tuned manual reference localized 97.7% of the device-stream time difference to two intervals. The interval starting at critic forward block 18 averaged 764.49 ms versus 4.56 ms under the manual layout. At critic backward block 20 the corresponding means were 706.54 and 8.90 ms. In both traced backward steps, the host spent about 700 ms in `empty_tensor`. These intervals include adjacent FSDP transitions. [Original paired trace](stall_study/prior/b1_event_gap.json)

Two low-cost corrections were tested on the same six held-out Cosmos layouts. A bilinear student–critic interaction had a maximum absolute relative error of 73.5%. A threshold on the total number of saved blocks reduced the median absolute relative error to 1.51%, but its maximum remained 56.1%. For 15 student and 30 critic saves, the threshold model predicted 1297.22 ms against 2953.00 ms measured. A good typical prediction still left enough error to select an expensive configuration. [Held-out fits](stall_study/prior/b1_time_model.json)

The selector enumerated 56 uniformly spaced student/critic layouts, filtered all 56 against the event-level budget, and benchmarked 18 of the 54 feasible layouts on Cosmos. Each candidate received two warmup updates and five timed updates. The winning 24+16 layout averaged 1350.12 ms on Cosmos. After freezing the choice, three fresh processes evaluated it on hiker with five warmups and five timed updates each. [Candidate matrix](stall_study/prior/b1_shortlist_matrix.json)

**Table 1. Ascend reference layouts and shortlist validation.** All four layouts peaked at 53.142 GiB allocated.

| Layout | Mean update (ms) |
|---|---:|
| Full recomputation | 1,497.69 |
| Manual periodic | 1,318.19 |
| Additive solver, 24+30 | 2,757.26 |
| Measured shortlist, 24+16 | **1,300.42** |

The three shortlist evaluation means were 1296.25, 1311.88 and 1293.14 ms, all within the 1450 ms target. The selected layout recovered the performance of the manual reference. [Original validation](stall_study/prior/b1_validation.json) Its 2.12× speedup is relative to the earlier additive solver.

## Why two layouts with the same peak take different times

We replayed the solver's exact nonuniform 24+30 map, the periodic 15+15 reference and the frozen 24+16 winner. Two controls fixed the critic at 30 saves and retained either the odd or the even student blocks. All five passed the original event-level 54 GiB screen. On each of three physical 910B2Cs we ran one fresh process per layout with the same model, seed (2026), input, expandable-segment allocator, five warmup updates and five timed updates. Layout order varied by card. Uninstrumented runs timed complete synchronized updates. Across both videos, the study used 75 single-device processes on six physical 910B2Cs, with 120 uninstrumented, 72 profiler and 30 counter-only measured updates. The unit of replication was a fresh process. [Exact maps and reproduction](stall_study/) · [Process means](stall_study/evidence/processes.csv)

**Table 2. Matched layout timings on three Ascend cards.** Card columns give five-update process means in milliseconds. Every row reached 53.142 GiB allocated. Reserved memory is the maximum over the corresponding runs.

| Clip | Layout | Card 0 | Card 1 | Card 2 | Mean (ms) | Reserved (GiB) |
|---|---|---:|---:|---:|---:|---:|
| Hiker | Solver, 24+30 | 2,825 | 2,784 | 2,780 | 2,796.61 | 60.369 |
| Hiker | Shortlist, 24+16 | 1,301 | 1,285 | 1,292 | 1,292.58 | 60.072 |
| Hiker | Manual, 15+15 | 1,400 | 1,409 | 1,388 | 1,398.66 | 57.381 |
| Hiker | Odd student blocks, 15+30 | 3,026 | 3,015 | 3,051 | 3,030.52 | 60.369 |
| Hiker | Even student blocks, 15+30 | 3,006 | 3,013 | 3,006 | 3,008.36 | 60.369 |
| Cosmos | Solver, 24+30 | 2,777 | 2,765 | 2,795 | 2,779.02 | 60.354 |
| Cosmos | Manual, 15+15 | 1,390 | 1,401 | 1,407 | 1,399.17 | 57.381 |

Moving all 15 student saves by one block changed mean step time by 22 ms. Keeping the same odd student blocks and switching the critic from 30 saves to 15 reduced it by 1632 ms. The exact block map also matters for feasibility. Replacing the solver's original 24+30 positions by a uniform 24+30 map would predict 54.077 GiB, above budget. With the other study workers stopped, a serial check on card 0 reproduced the ranking: 2762 ms for the solver, 1400 ms for manual and 1282 ms for the selected layout.

### Move the wait to a known point

If a host allocation spent 700 ms waiting solely for work already submitted at block entry, a device-wide synchronization immediately before that interval should absorb most of the delay. We timed this barrier and the following host interval separately. A no-barrier trace, the corresponding manual layout and a barrier at adjacent backward block 21 supplied controls. Reverse traversal visits block 21 immediately before 20. Each cell below uses three fresh processes with two traced updates after five warmups. [Step-level timings and operator self times](stall_study/evidence/events.csv)

**Table 3. Host time around a device-wide synchronization.** All times are milliseconds. Each cell averages two traced updates in each of three processes. The no-barrier interval comes from separate runs.

| Clip | Layout | Critic block | Interval without barrier | Barrier wait | Interval after barrier |
|---|---|---|---:|---:|---:|
| Hiker | Solver | Forward 18 | 759.58 | 0.08 | 759.69 |
| Hiker | Manual | Forward 18 | 4.57 | 0.09 | 4.57 |
| Hiker | Solver | Backward 20 | 714.60 | 0.39 | 719.97 |
| Hiker | Manual | Backward 20 | 10.13 | 1.84 | 9.74 |
| Cosmos | Solver | Backward 20 | 717.92 | 0.45 | 726.11 |

At solver backward 20, `empty_tensor` accounted for 713.82 ms of host self time after synchronization. All six post-barrier intervals were between 700.01 and 750.06 ms. Synchronizing one block earlier took 0.52 ms and left 712.49 ms at block 20. Forward attribution varied between `empty_tensor` and `aten::stack`. The waits therefore persisted after draining work submitted before entry. We froze backward 20 for the second clip because the Hiker backward operator attribution was consistent. On Cosmos, the solver interval averaged 717.92 ms without a barrier. With a 0.45 ms barrier it averaged 726.11 ms, including 719.20 ms in `empty_tensor`. The uninstrumented solver and manual updates averaged 2779.02 and 1399.17 ms.

### Observe the allocator without the CPU profiler

On three additional cards we sampled cumulative allocator counters immediately before and after each target interval, with no added barrier or CPU profiler. In the slow solver layout, **all 12 forward-18 intervals across Hiker and Cosmos** contained one allocation retry and released **10.59–10.61 GiB** of reserved storage per interval (rounded). Hiker's six manual and six selected forward intervals and Cosmos's six manual intervals had zero retries and zero released reserve. PyTorch's Ascend backend defines this retry counter as a failed device allocation followed by a cache flush and another attempt. All observed windows had zero terminal OOMs. [Allocator measurements](stall_study/evidence/allocator.csv) · [Ascend counter definitions](https://github.com/Ascend/pytorch/blob/v2.9.0/torch_npu/npu/memory.py#L284-L288)

**Table 4. Updates with a retry in each monitored window.** Each cell counts updates from the independent counter runs.

| Clip and layout | Updates | Forward 18 with retry | Backward 20 with retry | Backward 21 with retry |
|---|---:|---:|---:|---:|
| Hiker, solver | 6 | 6 | 4 | 1 |
| Hiker, manual | 6 | 0 | 0 | 0 |
| Hiker, selected | 6 | 0 | 0 | 0 |
| Cosmos, solver | 6 | 6 | 4 | 1 |
| Cosmos, manual | 6 | 0 | 0 | 0 |

In each clip, one backward retry landed one block early and one update had no retry in either monitored backward window. The device-stream markers, targeted synchronization and allocator counters together identify repeated reserve reclamation in the slow layout. Timing candidates end to end lets the selector avoid the measured cost without having to predict exactly which backward hook will observe it.

## Predicting the effect of a one-block edit

### Discovery on Hiker

We held all 30 student policies fixed at the original solver map and changed only which critic blocks were recomputed. The primary comparison paired block 12 (A1) against block 24 (B1). Both layouts save 29 critic blocks and have the same predicted peak of 53.597 GiB. The lifetime model predicts that editing block 12 removes 0.295 GiB of live activations at critic forward 18. Editing block 24 leaves its predicted occupancy unchanged at 50.475 GiB. The prediction, recorded before any of these timings, was fewer retries at forward 18 for A1. [Discovery prediction and exact maps](minimal_layout_edits/)

Across discovery, retry mapping and validation, 81 completed processes supplied 180 timing updates and 225 counter updates. Each of three physical Ascend 910B2Cs ran every layout in rotated order. Each condition used a fresh, seeded, single-rank process with five warmups and five measured updates. Separate processes counted retries at the three original windows and across the entire synchronized update. The difference between those counts reveals retries outside the windows. The speed measurement uses the ordinary training path.

A1 removed the forward-18 retry in all 15 measured counter updates. B1 retained one in all 15. Every A1 and B1 update still retried twice overall, exactly as the concurrent solver did. A1 averaged 2831.08 ms, B1 2797.09 ms and the solver 2772.17 ms. Whole-update cumulative reserve released averaged 20.628 GiB for A1. Over the same interval its mean net change in reserve was −0.017 GiB. An allocator can release and acquire substantial storage while ending a step with almost the same reserve.

The two-block pair repeated the result. A2 recomputed blocks 11 and 12, lowering predicted forward-18 occupancy by 0.589 GiB. B2 recomputed 24 and 25. A2 moved all forward-18 retries out of that window. Both layouts retried twice per update. The existing 24+16 shortlist reference recorded zero whole-update retries and averaged 1292.97 ms in this experiment.

**Table 5. Discovery on Hiker.** The common peak allocation was 53.142 GiB. The last four columns give retries per update.

| Hiker layout | Update (ms) | Peak reserved (GiB) | Forward 18 | Backward 20 + 21 | Elsewhere | Whole update |
|---|---:|---:|---:|---:|---:|---:|
| Solver | 2,772.17 | 60.352 | 1 | 0.93 | 0.07 | 2 |
| A1 | 2,831.08 | 60.369 | 0 | 0 | 2 | 2 |
| B1 | 2,797.09 | 60.352 | 1 | 0 | 1 | 2 |
| A2 | 2,856.50 | 60.369 | 0 | 0 | 2 | 2 |
| B2 | 2,817.02 | 60.352 | 1 | 0 | 1 | 2 |
| Shortlist | 1,292.97 | 60.072 | 0 | 0 | 0 | 0 |

*Retry columns give mean counts per update across three five-step counter processes. Times come from three separate five-step timing processes. Peak values are maxima. The selected reference uses the earlier shortlist's complete 24+16 map.*

Where did the missing retries go? An additional set of processes read counters at every observed role transition on Hiker. In all 15 A1 updates the forward retry moved from critic block 18 to 19. In B1 it stayed at 18. Both edits moved the backward retry from block 20 to block 18 (14 updates) or block 19 (one update). Every mapped retry reconciled with the whole-update counter. This supplies a direct example of an edit moving the slow operation one block downstream. [Retry locations by update](minimal_layout_edits/evidence/migration.csv)

### Prospective validation on new block positions

The one-block edit had removed the targeted retry but had failed the whole-step criterion, so we evaluated the two-block rule at unused positions. Before running either clip, we published three predictions for the solver, the early edit Ap2 (blocks 9 and 10) and the late edit Bp2 (26 and 27). The early edit would be the only one with zero forward-18 retries, all three would retain two whole-step retries, and mean times would increase from solver to Bp2 to Ap2. The local memory prediction followed from activation lifetimes. The timing order came from discovery measurements. Hiker tests new positions, while Cosmos repeats the same layouts on a second clip used in earlier shortlist tuning. [Timestamped prediction](https://github.com/Gxj230958/FastVideo/blob/762d9447b329d827288417cafb8160613bd28932/examples/train/activation_memory/minimal_layout_edits/prediction.json)

Both clips reproduced the three predicted mean retry counts and the prespecified mean timing order. Ap2 was 40.08 ms slower than Bp2 on Hiker and 48.94 ms slower on Cosmos. Five of six within-card comparisons favored the late edit. On Hiker card 2 the early edit was 3.14 ms faster. The prospective result discriminated between two new block maps, but neither beat its concurrent solver baseline. The 2.16× gain elsewhere in this report is specific to the earlier end-to-end shortlist selection.

**Table 6. Prospective test of new critic block positions.** Retry counts per update were identical on the two clips for each layout. All six clip–layout combinations peaked at 53.142 GiB allocated.

| Layout | Hiker (ms) | Cosmos (ms) | Forward 18 | Backward 20–21 | Elsewhere | Total |
|---|---:|---:|---:|---:|---:|---:|
| Solver | 2,788.42 | 2,776.66 | 1 | 1 | 0 | 2 |
| Early edit, blocks 9 and 10 | 2,868.76 | 2,858.49 | 0 | 0 | 2 | 2 |
| Late edit, blocks 26 and 27 | 2,828.69 | 2,809.55 | 1 | 0 | 1 | 2 |

**Table 7. Early minus late edit time, paired on the same card (ms).** Positive values favor the late edit. The negative Hiker result on card 2 is the one reversal in validation.

| Experiment | Clip | Card 0 | Card 1 | Card 2 | Mean |
|---|---|---:|---:|---:|---:|
| One-block discovery | Hiker | +55.57 | +32.83 | +13.56 | +33.99 |
| Two-block discovery | Hiker | +38.90 | +42.38 | +37.18 | +39.49 |
| Two-block validation | Hiker | +50.53 | +72.84 | −3.14 | +40.08 |
| Two-block validation | Cosmos | +58.30 | +50.00 | +38.53 | +48.94 |

[Paired differences and ratios to the solver](minimal_layout_edits/evidence/paired.csv) · [All timings and memory peaks](minimal_layout_edits/evidence/processes.csv)

## Budget feasibility on H200

H200 profiles were collected for each workload and input shape using PyTorch 2.9.1+cu128. The table gives the predicted peak of each solver plan and the observed maxima across five timed updates. All three measured allocations fell within budget. The narrowest observed margin was 0.334 GiB for 33-frame single-role training. [Profiles, plans and measurements](https://github.com/Gxj230958/FastVideo/tree/125aae85a57a083979ac357e49fad3dd21705054/meas_h200)

**Table 8. H200 budget feasibility after warmup.** All memory columns use GiB.

| H200 workload | Budget (GiB) | Blocks saved | Predicted allocated (GiB) | Measured allocated (GiB) | Measured reserved (GiB) | Mean update (ms) |
|---|---:|---|---:|---:|---:|---:|
| Single role, 17 frames | 24 | 25 | 23.933 | 23.544 | 29.855 | 555.14 |
| Single role, 33 frames | 28 | 23 | 27.901 | 27.666 | 34.943 | 570.51 |
| DMD2, 17 frames | 54 | 24 student + 30 critic | 53.902 | 53.514 | 66.160 | 1,222.07 |

At 33 frames the earlier Ascend single-role plan saved 22 blocks and averaged 579.67 ms at 27.479 GiB. Both devices therefore met the 28 GiB target with a shape-specific plan, using different save counts. The 17-frame single-role plans selected the same count of 25. Counts alone do not identify which blocks the solver retained.

## Transferring a DMD2 layout

The fixed 24+16 layout provides a direct check on whether the Ascend choice can execute under the same H200 budget. It reached 53.544 GiB and averaged 1244.42 ms on H200, compared with 53.142 GiB and 1300.42 ms in the Ascend validation. Comparing layouts within H200 gives a different picture. The solver had a 22.35 ms lower observed mean than the transferred layout and the largest reserved peak. The uniform 15+30 layout had the lowest observed mean of the three. On Ascend, the same 15+30 uniform layout had been slow enough to exclude during tuning.

**Table 9. H200 layout transfer on the 17-frame workload.** Each row is one timing process.

| H200 DMD2 layout, 17 frames | Warmups | Timed updates | Mean update (ms) | Peak allocated (GiB) | Peak reserved (GiB) |
|---|---:|---:|---:|---:|---:|
| Transferred uniform 24+16 | 2 | 5 | 1,244.42 | 53.544 | 62.057 |
| Device-calibrated solver 24+30 | 5 | 5 | 1,222.07 | 53.514 | 66.160 |
| Manual uniform 15+30 | 2 | 5 | 1,188.19 | 53.536 | 63.426 |

## When does early student backward help on H200?

We compared both schedules on one H200 using Hiker at 17 frames, batch one, PyTorch 2.9.1+cu128 and the native CUDA allocator. The transferred layout (L1) exactly matches the original Ascend solver map. H200's local solver map (L2) also saves 24 student and 30 critic blocks, but changes 12 student positions. Each timing process ran five warmups and ten complete updates. Each pair used the same layout and physical card, with both execution orders represented. The speedup is the ratio of the two schedule means. [Process means](role_schedule/h200/csv/normal.csv) · [Uninstrumented step records](role_schedule/h200/raw/normal)

**Table 10. H200 scheduling at each memory limit.** A win is a paired round in which early backward took less time. Reserved memory shows original → early.

| H200 condition | Original (ms) | Early (ms) | Speedup | Wins | Peak reserved (GiB) |
|---|---:|---:|---:|---:|---:|
| Full device, Ascend layout L1 | 1,095.05 | 1,140.40 | 0.9602× | 0/4 | 66.141 → 59.143 |
| Full device, H200 layout L2 | 1,088.09 | 1,085.50 | 1.0024× | 3/4 | 66.160 → 59.160 |
| 65 GiB allocator cap, L1 | 1,298.83 | 1,077.47 | 1.2054× | 3/3 | 64.990 → 59.143 |

With the full device available, four independent counter processes recorded five updates each. All 20 updates had zero retries and zero allocator OOMs. Peak allocated on L1 fell only from 53.514 to 53.413 GiB. The original schedule took less time in all four L1 pairs, and L2 had mixed results. The counters do not explain the L1 slowdown. [Allocator records](role_schedule/h200/raw/diag)

Capping the process allocator at 65 GiB kept the L1 input and block policies fixed. The original schedule retried twice in each of five counter updates, early backward retried zero times in five, and both completed without allocator OOMs. Two event-mapping updates located one retry at critic forward block 27 (10.625 GiB returned) and one at backward block 6 (13.73–13.76 GiB returned). In a separate two-update trace, host time in the latter window fell from 71.67–72.89 ms to 7.94–8.16 ms. The original window included 62.82–63.48 ms of CPU self time in `cudaFree`. Critic backward block 20, the Ascend hotspot, stayed near 8 ms with both schedules. The **221.36 ms** step-time difference comes from separate uninstrumented processes. Its full attribution remains open. [Pressure timings, counters and traces](role_schedule/h200/raw/pressure)

A deterministic H200 replay produced identical losses, gradient norms, gradients, updated weights and AdamW state. Each parameter-sized comparison covered 1,650 tensors with 2,837,993,600 elements. [One-update comparison](role_schedule/h200/raw/check/one_update.json)

## Interpretation and limits

The memory constraints transferred through device-local calibration. Layout timing was more sensitive to the runtime and to which blocks were live together. For this workload, event-level constraints provided a practical way to reduce the search space, and timing complete updates exposed costs that the block model missed.

- **Memory scope.** All budgets apply after warmup. H200 reserved peaks exceeded the nominal budgets in all five runs. Initialization, warmup and driver memory require additional capacity when sizing a physical device.
- **Timing scope.** In the earlier budget and layout-transfer tables, each H200 configuration contributed one process with five sequential updates. Different warmups place the solver and fixed layouts at different training iterations. Ascend used torch-npu 2.9 with expandable segments, whereas H200 used the default CUDA allocator. Those 17-frame H200 timings used robot and the Ascend validation used Hiker. The H200 scheduling experiment above used Hiker and fresh paired processes. The means describe these runs and cannot isolate a hardware-only speedup or establish a reliably fastest H200 layout.
- **Data and calibration.** The 33-frame H200 sample repeats nine Cosmos source frames. DMD2 parquet rows reuse one source video. These runs exercise training and memory behavior, with no measure of downstream video quality. The DMD2 fixed-memory residual comes from its own 127-event all-recompute observation. Two 62-event references and the incremental calibration metadata in the H200 DMD2 profile were inherited from its single-role template.
- **Mechanism scope.** Event boundaries include adjacent FSDP work. Stream markers bound one stream and cannot establish device-wide idleness. A pre-entry barrier tests work already submitted at that boundary. Work submitted inside the interval, driver mapping costs and release costs can all contribute. The counters identify retry and reclamation but do not measure fragmentation or apportion time among allocator internals. The Cosmos check reuses an earlier tuning clip with a frozen intervention, so the two clips establish repeatability at this shape.
- **Scheduling scope.** The H200 scheduling comparison covers one card, one clip and one shape. The 65 GiB cap limits a process allocator on that card. Synchronization was inserted at backward block 20. No direct pre-entry barrier was measured at the two H200 retry sites. The numerical check covers one optimizer update.
- **Edit scope.** The small-edit study holds the original student map fixed. Its paired tests cover particular critic positions at one and two edits. They do not establish a minimum edit distance to a faster layout, or a ranking for other shapes, allocators or devices.

[Rebuild Figures 1 and 2 from the archived measurements](figures/render.py)
